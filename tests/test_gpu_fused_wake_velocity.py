# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check the fused GPU ring velocity sum against the numpy sum and the tensor path.

The fused Warp kernels of :func:`ventorum.gpu.ring_kernels.ring_velocity_sum_gpu`
must agree with :func:`ventorum.aero.vortex_ring._ring_velocity_sum` (numpy)
to round-off in float64 and to the float32 floor of
:mod:`tests.test_gpu_ring_kernels` in float32. The GPU time march with the
fused sum must give the same histories as the previous GPU code, which made
the full ``(M, N, 3)`` tensor and contracted it with the strengths.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

import ventorum as vt  # noqa: E402
from ventorum import gpu  # noqa: E402
from ventorum.aero import vortex_ring as VR  # noqa: E402
from ventorum.aero.system import GroundPlane  # noqa: E402
from ventorum.geometry import lattice_cache  # noqa: E402
from ventorum.gpu import ring_kernels as RK  # noqa: E402
from ventorum.unsteady import timedomain as td  # noqa: E402

pytestmark = pytest.mark.gpu

# Same float32 floor as tests/test_gpu_ring_kernels.py; float64 to round-off.
TOL = {"float64": 1e-12, "float32": 2e-5}


@pytest.fixture
def gpu_device():
    """Run the test with the GPU device selected; restore settings afterwards."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    if not gpu.has_kernels("ring"):
        pytest.skip(gpu.kernels_reason("ring"))
    old_dev, old_prec = gpu.get_device(), gpu._precision
    yield
    gpu.release()
    gpu.set_device(old_dev)
    gpu.set_precision(old_prec)


def _random_case(m: int, n: int, seed: int, bent: bool):
    """Return random points [m], rings [m], strengths [m^2/s], side nodes [m] and counts."""
    rng = np.random.default_rng(seed)
    shift = np.array([30.0, -15.0, 7.5])
    P = rng.normal(scale=2.0, size=(m, 3)) + shift
    centers = rng.normal(scale=2.0, size=(n, 3)) + shift
    half = rng.uniform(0.1, 0.4, size=(n, 2))
    corners = np.empty((n, 4, 3))
    corners[:, 0] = centers + np.c_[-half[:, 0], -half[:, 1], np.zeros(n)]
    corners[:, 1] = centers + np.c_[-half[:, 0], half[:, 1], np.zeros(n)]
    corners[:, 2] = centers + np.c_[half[:, 0], half[:, 1], np.zeros(n)]
    corners[:, 3] = centers + np.c_[half[:, 0], -half[:, 1], np.zeros(n)]
    corners += rng.normal(scale=0.03, size=(n, 4, 3))
    # A point near a corner and a point near a bound segment exercise the core branches.
    P[0] = corners[0, 2] + 1e-4 * np.array([1.0, -1.0, 0.5])
    P[1] = 0.5 * (corners[1, 0] + corners[1, 1]) + np.array([0.0, 0.0, 1e-3])
    gamma = rng.normal(size=n)
    if not bent:
        return P, corners, gamma, None, None
    counts = rng.integers(0, 3, size=(n, 2))
    nodes = np.empty((n, 2, 2, 3))
    for j in range(n):
        for k in range(2):
            f = (k + 1) / 3.0
            nodes[j, 0, k] = (1 - f) * corners[j, 1] + f * corners[j, 2] + rng.normal(scale=0.03, size=3)
            nodes[j, 1, k] = (1 - f) * corners[j, 3] + f * corners[j, 0] + rng.normal(scale=0.03, size=3)
    return P, corners, gamma, nodes, counts


def _make_rc(mode: str, m: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    return {"scalar": 0.015, "1d": rng.uniform(1e-3, 5e-2, n),
            "2d": rng.uniform(1e-3, 5e-2, (m, n)), "zero": 0.0}[mode]


def _numpy_reference(P, corners, rc, gamma, nodes, counts, ground, img_mode):
    """Return the numpy fused sum [m/s] and its term scale [m/s] (sum of |gamma_j v_j| per point)."""
    total = np.zeros((P.shape[0], 3))
    scale = np.zeros(P.shape[0])
    parts = []
    if img_mode != 2:
        parts.append((corners, nodes, 1.0))
    if img_mode != 0:
        img_nodes = None if nodes is None else ground.reflect_points(nodes)
        parts.append((ground.reflect_points(corners), img_nodes, -1.0))
    for c, sn, sign in parts:
        total += sign * VR._ring_velocity_sum(P, c, rc, gamma, side_nodes=sn, side_counts=counts, backend="numpy")
        v = VR.ring_velocity(P, c, rc, side_nodes=sn, side_counts=counts, backend="numpy")
        scale += np.sum(np.linalg.norm(v, axis=2) * np.abs(gamma)[None, :], axis=1)
    return total, scale


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("rc_mode", ["scalar", "1d", "2d", "zero"])
@pytest.mark.parametrize("img_mode", [0, 1, 2])
@pytest.mark.parametrize("bent", [False, True])
@pytest.mark.parametrize("m,n", [(23, 17), (5, 300)])
def test_fused_sum_equals_numpy(gpu_device, precision, rc_mode, img_mode, bent, m, n):
    """The fused GPU sum agrees with the numpy fused sum and with the GPU tensor contraction."""
    P, corners, gamma, nodes, counts = _random_case(m, n, seed=101 + m + n, bent=bent)
    rc = _make_rc(rc_mode, m, n, seed=7)
    gk = np.array([0.05, -0.02, 1.0])
    gk /= np.linalg.norm(gk)
    ground = GroundPlane(normal=gk, offset=float(np.min(corners.reshape(-1, 3) @ gk) - 1.0))
    g = ground if img_mode != 0 else None
    mode = img_mode if img_mode != 0 else None

    ref, scale = _numpy_reference(P, corners, rc, gamma, nodes, counts, ground, img_mode)
    got_t = RK.ring_velocity_sum_gpu(P, corners, rc, gamma, side_nodes=nodes, side_counts=counts,
                                     ground=g, img_mode=mode, precision=precision)
    assert isinstance(got_t, torch.Tensor) and got_t.is_cuda and got_t.dtype == torch.float64
    assert tuple(got_t.shape) == (m, 3)
    got = got_t.cpu().numpy()
    assert np.all(np.isfinite(got))
    err = float(np.max(np.abs(got - ref) / scale[:, None]))
    print(f"numpy {precision} {rc_mode} img={img_mode} bent={bent} m={m} n={n}: error / scale={err:.3e}")
    assert err <= TOL[precision]

    # The previous GPU path: full tensor of the same Warp kernels, then the contraction.
    tens = RK.ring_velocity_gpu(P, corners, rc, side_nodes=nodes, side_counts=counts, ground=g,
                                img_mode=mode, precision=precision, out_tensor=True).to(torch.float64)
    old = torch.einsum("mni,n->mi", tens, RK._as_cuda_f64(gamma)).cpu().numpy()
    err_old = float(np.max(np.abs(got - old) / scale[:, None]))
    print(f"tensor {precision} {rc_mode} img={img_mode} bent={bent} m={m} n={n}: error / scale={err_old:.3e}")
    assert err_old <= 1e-12


def test_fused_sum_empty_and_shapes(gpu_device):
    """Empty inputs give zeros; wrong shapes raise ValueError."""
    for m, n in ((0, 4), (3, 0), (0, 0)):
        out = RK.ring_velocity_sum_gpu(np.ones((m, 3)), np.zeros((n, 4, 3)), 0.01, np.zeros(n))
        assert tuple(out.shape) == (m, 3) and out.dtype == torch.float64
        assert float(torch.sum(torch.abs(out))) == 0.0
    with pytest.raises(ValueError):
        RK.ring_velocity_sum_gpu(np.zeros((3, 3)), np.zeros((5, 4, 3)), 0.01, np.ones(4))
    with pytest.raises(ValueError):
        RK.ring_velocity_sum_gpu(np.zeros((3, 2)), np.zeros((5, 4, 3)), 0.01, np.ones(5))
    with pytest.raises(ValueError):
        RK.ring_velocity_sum_gpu(np.zeros((3, 3)), np.zeros((5, 3, 3)), 0.01, np.ones(5))


# ---------------------------------------------------------------------------
# Previous GPU march helpers (full tensor, then contraction), kept as reference
# ---------------------------------------------------------------------------


def _old_bound_velocity_at_gpu(P_g, corners_g, side_nodes_g, side_counts_g, gamma_g, rc_ring_g, *,
                               ground, precision, image_only=False):
    m = int(P_g.shape[0])
    v_out_g = torch.zeros((m, 3), dtype=torch.float64, device=P_g.device)
    img_mode = 2 if image_only else (1 if ground is not None else 0)
    for i0 in range(0, m, td._LOAD_POINT_CHUNK):
        i1 = min(m, i0 + td._LOAD_POINT_CHUNK)
        vr = RK.ring_velocity_gpu(
            P_g[i0:i1].contiguous(), corners_g, td._slice_rc_rows_gpu(rc_ring_g, i0, i1),
            side_nodes=side_nodes_g, side_counts=side_counts_g, ground=ground, img_mode=img_mode,
            precision=precision, out_tensor=True,
        ).to(torch.float64)
        v_out_g[i0:i1] = torch.einsum("mni,n->mi", vr, gamma_g)
    return v_out_g


def _old_wake_velocity_at_gpu(P_g, wake_corners_g, wake_gamma_g, n_active, rc_wake_g, *, ground, precision):
    m = int(P_g.shape[0])
    v_out_g = torch.zeros((m, 3), dtype=torch.float64, device=P_g.device)
    for r0 in range(0, n_active, td._WAKE_ROW_CHUNK):
        r1 = min(n_active, r0 + td._WAKE_ROW_CHUNK)
        n_chunk = r1 - r0
        wc = wake_corners_g[r0:r1].reshape(-1, 4, 3).contiguous()
        wg = wake_gamma_g[r0:r1].reshape(-1)
        for i0 in range(0, m, td._LOAD_POINT_CHUNK):
            i1 = min(m, i0 + td._LOAD_POINT_CHUNK)
            rc_c = td._tile_wake_rc_gpu(td._slice_rc_rows_gpu(rc_wake_g, i0, i1), n_chunk)
            vw = RK.ring_velocity_gpu(P_g[i0:i1].contiguous(), wc, rc_c, ground=ground, precision=precision,
                                      out_tensor=True).to(torch.float64)
            v_out_g[i0:i1] = v_out_g[i0:i1] + torch.einsum("mni,n->mi", vw, wg)
    return v_out_g


def _old_wake_normal_rhs_gpu(cp_g, normal_bc_g, wake_corners_g, wake_gamma_g, n_active, rc_wake_g, *,
                             ground, precision):
    vn_g = torch.zeros(int(cp_g.shape[0]), dtype=torch.float64, device=cp_g.device)
    for r0 in range(0, n_active, td._WAKE_ROW_CHUNK):
        r1 = min(n_active, r0 + td._WAKE_ROW_CHUNK)
        wc = wake_corners_g[r0:r1].reshape(-1, 4, 3).contiguous()
        wg = wake_gamma_g[r0:r1].reshape(-1)
        rc_c = td._tile_wake_rc_gpu(rc_wake_g, r1 - r0)
        A_w = RK.ring_normal_influence_gpu(cp_g, normal_bc_g, wc, rc_c, ground=ground, precision=precision,
                                           out_tensor=True).to(torch.float64)
        vn_g = vn_g + A_w @ wg
    return vn_g


def _case(kind: str, ground: bool):
    lattice_cache.clear()
    wing = vt.LiftingSurface(
        name="wing", semi_span=2.0, n_panels=6,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.8)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.5, deflection=0.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.2, 0.0, 0.0]))
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=3, panel_backend="numpy")
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.04, beta=0.03, h=0.8 if ground else None)
    kw = dict(n_steps=6, dt=0.015, store="strengths", initial_wake="steady", initial_wake_length=0.9,
              gust=vt.one_minus_cosine(amplitude=0.3, length=2.0, direction="vertical"),
              controls={"flap": np.linspace(0.0, 0.01, 7)})
    if kind == "time":
        return vt.time_response(ac, cond, st, motion={"pitch": np.linspace(0.0, 0.004, 7)}, **kw)
    return vt.free_flight(ac, cond, st, mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
                          dofs=("z", "pitch"), initial_state={"pitch_dot": 0.002, "z_dot": -0.01}, **kw)


def _history_arrays(result):
    yield "coefficients", np.stack([getattr(result, key) for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
    yield "strip_cl", result.strip_cl
    for name in ("gamma_bound", "gamma_wake", "wake_corners", "z", "pitch", "z_dot", "pitch_dot"):
        value = getattr(result, name, None)
        if value is not None:
            yield name, np.asarray(value)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("kind", ["time", "free"])
@pytest.mark.parametrize("ground", [False, True])
def test_gpu_histories_match_tensor_path(gpu_device, precision, kind, ground, monkeypatch):
    """GPU march histories with the fused sum equal those of the previous tensor path."""
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    # Small chunks exercise several wake row blocks and point blocks in the old path.
    monkeypatch.setattr(td, "_WAKE_ROW_CHUNK", 2)
    monkeypatch.setattr(td, "_LOAD_POINT_CHUNK", 11)
    calls = {"n": 0}
    fused = RK.ring_velocity_sum_gpu

    def counted(*args, **kwargs):
        calls["n"] += 1
        return fused(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(RK, "ring_velocity_sum_gpu", counted)
        result = _case(kind, ground)
    assert calls["n"] > 0, "The GPU march did not use the fused sum."
    assert "gpu" in str(getattr(result, "device", "gpu")).lower()
    actual = dict(_history_arrays(result))
    with monkeypatch.context() as patch:
        patch.setattr(td, "_bound_velocity_at_gpu", _old_bound_velocity_at_gpu)
        patch.setattr(td, "_wake_velocity_at_gpu", _old_wake_velocity_at_gpu)
        patch.setattr(td, "_wake_normal_rhs_gpu", _old_wake_normal_rhs_gpu)
        expected = dict(_history_arrays(_case(kind, ground)))
    assert actual.keys() == expected.keys()
    tol = 1e-12 if precision == "float64" else TOL["float32"]
    for name in actual:
        ref = np.asarray(expected[name])
        scale = max(float(np.max(np.abs(ref), initial=0.0)), np.finfo(float).tiny)
        err = float(np.max(np.abs(np.asarray(actual[name]) - ref), initial=0.0)) / scale
        print(f"history {precision} {kind} ground={ground} {name}: error / scale={err:.3e}")
        assert err <= tol, (name, err)


def test_march_helpers_make_no_full_tensor(gpu_device, monkeypatch):
    """The wake and bound helpers of the GPU march do not call the full-tensor kernel."""
    rng = np.random.default_rng(5)
    n_rows, n_s, m = 7, 4, 9
    wake = torch.as_tensor(rng.normal(size=(n_rows, n_s, 4, 3)), device="cuda")
    wgam = torch.as_tensor(rng.normal(size=(n_rows, n_s)), device="cuda")
    P = torch.as_tensor(rng.normal(size=(m, 3)) + 5.0, device="cuda")
    rc_pt = torch.as_tensor(rng.uniform(0.01, 0.03, size=(m, n_s)), device="cuda")
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-10.0)
    expected = _old_wake_velocity_at_gpu(P, wake, wgam, 5, rc_pt, ground=ground, precision="float64")
    expected_b = _old_bound_velocity_at_gpu(P, wake[0], None, None, wgam[0], rc_pt, ground=ground,
                                            precision="float64", image_only=True)

    def forbidden(*args, **kwargs):
        pytest.fail("The fused march helpers must not make the full ring velocity tensor.")

    monkeypatch.setattr(RK, "ring_velocity_gpu", forbidden)
    got = td._wake_velocity_at_gpu(P, wake, wgam, 5, rc_pt, ground=ground, precision="float64")
    got_b = td._bound_velocity_at_gpu(P, wake[0], None, None, wgam[0], rc_pt, ground=ground,
                                      precision="float64", image_only=True)
    for a, e in ((got, expected), (got_b, expected_b)):
        e = e.cpu().numpy()
        assert float(np.max(np.abs(a.cpu().numpy() - e))) <= 1e-12 * float(np.max(np.abs(e)))


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("rc_mode", ["scalar", "strip", "point"])
@pytest.mark.parametrize("with_ground", [False, True])
def test_wake_normal_rhs_equals_normal_influence_path(gpu_device, precision, rc_mode, with_ground, monkeypatch):
    """The wake normal velocity from the fused sum equals the normal influence matrix path."""
    rng = np.random.default_rng(11)
    n_rows, n_s, m = 9, 4, 13
    base = rng.normal(scale=0.3, size=(n_rows, n_s, 4, 3)) + np.array([3.0, 0.0, 1.0])
    wake = torch.as_tensor(base, device="cuda")
    wgam = torch.as_tensor(rng.normal(size=(n_rows, n_s)), device="cuda")
    cp = torch.as_tensor(rng.normal(size=(m, 3)), device="cuda")
    nrm = rng.normal(size=(m, 3))
    nrm = torch.as_tensor(nrm / np.linalg.norm(nrm, axis=1)[:, None], device="cuda")
    rc = {"scalar": 0.02,
          "strip": torch.as_tensor(rng.uniform(0.01, 0.03, size=n_s), device="cuda"),
          "point": torch.as_tensor(rng.uniform(0.01, 0.03, size=(m, n_s)), device="cuda")}[rc_mode]
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-2.0) if with_ground else None
    monkeypatch.setattr(td, "_WAKE_ROW_CHUNK", 2)
    expected = _old_wake_normal_rhs_gpu(cp, nrm, wake, wgam, 7, rc, ground=ground, precision=precision)
    got = td._wake_normal_rhs_gpu(cp, nrm, wake, wgam, 7, rc, ground=ground, precision=precision)
    e = expected.cpu().numpy()
    scale = float(np.max(np.abs(e)))
    err = float(np.max(np.abs(got.cpu().numpy() - e))) / scale
    print(f"normal rhs {precision} {rc_mode} ground={with_ground}: error / scale={err:.3e}")
    assert err <= (1e-12 if precision == "float64" else TOL["float32"])
