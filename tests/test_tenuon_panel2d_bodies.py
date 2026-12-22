# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon 2D panel segment kernels and the body line singularity.

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.gpu import tenuon_parity as gtp
from ventorum.gpu import tenuon_support as ts
from ventorum.hardware import profile as profile_mod
from ventorum.utils.tenuon_parity_store import ventorum_version


def _need_tenuon():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ok, reason = gpu.tenuon_available()
    if not ok:
        pytest.skip(f"Tenuon is not available: {reason}")


@pytest.fixture
def tenuon_backend(monkeypatch):
    """Select the Tenuon kernel backend with a valid record for this capability set (test only)."""
    _need_tenuon()
    meta = ts.tenuon_metadata()
    families = {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    record = {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
              "capabilities": meta["capabilities"], "tolerances": {"float64": 1.0e-11},
              "worst": {}, "families": families, "errors": [],
              "ventorum_version": ventorum_version(), "check_suite": gtp.CHECK_SUITE_VERSION}
    real = profile_mod.tuned_setting

    def fake(*keys, default=None):
        if keys == ("gpu", "tenuon"):
            return record
        return real(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    old_k = gpu.get_kernel_backend()
    monkeypatch.setattr(gpu, "_kernels", old_k)
    monkeypatch.setattr(gpu, "_device", gpu.get_device())
    monkeypatch.setattr(gpu, "_precision", gpu._precision)
    gpu.set_kernel_backend("tenuon")
    yield


def _naca_coordinates(n: int = 65) -> np.ndarray:
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 0.6 * (0.2969 * np.sqrt(np.maximum(x, 0.0)) - 0.1260 * x - 0.3516 * x**2
                + 0.2843 * x**3 - 0.1036 * x**4)
    upper = np.column_stack([x, yt])[::-1]
    lower = np.column_stack([x, -yt])[1:]
    return np.vstack([upper, lower])


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    return diff / scale if scale > 0 else diff


@pytest.mark.gpu
def test_panel2d_and_bodies_tenuon_off_by_default(monkeypatch):
    """With the default kernel backend neither the 2D segment path nor the bodies path uses Tenuon."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    torch = pytest.importorskip("torch")
    from ventorum.panel2d import influence as inf

    monkeypatch.setattr(gpu, "_kernels", "auto")
    monkeypatch.setattr(profile_mod, "tuned_setting", lambda *keys, default=None: default)
    assert ts.tenuon_selected() is False
    field = torch.zeros((4, 2), dtype=torch.float64, device="cuda:0")
    p_start = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, device="cuda:0")
    p_end = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float64, device="cuda:0")
    assert inf._tenuon_2d_ready(field, p_start, p_end) is False


@pytest.mark.gpu
def test_tuned_tenuon_choice_does_not_switch_panel2d_and_bodies(monkeypatch):
    """A tuned Tenuon choice leaves the 2D panel and body kernels on the fallback backend."""
    _need_tenuon()
    torch = pytest.importorskip("torch")
    from tenuon import ops as tops
    from ventorum.airfoil import airfoil
    from ventorum.gpu import bodies as GB
    from ventorum.panel2d import influence as inf
    from ventorum.panel2d.solver import solve_inviscid

    meta = ts.tenuon_metadata()
    families = {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    record = {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
              "capabilities": meta["capabilities"], "tolerances": {"float64": 1.0e-11},
              "worst": {}, "families": families, "errors": [],
              "ventorum_version": ventorum_version(), "check_suite": gtp.CHECK_SUITE_VERSION}
    real = profile_mod.tuned_setting

    def fake(*keys, default=None):
        if keys == ("gpu", "kernels"):
            return {"float32": "warp", "float64": "tenuon"}
        if keys == ("gpu", "precision"):
            return "float64"
        if keys == ("gpu", "tenuon"):
            return record
        return real(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    monkeypatch.setattr(gpu, "_kernels", "auto")
    assert ts.tenuon_selected() is True and gpu.kernel_backend("lattice") == "tenuon"
    assert ts.tenuon_manual_selected() is False
    field = torch.zeros((4, 2), dtype=torch.float64, device="cuda:0")
    p_start = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, device="cuda:0")
    p_end = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float64, device="cuda:0")
    assert inf._tenuon_2d_ready(field, p_start, p_end) is False
    targets = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.5]], dtype=torch.float64, device="cuda:0")
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device="cuda:0")
    sources = torch.ones((1, 2), dtype=torch.float64, device="cuda:0")
    doublets = torch.zeros((1, 2, 3), dtype=torch.float64, device="cuda:0")
    assert GB._tenuon_line_ready(targets, points, sources, doublets) is False
    # A full inviscid 2D solve on CUDA under the tuned choice does not call Tenuon and matches numpy.
    calls = []
    real_stream = tops.laplace_2d_segment_stream_linear

    def count_stream(*args, **kwargs):
        calls.append(1)
        return real_stream(*args, **kwargs)

    monkeypatch.setattr(tops, "laplace_2d_segment_stream_linear", count_stream)
    coords = airfoil("2412", n_points=61).coords
    alphas = [0.0, 4.0]
    ref = solve_inviscid(coords, alphas)
    out = solve_inviscid(coords, alphas, backend="torch", device="cuda", dtype=torch.float64)
    assert calls == []
    np.testing.assert_allclose(out.Cl.cpu().numpy(), ref.Cl, rtol=0.0, atol=1.0e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("ground", [False, True])
def test_tenuon_panel2d_segment_kernels_match_closed_form(tenuon_backend, monkeypatch, precision, ground):
    """Off-body stream and velocity matrices on Tenuon match the closed-form influences to tolerance."""
    torch = pytest.importorskip("torch")
    from tenuon import ops as tops
    from ventorum.panel2d import influence as inf

    nodes = _naca_coordinates(65)
    ps = np.ascontiguousarray(nodes[:-1])
    pe = np.ascontiguousarray(nodes[1:])
    mid = 0.5 * (ps + pe)
    dx = pe[:, 0] - ps[:, 0]
    dy = pe[:, 1] - ps[:, 1]
    ln = np.hypot(dx, dy)
    off = mid + 0.05 * np.stack([-dy / ln, dx / ln], axis=1)
    sign = -1.0 if ground else 0.0
    s1_ref, s2_ref = inf.linear_vortex_stream_matrix(off, ps, pe, mirror_y_sign=sign)
    g1_ref, g2_ref = inf.linear_vortex_velocity_matrix(off, ps, pe, mirror_y_sign=sign)
    dtype = torch.float64 if precision == "float64" else torch.float32
    tol = 1.0e-11 if precision == "float64" else 2.0e-5
    calls = {"stream": 0, "velocity": 0}
    real_stream = tops.laplace_2d_segment_stream_linear
    real_velocity = tops.laplace_2d_segment_velocity_linear

    def count_stream(*args, **kwargs):
        calls["stream"] += 1
        return real_stream(*args, **kwargs)

    def count_velocity(*args, **kwargs):
        calls["velocity"] += 1
        return real_velocity(*args, **kwargs)

    monkeypatch.setattr(tops, "laplace_2d_segment_stream_linear", count_stream)
    monkeypatch.setattr(tops, "laplace_2d_segment_velocity_linear", count_velocity)
    field_t = torch.as_tensor(off, dtype=dtype, device="cuda:0")
    ps_t = torch.as_tensor(ps, dtype=dtype, device="cuda:0")
    pe_t = torch.as_tensor(pe, dtype=dtype, device="cuda:0")
    s1, s2 = inf.linear_vortex_stream_matrix(field_t, ps_t, pe_t, mirror_y_sign=sign)
    g1, g2 = inf.linear_vortex_velocity_matrix(field_t, ps_t, pe_t, mirror_y_sign=sign)
    assert calls == {"stream": 1, "velocity": 1}
    assert s1.dtype == dtype and g1.dtype == dtype
    assert _rel(s1.to(torch.float64).cpu().numpy(), s1_ref) <= tol
    assert _rel(s2.to(torch.float64).cpu().numpy(), s2_ref) <= tol
    assert _rel(g1.to(torch.float64).cpu().numpy(), g1_ref) <= tol
    assert _rel(g2.to(torch.float64).cpu().numpy(), g2_ref) <= tol
    # A batch of two flight conditions is one Tenuon call per case.
    calls["stream"] = calls["velocity"] = 0
    field_b = torch.stack([field_t, field_t + 0.01]).contiguous()
    s1_b, _ = inf.linear_vortex_stream_matrix(field_b, ps_t, pe_t, mirror_y_sign=sign)
    g1_b, _ = inf.linear_vortex_velocity_matrix(field_b, ps_t, pe_t, mirror_y_sign=sign)
    assert calls == {"stream": 2, "velocity": 2}
    assert s1_b.shape == (2, field_t.shape[0], ps_t.shape[0])
    assert g1_b.shape == (2, field_t.shape[0], 2, ps_t.shape[0])
    assert torch.equal(s1_b[0], s1) and torch.equal(g1_b[0], g1)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_tenuon_panel2d_on_body_stream_matches(tenuon_backend, precision):
    """The on-body stream matrix on Tenuon snaps the round-off eta like the closed-form reference."""
    torch = pytest.importorskip("torch")
    from ventorum.panel2d import influence as inf

    nodes = _naca_coordinates(65)
    ps = np.ascontiguousarray(nodes[:-1])
    pe = np.ascontiguousarray(nodes[1:])
    mid = np.ascontiguousarray(0.5 * (ps + pe))
    s1_ref, s2_ref = inf.linear_vortex_stream_matrix(mid, ps, pe)
    dtype = torch.float64 if precision == "float64" else torch.float32
    tol = 1.0e-11 if precision == "float64" else 2.0e-5
    s1, s2 = inf.linear_vortex_stream_matrix(
        torch.as_tensor(mid, dtype=dtype, device="cuda:0"),
        torch.as_tensor(ps, dtype=dtype, device="cuda:0"),
        torch.as_tensor(pe, dtype=dtype, device="cuda:0"))
    assert _rel(s1.to(torch.float64).cpu().numpy(), s1_ref) <= tol
    assert _rel(s2.to(torch.float64).cpu().numpy(), s2_ref) <= tol


@pytest.mark.gpu
@pytest.mark.parametrize("height", [None, 0.4])
def test_tenuon_panel2d_solve_matches_numpy(tenuon_backend, monkeypatch, height):
    """The torch CUDA inviscid solve uses Tenuon and matches the numpy solve to round-off."""
    torch = pytest.importorskip("torch")
    from tenuon import ops as tops
    from ventorum.panel2d.solver import solve_inviscid

    coords = _naca_coordinates(61)
    alphas = [0.0, 4.0, 8.0]
    calls = []
    real = tops.laplace_2d_segment_stream_linear

    def count(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tops, "laplace_2d_segment_stream_linear", count)
    ref = solve_inviscid(coords, alphas, height=height)
    assert ref.details == {}
    out = solve_inviscid(coords, alphas, height=height, backend="torch", device="cuda", dtype=torch.float64)
    assert calls
    assert out.details == {"dispatch": {"backend": "tenuon"}}
    np.testing.assert_allclose(out.Cl.cpu().numpy(), ref.Cl, rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(out.Cm.cpu().numpy(), ref.Cm, rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(out.Cp.cpu().numpy(), np.asarray(ref.Cp), rtol=0.0, atol=1.0e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("batched", [False, True])
def test_tenuon_bodies_line_velocity_matches_reference(tenuon_backend, monkeypatch, batched):
    """The body line field on Tenuon makes one call per case and matches the numpy reference."""
    torch = pytest.importorskip("torch")
    from tenuon import ops as tops
    from ventorum.bodies import aerodynamics as BA
    from ventorum.gpu import bodies as GB

    rng = np.random.default_rng(91)
    cases = 4
    targets = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(cases, 64, 3)))
    points = np.ascontiguousarray(rng.uniform(-0.5, 0.5, size=(32, 3)) * np.array([3.0, 0.2, 0.2]))
    mono = np.ascontiguousarray(rng.standard_normal((cases, 32)))
    dip = np.ascontiguousarray(rng.standard_normal((cases, 32, 3)))
    calls = []
    real = tops.laplace_line_singularity_eval

    def count(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tops, "laplace_line_singularity_eval", count)
    tg = targets if batched else targets[0]
    got = GB._line_velocity(torch.as_tensor(tg, dtype=torch.float64, device="cuda:0"),
                            torch.as_tensor(points, dtype=torch.float64, device="cuda:0"),
                            torch.as_tensor(mono, dtype=torch.float64, device="cuda:0"),
                            torch.as_tensor(dip, dtype=torch.float64, device="cuda:0"))
    assert len(calls) == cases
    ref = np.stack([BA.line_velocity(targets[k] if batched else targets[0], points, mono[k], dip[k])
                    for k in range(cases)])
    assert got.shape == ref.shape
    assert _rel(got.cpu().numpy(), ref) <= 1.0e-11


@pytest.mark.gpu
@pytest.mark.parametrize("precision,with_tail,used", [
    ("float64", True, True),
    ("float64", False, False),
    ("float32", True, True),
    ("float32", False, False),
])
def test_tenuon_bodies_gpu_dispatch_record_names_only_the_backend_that_ran(
        tenuon_backend, monkeypatch, precision, with_tail, used):
    """The GPU body record says tenuon only when the Tenuon line kernel ran in this solve."""
    pytest.importorskip("torch")
    from tenuon import ops as tops
    from ventorum.bodies import SlenderBody

    calls = []
    real = tops.laplace_line_singularity_eval

    def count(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tops, "laplace_line_singularity_eval", count)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    wing = vt.LiftingSurface(name="Wing", semi_span=5.0)
    surfaces = [wing]
    if with_tail:
        surfaces.append(vt.LiftingSurface(
            name="Tail", semi_span=2.0, position=np.array([4.0, 0.0, 1.2]),
            sections=[vt.WingSection(y_frac=e, chord=0.7) for e in (0.0, 1.0)],
        ))
    body = SlenderBody(name="Fuselage", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 1.0, 1.0, 0.0])
    ac = vt.Aircraft(surfaces=surfaces, ref_point=[0.5, 0.0, 0.0])
    ac.bodies.append(body)
    st = vt.SolverSettings(solver_type="vlm", n_panels=16)
    res = vt.VortexLatticeSolver().solve_sweep(ac, vt.FlightCondition(V_inf=35.0), st, np.radians([2.0, 6.0]))
    backends = res[0].details["dispatch"]["backends"]
    if used:
        assert calls and backends["bodies"] == "tenuon"
    else:
        assert calls == [] and backends["bodies"] == "torch"


@pytest.mark.gpu
def test_tenuon_bodies_gpu_solve_matches_cpu(tenuon_backend):
    """A GPU solve with slender bodies on Tenuon matches the CPU result and names the backend."""
    pytest.importorskip("torch")
    from ventorum.bodies import SlenderBody

    wing = vt.LiftingSurface(name="Wing", semi_span=5.0)
    tail = vt.LiftingSurface(
        name="Tail", semi_span=2.0, position=np.array([4.0, 0.0, 1.2]),
        sections=[vt.WingSection(y_frac=e, chord=0.7) for e in (0.0, 1.0)],
    )
    body = SlenderBody(name="F", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 1.0, 1.0, 0.0])
    aircraft = vt.Aircraft(surfaces=[wing, tail], ref_point=[0.5, 0.0, 0.0], bodies=[body])
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=16)
    gpu.set_device("cpu")
    cpu = vt.analyze(aircraft.clone(), condition, settings)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = vt.analyze(aircraft.clone(), condition, settings)
    dispatch = new.details["dispatch"]
    assert dispatch["device"] == "gpu"
    assert dispatch["backends"]["bodies"] == "tenuon"
    assert dispatch["backends"]["influence"] == "tenuon"
    for key in ("CL", "CY", "CDi", "Cm", "Cl", "Cn"):
        a = float(getattr(cpu.totals, key) or 0.0)
        b = float(getattr(new.totals, key) or 0.0)
        assert b == pytest.approx(a, rel=1.0e-9, abs=1.0e-12), key
    np.testing.assert_allclose(new.details["body_loads"][0].force, cpu.details["body_loads"][0].force,
                               rtol=1.0e-9, atol=1.0e-12)
