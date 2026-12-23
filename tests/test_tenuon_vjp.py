# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon VJP kernels (lattice forward and adjoint).

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

import numpy as np
import pytest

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
    """Select the Tenuon kernel backend with a test record for this capability set."""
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
    gpu.set_kernel_backend("tenuon")
    yield


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    return diff / scale if scale > 0 else diff


@pytest.mark.gpu
def test_tenuon_vjp_horseshoe_and_trefftz(tenuon_backend):
    """The Tenuon forward and VJP kernels match the PyTorch reference kernels to round-off."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import vjp_kernels_tenuon as TU
    from ventorum.gpu import vjp_kernels_torch as TR
    from ventorum.gpu.tenuon_parity import _vjp_inputs
    from ventorum.sensitivity import kernels as K

    dev = torch.device("cuda:0")
    c = _vjp_inputs(40, 40)
    g = {}
    for key, value in c.items():
        if not isinstance(value, np.ndarray):
            continue
        if value.dtype == np.float64:
            g[key] = torch.as_tensor(value, dtype=torch.float64, device=dev)
        else:
            g[key] = torch.as_tensor(value.astype(np.int64), dtype=torch.int64, device=dev)
    topo = K.Topology(g["src_group"], g["target_group"], g["target_id"], g["target_edge"], g["src_id"],
                      g["edge_a"], g["edge_b"], g["col_index"], int(c["n_cols"]), True, 40, "cuda")
    args = (g["targets"], g["target_vec"], g["seg_a"], g["seg_b"], g["end_a"], g["end_b"], g["ray_dir"],
            g["src_rc2"], g["target_rc2"], g["weight"])
    # Forward modes: the projection matrix rows and the induced velocity.
    W_new = TU.horseshoe_forward(0, *args, topo)
    W_ref = TR.horseshoe_forward(0, *args, topo)
    assert W_new.shape == W_ref.shape
    assert _rel(W_new.cpu().numpy(), W_ref.cpu().numpy()) <= 1.0e-11
    V_new = TU.horseshoe_forward(1, g["targets"], None, g["seg_a"], g["seg_b"], g["end_a"], g["end_b"],
                                 g["ray_dir"], g["src_rc2"], g["target_rc2"], g["weight"], topo)
    V_ref = TR.horseshoe_forward(1, g["targets"], None, g["seg_a"], g["seg_b"], g["end_a"], g["end_b"],
                                 g["ray_dir"], g["src_rc2"], g["target_rc2"], g["weight"], topo)
    assert _rel(V_new.cpu().numpy(), V_ref.cpu().numpy()) <= 1.0e-11
    # Matrix-mode VJP and vector-mode VJP.
    t_new = TU.horseshoe_vjp(*args, g["adj_matrix"], topo)
    t_ref = TR.horseshoe_vjp(*args, g["adj_matrix"], topo)
    assert len(t_new) == len(t_ref) == 10
    for k, (a, b) in enumerate(zip(t_new, t_ref)):
        assert a.shape == b.shape, (k, a.shape, b.shape)
        assert _rel(a.cpu().numpy(), b.cpu().numpy()) <= 1.0e-11, k
    v_new = TU.horseshoe_vjp(g["targets"], g["target_vec"], g["seg_a"], g["seg_b"], g["end_a"], g["end_b"],
                             g["ray_dir"], g["src_rc2"], g["target_rc2"], g["weight"], None, topo)
    v_ref = TR.horseshoe_vjp(g["targets"], g["target_vec"], g["seg_a"], g["seg_b"], g["end_a"], g["end_b"],
                             g["ray_dir"], g["src_rc2"], g["target_rc2"], g["weight"], None, topo)
    # Mode 1 backward: the adjoint velocity is the target vector, with no matrix adjoint.
    for k, (a, b) in enumerate(zip(v_new, v_ref)):
        if b is None:
            continue
        assert _rel(a.cpu().numpy(), b.cpu().numpy()) <= 1.0e-11, k
    # Trefftz forward and VJP.
    groups = (g["src_group"], g["target_group"], True)
    tz_args = (g["targets"], g["target_vec"], g["p2d_src"], g["p2d_str"], g["axis"], g["src_rc2"],
               g["target_rc2"], groups)
    f_new = TU.trefftz_forward(*tz_args)
    f_ref = TR.trefftz_forward(*tz_args)
    assert _rel(f_new.cpu().numpy(), f_ref.cpu().numpy()) <= 1.0e-11
    tz_new = TU.trefftz_vjp(*tz_args, g["adj_2d"])
    tz_ref = TR.trefftz_vjp(*tz_args, g["adj_2d"])
    for k, (a, b) in enumerate(zip(tz_new, tz_ref)):
        assert a.shape == b.shape, (k, a.shape, b.shape)
        assert _rel(a.cpu().numpy(), b.cpu().numpy()) <= 1.0e-11, k
    # The VJP backend selection names Tenuon for float64 partials, and the kernels that run for float32 partials.
    assert K.available("tenuon", "cuda")
    assert K.resolve("kernels", "cuda", 40, "float64")[1] == "tenuon"
    assert K.resolve("kernels", "cuda", 40, "float32")[1] == ("warp" if gpu.warp_available() else "torch_kernels")


@pytest.mark.gpu
def test_forced_vjp_tenuon_on_gpu_without_gpu_record_warns(tmp_path, monkeypatch):
    """set_vjp_backend('tenuon') on a CUDA call without a GPU parity record falls back with a warning."""
    _need_tenuon()
    pytest.importorskip("torch")
    from ventorum.hardware import profile as prof
    from ventorum.sensitivity import kernels as K
    from ventorum.utils import tenuon_parity as tup

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    prof.reset_profile_cache()
    tup.reset_cache()
    old_forced = K.get_forced_backend()
    try:
        K.set_vjp_backend("tenuon")
        with pytest.warns(RuntimeWarning, match="parity record"):
            path, backend = K.resolve("auto", "cuda")
        fallback = "warp" if gpu.warp_available() else "torch_kernels"
        assert path == "kernels" and backend == fallback
    finally:
        K.set_vjp_backend(old_forced)
        prof.reset_profile_cache()
        tup.reset_cache()


@pytest.mark.gpu
def test_tuner_vjp_step_runs_tenuon_kernels_only_in_float64(tenuon_backend, monkeypatch):
    """Counted kernel calls of the GPU VJP tuner step (no times): Tenuon is a candidate only where its kernels run."""
    from collections import Counter

    from tenuon import ops as tops

    from ventorum.gpu import vjp_kernels as warp_kernels
    from ventorum.hardware import tuner

    if not gpu.warp_available():
        pytest.skip("needs the Warp VJP kernels as the other candidate")
    counts = Counter()

    def count(module, name, label):
        real = getattr(module, name)

        def counted(*args, **kwargs):
            counts[label] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    for name in ("biot_savart_open_polyline_masked_forward", "biot_savart_open_polyline_vjp",
                 "biot_savart_2d_proj", "biot_savart_2d_proj_vjp"):
        count(tops, name, "tenuon")
    for name in ("horseshoe_forward", "horseshoe_vjp", "trefftz_forward", "trefftz_vjp"):
        count(warp_kernels, name, "warp")
    rows = {}
    real_grad_fn = tuner._grad_fn

    def counting_grad_fn(ac, st, device):
        fn = real_grad_fn(ac, st, device)
        precision = gpu.get_precision()

        def run(backend):
            before = counts.copy()
            out = fn(backend)
            if device == "cuda":
                rows[precision, backend] = dict(counts - before)
            return out

        return run

    monkeypatch.setattr(tuner, "_grad_fn", counting_grad_fn)
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, repeats, warm=0.5: (fn(), 1.0)[1])
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    ac, st = tuner._wing(6, 2)
    choices, times = tuner._measure_grad_vjp("small", ac, st, 2, lambda _msg: None, quick=False)
    assert set(rows) == {("float32", "warp"), ("float32", "torch_kernels"), ("float32", "torch"),
                         ("float64", "warp"), ("float64", "torch_kernels"), ("float64", "tenuon"),
                         ("float64", "torch")}
    # Each compiled candidate runs its own kernels and no other ones.
    assert rows["float64", "tenuon"].get("tenuon", 0) > 0 and "warp" not in rows["float64", "tenuon"]
    for precision in ("float32", "float64"):
        assert rows[precision, "warp"].get("warp", 0) > 0 and "tenuon" not in rows[precision, "warp"]
        for backend in ("torch_kernels", "torch"):
            assert rows[precision, backend] == {}
    # Equal times: the incumbent stays in both precisions.
    assert choices["gpu"] == {"float32": "warp", "float64": "warp"}
    assert "tenuon" in times["gpu"]["float64"] and "tenuon" not in times["gpu"]["float32"]


def _count_vjp_operators(monkeypatch):
    """Count the calls of the Tenuon operators that the VJP wrappers use; return the counter."""
    from collections import Counter

    from tenuon import ops as tops

    counts = Counter()
    for name in ("biot_savart_open_polyline_masked_forward", "biot_savart_open_polyline_vjp",
                 "biot_savart_2d_proj", "biot_savart_2d_proj_vjp"):
        real = getattr(tops, name)

        def counted(*args, _real=real, _name=name, **kwargs):
            counts[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(tops, name, counted)
    return counts


def _vjp_case(flap: float = 0.0):
    """Return a small wing with an optional flap deflection [rad], the condition and the settings."""
    import ventorum as vt

    controls = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.8, hinge_x_c=0.7, deflection=flap)] if flap else []
    wing = vt.LiftingSurface(name="w", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.2), vt.WingSection(y_frac=1.0, chord=0.6)], controls=controls)
    return (vt.Aircraft(name="w", surfaces=[wing]), vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0)),
            vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4))


@pytest.mark.gpu
def test_forced_tenuon_vjp_in_float32_names_warp_and_gives_the_reason(tenuon_backend, monkeypatch):
    """A forced Tenuon VJP: float32 gradients run the Warp kernels, name them and say why; float64 runs Tenuon."""
    pytest.importorskip("torch")
    import warnings

    import ventorum as vt
    from ventorum.sensitivity import kernels as K

    fallback = "warp" if gpu.warp_available() else "torch_kernels"
    gpu.set_kernel_backend("auto")
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", gpu._precision)
    counts = _count_vjp_operators(monkeypatch)
    case = _vjp_case()
    ios = dict(outputs=("CL", "CDi", "Cm"), wrt=("alpha", "nodes"))
    results = {}
    for precision in ("float32", "float64"):
        gpu.set_precision(precision)
        for forced in (None, "tenuon"):
            monkeypatch.setattr(K, "_forced", forced)
            counts.clear()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                res = vt.gradients(*case, **ios)
            results[precision, forced] = (res, dict(counts))
    res, calls = results["float32", "tenuon"]
    assert res.device == "cuda" and res.precision_gradient == "float32"
    assert res.partials == f"kernels:{fallback}" and calls == {}
    notes = [note for note in res.notes if "Tenuon" in note]
    assert len(notes) == 1 and "float64" in notes[0] and "float32" in notes[0]
    # The same bits as the run without the forced backend, which has no such note.
    ref, _ = results["float32", None]
    assert ref.partials == res.partials and not [note for note in ref.notes if "Tenuon" in note]
    for output in ios["outputs"]:
        assert res.jacobian[output]["alpha"] == ref.jacobian[output]["alpha"]
        for tag in ("le", "te"):
            np.testing.assert_array_equal(res.jacobian[output]["nodes"]["w"][tag], ref.jacobian[output]["nodes"]["w"][tag])
    res, calls = results["float64", "tenuon"]
    assert res.partials == "kernels:tenuon"
    assert calls["biot_savart_open_polyline_vjp"] > 0 and calls["biot_savart_2d_proj_vjp"] > 0
    assert not [note for note in res.notes if "Tenuon" in note]
    # gradient_vjp returns no notes: the forced backend that cannot run gives a warning there.
    gpu.set_precision("float32")
    monkeypatch.setattr(K, "_forced", "tenuon")
    with pytest.warns(RuntimeWarning, match="Tenuon.*float64"):
        vt.gradient_vjp(*case, seeds={"CL": 1.0}, wrt=("alpha",))


@pytest.mark.gpu
def test_tenuon_vjp_with_leg_nodes_names_the_other_kernels_in_a_note(tenuon_backend, monkeypatch):
    """A deflected flap gives leg nodes: the horseshoe products run on Warp, and a note says so."""
    pytest.importorskip("torch")
    import ventorum as vt
    from ventorum.sensitivity import kernels as K

    gpu.set_kernel_backend("auto")
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    monkeypatch.setattr(K, "_forced", "tenuon")
    counts = _count_vjp_operators(monkeypatch)
    res = vt.gradients(*_vjp_case(flap=np.radians(8.0)), outputs=("CL", "CDi"), wrt=("alpha", "nodes"))
    assert counts["biot_savart_open_polyline_vjp"] == counts["biot_savart_open_polyline_masked_forward"] == 0
    assert counts["biot_savart_2d_proj_vjp"] > 0
    assert res.partials == "kernels:tenuon"
    notes = [note for note in res.notes if "Tenuon" in note]
    assert len(notes) == 1 and "leg" in notes[0] and ("Warp" in notes[0] or "PyTorch" in notes[0])


@pytest.mark.gpu
def test_v1_gradient_uses_the_forced_tenuon_vjp_with_the_float32_setting(tenuon_backend, monkeypatch):
    """The V1 gradient step runs in float64 also with the float32 setting, so the forced Tenuon kernels run there."""
    pytest.importorskip("torch")
    import warnings

    import ventorum as vt
    from ventorum.sensitivity import kernels as K

    gpu.set_kernel_backend("auto")
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(K, "_forced", "tenuon")
    counts = _count_vjp_operators(monkeypatch)
    alpha = np.radians(np.linspace(-10.0, 15.0, 51))
    polar = vt.TabulatedAirfoil(alpha=alpha, Cl_data=2.0 * np.pi * alpha - 4.0 * alpha ** 3,
                                Cd_data=0.01 + 0.02 * alpha ** 2, Cm_data=np.full_like(alpha, -0.02), Re=1.0e6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = vt.gradients(*_vjp_case(), outputs=("CL",), wrt=("alpha",), coupling="v1", polars=polar)
    assert res.device == "cuda" and res.precision_primal == "float32" and res.precision_gradient == "float64"
    assert res.partials == "kernels:tenuon" and counts["biot_savart_open_polyline_vjp"] > 0
    assert not [note for note in res.notes if "Tenuon" in note]
