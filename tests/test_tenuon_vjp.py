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
    # The VJP backend selection names Tenuon.
    assert K.available("tenuon", "cuda")
    assert K.resolve("kernels", "cuda", 40)[1] == "tenuon"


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
