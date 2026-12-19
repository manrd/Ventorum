"""Check the build-time guards and the memory estimate of the CUDA panel march."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_panel3d_unsteady import _wing

import ventorum as vt
from ventorum import gpu

torch = pytest.importorskip("torch")


def _mismatch(name, kind):
    """Return the shared pair function signature with one changed argument."""
    from inspect import getclosurevars

    import warp as wp

    from ventorum.panel3d.kernels_warp import _kernels

    pair_c = getclosurevars(_kernels("float64")["doublet_pair"].func).nonlocals["pair_c"]
    types = dict(pair_c.input_types)
    if kind == "ndim":
        # The old march passed one tolerance column to a two-column band.
        types[name] = wp.array(dtype=wp.float64)
    elif kind == "dtype":
        types[name] = wp.array2d(dtype=wp.float32)
    elif kind == "name":
        types = {("renamed" if key == name else key): value for key, value in types.items()}
    else:
        del types[name]
    return SimpleNamespace(input_types=types)


@pytest.mark.parametrize(("name", "kind"), [
    ("ptol", "ndim"), ("cen", "dtype"), ("diam", "name"), ("use_far", "missing"),
])
def test_pair_signature_mismatch_raises_at_build(monkeypatch, name, kind):
    """Refuse a shared device function that does not take the march arguments."""
    if not gpu.warp_available():
        pytest.skip("The panel march needs Warp.")
    from ventorum.gpu import panel_march_wake as wake

    pair_c = _mismatch(name, kind)

    def doublet_pair():
        return pair_c

    monkeypatch.setattr(wake, "_kernels", lambda precision: {"doublet_pair": SimpleNamespace(func=doublet_pair)})
    wake._build.cache_clear()
    try:
        with pytest.raises(TypeError, match="pair_c"):
            wake._build()
    finally:
        wake._build.cache_clear()


@pytest.mark.parametrize(("points", "shed", "attached"), [(1, 0, 3), (37, 5, 5), (50, 40000, 9)])
def test_wake_workspace_estimate_matches_allocation(points, shed, attached):
    """Compare the estimated wake workspace [B] with the allocated buffers."""
    from ventorum.gpu.panel_march_wake import _wake_workspace, _wake_workspace_bytes

    work = _wake_workspace(torch.zeros((points, 3), dtype=torch.float64), shed, attached)
    assert _wake_workspace_bytes(points, shed, attached) == sum(a.nelement() * a.element_size() for a in work)


def test_march_memory_check_uses_workspace_size(monkeypatch):
    """Include the allocated wake workspace [B] in the march memory check."""
    from ventorum.gpu import panel_march
    from ventorum.gpu.panel_march_wake import _wake_workspace_bytes

    n, ns, rows = 30, 4, 7
    solver = SimpleNamespace(
        centroids=np.zeros((n, 3)), wake=SimpleNamespace(wake_up=np.zeros(ns, dtype=int)),
        mesh=SimpleNamespace(half=False), _grad_op=SimpleNamespace(nnz=0), kutta="morino", _gpu_device="cuda",
    )
    monkeypatch.setattr(panel_march.panel_gpu, "required_bytes", lambda *args, **kwargs: 0)
    monkeypatch.setattr(panel_march.panel_gpu, "free_device_bytes", lambda device: 10**12)
    panel_march._check_memory(solver, rows, False, False, False)
    calls = []

    def spy(*args):
        calls.append(args)
        return 10**15

    monkeypatch.setattr(panel_march, "_wake_workspace_bytes", spy)
    with pytest.raises(panel_march._MarchMemoryError):
        panel_march._check_memory(solver, rows, False, False, False)
    assert calls == [(n, rows * ns, ns)]
    assert _wake_workspace_bytes(n, rows * ns, ns) > 0


@pytest.mark.gpu
def test_steady_start_keeps_largest_residual(monkeypatch):
    """Report the larger residual of the two solves of a steady start."""
    if not gpu.available() or not gpu.warp_available():
        pytest.skip("The panel march needs CUDA and Warp.")
    from ventorum.gpu.panel_march import GPUPanelStepper
    from ventorum.gpu.panel_march_solve import PanelMarchSolve

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    solve = PanelMarchSolve.solve
    residuals = []

    def record(self, *args, **kwargs):
        mu, residual = solve(self, *args, **kwargs)
        if not residuals:
            # Mark the first solve so that only a maximum can keep it.
            residual = residual + 0.25
        residuals.append(float(residual))
        return mu, residual

    monkeypatch.setattr(PanelMarchSolve, "solve", record)
    try:
        settings = vt.SolverSettings(solver_type="panel3d", n_chord=6, panel_cache=False)
        core = GPUPanelStepper.from_aircraft(
            _wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.04), settings,
            backend="gpu", precision="float64", n_steps=3, initial_wake="steady",
        )
        core.advance(x=0, y=0, z=0, roll=0, pitch=0.01, yaw=0,
                     x_dot=0, y_dot=0, z_dot=0, roll_dot=0, pitch_dot=0, yaw_dot=0)
        assert len(residuals) == 2
        assert residuals[0] > residuals[1]
        assert core.max_residual == residuals[0]
        core.release_gpu()
    finally:
        gpu.release()
