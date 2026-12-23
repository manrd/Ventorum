# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon backend: capability probe and lazy loader.

Tenuon is an optional kernel library. Importing Ventorum must not import
Tenuon, and no code path may assume that Tenuon is installed. This module is
the single place that imports Tenuon. It is imported by the kernels that
can run on Tenuon, on their first call only.

The capability probe checks the Tenuon functions and keyword arguments that
the Ventorum wrappers call, and it runs small smoke calls on the private
``tenuon._tenuon`` entry points, whose signatures are not introspectable.
The version string alone never decides availability: builds with the same
version can differ in their operators and in their CPU or GPU backends.

Each operator of ``tenuon.ops`` reads ``torch.Tensor`` when ``sys.modules`` has
the name ``torch``. While another thread imports PyTorch (some seconds at its
first use in a process), the module is there without this name, and every
operator call would fail. :func:`ops` therefore waits for such an import.

Public API
----------
probe(refresh=False) -> ProbeResult
    Return the cached capability result of this process.
reset() -> None
    Forget the cached probe result (for tests and tools).
available() -> bool
    Return True when Tenuon is installed and its capability probe passes.
capability_key() -> str
    Return the short hash that identifies the capability set of this process.
require() -> None
    Raise ``RuntimeError`` with the missing capabilities if the probe fails.
load() -> Any
    Import and return the ``tenuon`` module; raise ``RuntimeError`` if unavailable.
ops() -> Any
    Return the operators of ``tenuon.ops``, safe next to an import of PyTorch, or None.
core() -> Any
    Return ``tenuon._tenuon`` or None.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

#: Functions of ``tenuon.ops`` that the Ventorum wrappers call.
#: Each entry is ``(minimum positional arguments, required keyword names)``.
REQUIRED_OPS: dict[str, tuple[int, tuple[str, ...]]] = {
    "precompute_polygons_3d": (1, ()),
    "laplace_polygon_matrices": (2, ("plane_limit", "far_field_ratio", "far_field_mode", "layout")),
    "laplace_polygon_pair_system": (
        5,
        ("plane_limit", "far_field_ratio", "far_field_mode", "layout", "out_dtype", "want_double"),
    ),
    "laplace_polygon_double_sets": (2, ("plane_limit", "far_field_ratio", "far_field_mode", "layout", "out_dtype")),
    "laplace_polygon_velocity_single": (2, ("plane_limit", "far_field_ratio", "far_field_mode", "out_dtype")),
    "laplace_polygon_velocity_double": (
        2,
        ("reg_radius", "far_field_ratio", "far_field_mode", "out_dtype"),
    ),
    "matrix_copy_layout": (1, ("layout", "out")),
    "matrix_add_layout": (2, ("layout", "out")),
    "biot_savart_open_polyline_eval": (
        2,
        ("ray_dir", "strength", "rc2", "src_group", "target_group", "target_rc2", "use_cross_group",
         "include_segments", "include_rays", "regularization"),
    ),
    "biot_savart_open_polyline_matrix": (
        3,
        ("ray_dir", "scale", "rc2", "src_group", "target_group", "target_rc2", "use_cross_group", "col_index",
         "n_cols", "include_segments", "include_rays", "regularization", "layout"),
    ),
    "biot_savart_open_polyline_tensor": (
        2,
        ("ray_dir", "scale", "rc2", "src_group", "target_group", "target_rc2", "use_cross_group",
         "include_segments", "include_rays", "regularization"),
    ),
    "biot_savart_closed_loop_tensor": (2, ("side_nodes", "side_counts", "rc2")),
    "biot_savart_closed_loop_eval": (2, ("side_nodes", "side_counts", "weight", "rc2")),
    "biot_savart_closed_loop_matrix": (3, ("side_nodes", "side_counts", "rc2", "layout")),
    "biot_savart_polyline_diff_eval": (
        4,
        ("weight", "rc2", "src_group", "target_group", "target_rc2", "use_cross_group"),
    ),
    "biot_savart_polyline_diff_tensor": (4, ("rc2", "src_group", "target_group", "target_rc2", "use_cross_group")),
    "biot_savart_open_polyline_masked_forward": (
        7,
        ("target_vec", "target_rc2", "src_group", "target_group", "target_id", "src_id", "target_edge", "edge_a",
         "edge_b", "weight", "col_index", "n_cols", "matrix_mode", "use_cross_group", "num_threads", "node_a",
         "node_b", "node_flags", "edge_ka", "edge_kb", "chain_end_a", "chain_end_b", "chain_next"),
    ),
    "biot_savart_open_polyline_vjp": (
        8,
        ("target_rc2", "src_group", "target_group", "target_id", "src_id", "target_edge", "edge_a", "edge_b",
         "weight", "col_index", "adj_matrix", "use_cross_group", "num_threads", "node_a", "node_b",
         "node_flags", "edge_ka", "edge_kb", "chain_end_a", "chain_end_b", "chain_next"),
    ),
    "biot_savart_2d_proj": (
        5,
        ("rc2", "src_group", "target_group", "target_rc2", "use_cross_group", "num_threads"),
    ),
    "biot_savart_2d_proj_vjp": (
        6,
        ("rc2", "src_group", "target_group", "target_rc2", "use_cross_group", "num_threads"),
    ),
    "laplace_2d_segment_stream_linear": (3, ("mirror_y_sign", "clean_eta_tol")),
    "laplace_2d_segment_stream_const": (3, ("branch", "include_theta", "mirror_y_sign", "clean_eta_tol")),
    "laplace_2d_segment_velocity_linear": (3, ("mirror_y_sign",)),
    "laplace_2d_segment_velocity_const": (3, ("mirror_y_sign", "clean_eta_tol")),
    "block3_schur_reduce": (4, ()),
    "block3_schur_recover": (4, ()),
    "linear_residual_check": (3, ()),
    "sparse_dense_chain_update": (5, ()),
}

#: Private entry points of ``tenuon._tenuon`` that the wrappers call with
#: positional arguments. Each one needs a small smoke call.
REQUIRED_CORE = (
    "biot_savart_2d_proj_into",
    "laplace_2d_segment_velocity_eval_into",
    "block3_schur_rhs_reduce_into",
    "laplace_line_singularity_eval_into",
)


@dataclass(frozen=True)
class ProbeResult:
    """Result of the Tenuon capability probe.

    Attributes
    ----------
    ok : bool
        True when Tenuon imports and all required functions, keywords and
        smoke calls pass.
    version : str or None
        ``tenuon.__version__`` when the module imports, else None.
    backends : tuple of str
        Backend names reported by ``tenuon.available_backends()``.
    missing : tuple of str
        Each missing function, keyword or failed smoke call.
    error : str or None
        Import error text when the module cannot be imported, else None.
    capabilities : dict
        Optional capability queries (CPU features, CUDA and cuSOLVER
        compile flags, and a hash of the required operators).
    capability_key : str
        Short hash of the capability set: the version, the backends, the
        optional capabilities and the missing list.
    """

    ok: bool
    version: str | None
    backends: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    error: str | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)
    capability_key: str = ""


#: One capability probe runs at a time: threads that need the first one share its result.
_probe_lock = threading.RLock()
_result: ProbeResult | None = None
_module: Any = None


def _wait_for_torch() -> None:
    """Wait until an import of PyTorch that another thread started is complete.

    The import system waits here as for every second import of a module. It
    returns at once when the import is complete.
    """
    if sys.modules.get("torch") is None:
        return
    try:
        importlib.import_module("torch")
    except Exception:  # noqa: BLE001 - the error belongs to the thread that imports PyTorch
        pass


class _OpsBeforeTorch:
    """The operators of ``tenuon.ops`` for a process that has not imported PyTorch.

    Another thread can start the import of PyTorch between the lookup of an
    operator and its call. The operator then raises ``AttributeError`` at its
    start, before it computes (see the module docstring). The call waits for
    the import and runs again.
    """

    def __init__(self, module: Any) -> None:
        self._module = module

    def __getattr__(self, name: str) -> Any:
        operator = getattr(self._module, name)
        if not callable(operator):
            return operator

        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                return operator(*args, **kwargs)
            except AttributeError:
                if sys.modules.get("torch") is None:
                    raise
            _wait_for_torch()
            return operator(*args, **kwargs)

        return call


def _safe_ops(module: Any) -> Any:
    """Return the operators of *module* (``tenuon.ops``) for calls next to an import of PyTorch in another thread."""
    if sys.modules.get("torch") is None:
        return _OpsBeforeTorch(module)
    _wait_for_torch()
    return module


def _import_tenuon() -> Any:
    """Import and return the tenuon module, or raise the import error."""
    return importlib.import_module("tenuon")


def _check_signature(fn: Any, min_pos: int, keywords: tuple[str, ...]) -> list[str]:
    """Return a list of missing positional or keyword parameters of *fn*."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return ["signature is not introspectable"]
    params = sig.parameters
    positional = 0
    has_var_keyword = False
    for p in params.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            positional += 1
        elif p.kind == p.VAR_KEYWORD:
            has_var_keyword = True
    problems: list[str] = []
    if positional < min_pos:
        problems.append(f"needs {min_pos} positional arguments, has {positional}")
    if not has_var_keyword:
        for kw in keywords:
            p = params.get(kw)
            if p is None or p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                problems.append(f"missing keyword {kw!r}")
    return problems


def _smoke_core(core: Any, ops_mod: Any) -> list[str]:
    """Run one tiny call of each private entry point; return failed names."""
    import numpy as np

    failed: list[str] = []
    try:
        targets = np.array([[1.0, 0.5, 0.2], [2.0, 0.1, 0.0]], dtype=np.float64)
        normals = np.tile([0.0, 0.0, 1.0], (2, 1))
        sources = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        strength = np.array([1.0, 0.5], dtype=np.float64)
        out = np.empty(2, dtype=np.float64)
        core.biot_savart_2d_proj_into(
            targets, normals, sources, strength, (1.0, 0.0, 0.0),
            np.array([0.01, 0.02]), 0.0, None, None, None, False, out, None, 0,
        )
        if not bool(np.all(np.isfinite(out))):
            failed.append("biot_savart_2d_proj_into: non-finite output")
    except Exception as exc:  # noqa: BLE001 - report any failure as a missing capability
        failed.append(f"biot_savart_2d_proj_into: {type(exc).__name__}: {exc}")
    try:
        pts = np.array([[1.0, 0.5], [2.0, 0.1]], dtype=np.float64)
        seg_start = np.array([[0.0, 0.0]], dtype=np.float64)
        seg_end = np.array([[0.0, 1.0]], dtype=np.float64)
        ga = np.array([1.0], dtype=np.float64)
        gb = np.array([0.5], dtype=np.float64)
        out = np.empty((2, 2), dtype=np.float64)
        core.laplace_2d_segment_velocity_eval_into(
            pts, seg_start, seg_end, ga, gb, None, 0.0, 0.0, 1e-12, out, None, 0,
        )
        if not bool(np.all(np.isfinite(out))):
            failed.append("laplace_2d_segment_velocity_eval_into: non-finite output")
    except Exception as exc:  # noqa: BLE001
        failed.append(f"laplace_2d_segment_velocity_eval_into: {type(exc).__name__}: {exc}")
    try:
        points = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        monopole = np.array([1.0], dtype=np.float64)
        dipole = np.array([[0.1, 0.2, 0.3]], dtype=np.float64)
        out = np.empty((2, 3), dtype=np.float64)
        core.laplace_line_singularity_eval_into(targets, points, monopole, dipole, out, None, 0)
        if not bool(np.all(np.isfinite(out))):
            failed.append("laplace_line_singularity_eval_into: non-finite output")
    except Exception as exc:  # noqa: BLE001
        failed.append(f"laplace_line_singularity_eval_into: {type(exc).__name__}: {exc}")
    try:
        n = 2
        jac = np.tile(np.eye(3 * n, dtype=np.float64), (1, 1, 1))
        rhs = np.ones((1, 3 * n), dtype=np.float64)
        order = np.array([[1, 0]], dtype=np.int64)
        parents = np.full((1, n, 2), -1, dtype=np.int64)
        a, b, bad, pivots, scale = ops_mod.block3_schur_reduce(jac, rhs, order, parents)
        if not (a.shape == (3, 1, n, n) and b.shape == (3, 1, n) and bool(np.all(np.isfinite(b)))):
            failed.append("block3_schur_reduce: unexpected output shape")
    except Exception as exc:  # noqa: BLE001
        failed.append(f"block3_schur_reduce: {type(exc).__name__}: {exc}")
        return failed
    try:
        out_b = np.empty_like(b)
        core.block3_schur_rhs_reduce_into(
            jac, rhs, order, parents, b,
            np.ascontiguousarray(bad, dtype=np.bool_),
            np.ascontiguousarray(pivots, dtype=np.int64),
            np.ascontiguousarray(scale, dtype=np.float64),
            out_b, None, 0,
        )
        if not bool(np.all(np.isfinite(out_b))):
            failed.append("block3_schur_rhs_reduce_into: non-finite output")
    except Exception as exc:  # noqa: BLE001
        failed.append(f"block3_schur_rhs_reduce_into: {type(exc).__name__}: {exc}")
    return failed


def _optional_capabilities(mod: Any) -> dict[str, Any]:
    """Read the optional feature queries of *mod* without raising."""
    caps: dict[str, Any] = {}
    for name in ("cpu_has_avx2", "cpu_has_avx512", "cuda_compiled", "cusolver_compiled", "rocm_compiled"):
        fn = getattr(mod, name, None)
        if callable(fn):
            try:
                caps[name] = bool(fn())
            except Exception:  # noqa: BLE001 - an optional query never decides availability
                caps[name] = None
    try:
        caps["backends"] = sorted(str(b) for b in mod.available_backends())
    except Exception:  # noqa: BLE001
        caps["backends"] = []
    return caps


def _key(version: str | None, backends: tuple[str, ...], missing: tuple[str, ...],
         capabilities: dict[str, Any], ok: bool) -> str:
    """Return a short stable hash of the capability set."""
    payload = {
        "ok": bool(ok),
        "version": version,
        "backends": list(backends),
        "missing": list(missing),
        "capabilities": {k: v for k, v in sorted(capabilities.items()) if k != "backends"},
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def probe(refresh: bool = False) -> ProbeResult:
    """Return the capability probe result, cached for this process.

    Parameters
    ----------
    refresh : bool, default=False
        Run the probe again and replace the cached result.

    Returns
    -------
    ProbeResult
        The capability result. It never raises: an import error or a failed
        smoke call is reported in ``missing`` or ``error``.
    """
    if _result is not None and not refresh:
        return _result
    with _probe_lock:
        # Another thread can have run the probe while this thread waited.
        if _result is not None and not refresh:
            return _result
        return _run_probe()


def _run_probe() -> ProbeResult:
    """Run the capability probe and keep its result (the caller holds the lock)."""
    global _result, _module
    missing: list[str] = []
    error: str | None = None
    version: str | None = None
    backends: tuple[str, ...] = ()
    caps: dict[str, Any] = {}
    mod: Any = None
    try:
        mod = _import_tenuon()
    except (ImportError, OSError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - a broken binary must not break Ventorum imports
        error = f"{type(exc).__name__}: {exc}"
    if mod is not None:
        try:
            version = str(getattr(mod, "__version__", "")) or None
        except Exception:  # noqa: BLE001
            version = None
        caps = _optional_capabilities(mod)
        backends = tuple(caps.get("backends", ()))
        try:
            ops_mod = mod.ops
            core_mod = mod._tenuon
        except Exception as exc:  # noqa: BLE001
            ops_mod = core_mod = None
            missing.append(f"tenuon.ops or tenuon._tenuon: {type(exc).__name__}: {exc}")
        if ops_mod is not None:
            for name, (min_pos, keywords) in REQUIRED_OPS.items():
                fn = getattr(ops_mod, name, None)
                if not callable(fn):
                    missing.append(f"tenuon.ops.{name}: missing")
                    continue
                problems = _check_signature(fn, min_pos, keywords)
                for problem in problems:
                    missing.append(f"tenuon.ops.{name}: {problem}")
        if core_mod is not None:
            for name in REQUIRED_CORE:
                fn = getattr(core_mod, name, None)
                if not callable(fn):
                    missing.append(f"tenuon._tenuon.{name}: missing")
            if not any(m.startswith("tenuon._tenuon.") for m in missing) and ops_mod is not None:
                failed = _smoke_core(core_mod, _safe_ops(ops_mod))
                missing.extend(f"tenuon._tenuon.{item}" for item in failed)
    ok = mod is not None and not missing and error is None
    _module = mod if ok else None
    _result = ProbeResult(
        ok=ok,
        version=version,
        backends=backends,
        missing=tuple(missing),
        error=error,
        capabilities=caps,
        capability_key=_key(version, backends, tuple(missing), caps, ok),
    )
    return _result


def reset() -> None:
    """Forget the cached probe result and the loaded module (for tests and tools)."""
    global _result, _module
    _result = None
    _module = None


def available() -> bool:
    """Return True when Tenuon imports and every required capability is present."""
    return bool(probe().ok)


def capability_key() -> str:
    """Return the short hash of the capability set of this process."""
    return probe().capability_key


def require() -> None:
    """Raise ``RuntimeError`` with the missing capabilities when Tenuon is unavailable."""
    result = probe()
    if not result.ok:
        detail = result.error or ", ".join(result.missing) or "unknown reason"
        raise RuntimeError(f"The Tenuon backend is not available: {detail}")


def load() -> Any:
    """Import and return the ``tenuon`` module, or raise ``RuntimeError``."""
    require()
    return _module


def ops() -> Any:
    """Return the operators of ``tenuon.ops``, or None when Tenuon is not available.

    The calls are safe while another thread imports PyTorch (see the module
    docstring): they wait for the end of the import. Take the operators again
    for each kernel call; do not keep them.
    """
    result = probe()
    if not result.ok or _module is None:
        return None
    return _safe_ops(_module.ops)


def core() -> Any:
    """Return ``tenuon._tenuon``, or None when Tenuon is not available."""
    result = probe()
    if not result.ok or _module is None:
        return None
    return _module._tenuon
