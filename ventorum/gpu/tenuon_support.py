# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Capability check of the optional Tenuon kernel library for the GPU pipelines.

Tenuon (https://github.com/manrd/Tenuon, MIT) is the owner's kernel library.
This module holds the one capability check of the Tenuon GPU kernel set: it
imports Tenuon lazily inside a guard, calls its capability queries, checks the
CUDA (or ROCm) backend, the compiled solver support, the supported version
range and the operator signatures that the Ventorum wrappers call. The answer
is cached for the process. Without Tenuon, or with Tenuon not selected, the GPU
pipelines never import Tenuon and every result is the same.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import sys
import threading

#: Lowest and highest (exclusive) supported Tenuon version.
TENUON_MIN = (0, 7, 0)
TENUON_MAX = (1, 0, 0)

#: Operators of ``tenuon.ops`` and the keyword arguments that the wrappers pass.
TENUON_API = {
    "biot_savart_open_polyline_matrix": (
        "ray_dir", "scale", "rc2", "src_group", "col_index", "n_cols", "target_group", "target_rc2",
        "use_cross_group", "include_segments", "include_rays", "layout", "out", "stream"),
    "biot_savart_open_polyline_tensor": (
        "ray_dir", "scale", "rc2", "src_group", "target_group", "target_rc2", "use_cross_group",
        "include_segments", "include_rays", "out", "stream"),
    "biot_savart_open_polyline_eval": (
        "ray_dir", "strength", "rc2", "src_group", "target_group", "target_rc2", "use_cross_group",
        "include_segments", "include_rays", "out", "stream"),
    "biot_savart_open_polyline_masked_forward": (
        "target_vec", "target_rc2", "src_group", "target_group", "target_id", "src_id", "target_edge",
        "edge_a", "edge_b", "weight", "col_index", "n_cols", "matrix_mode", "use_cross_group", "stream"),
    "biot_savart_open_polyline_vjp": (
        "target_rc2", "src_group", "target_group", "target_id", "src_id", "target_edge", "edge_a",
        "edge_b", "weight", "col_index", "adj_matrix", "use_cross_group", "stream"),
    "biot_savart_2d_proj": (
        "rc2", "src_group", "target_group", "target_rc2", "use_cross_group", "out", "stream"),
    "biot_savart_2d_proj_vjp": (
        "rc2", "src_group", "target_group", "target_rc2", "use_cross_group", "stream"),
    "precompute_polygons_3d": ("indices", "n_verts", "stream"),
    "laplace_polygon_matrices": (
        "plane_limit", "far_field_ratio", "far_field_mode", "layout", "out_dtype", "out_double",
        "out_single", "stream"),
    "laplace_polygon_double_sets": (
        "poly_geoms", "weights", "plane_limit", "far_field_ratio", "far_field_mode", "layout",
        "out_dtype", "out", "stream"),
    "laplace_polygon_single_matvec": ("plane_limit", "far_field_ratio", "far_field_mode", "out", "stream"),
    "laplace_polygon_pair_system": (
        "pair_scale", "density", "plane_limit", "far_field_ratio", "far_field_mode", "layout",
        "out_dtype", "want_double", "out_double", "out_rhs", "stream"),
    "laplace_2d_segment_stream_linear": (
        "mirror_y_sign", "clean_eta_tol", "out_1", "out_2", "stream"),
    "laplace_2d_segment_velocity_linear": ("mirror_y_sign", "out_1", "out_2", "stream"),
    "laplace_line_singularity_eval": ("out", "stream"),
}

_lock = threading.Lock()
_tenuon_status: tuple[bool, str | None] | None = None
_tenuon_meta: dict = {}


def _parse_version(version) -> tuple[int, int, int] | None:
    """Return the numeric version tuple of *version* (e.g. ``0.7.0``), or None."""
    if not isinstance(version, str):
        return None
    parts = []
    for part in version.strip().split("."):
        digits = ""
        for char in part:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) == 3:
            break
    if not parts:
        return None
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _call_flag(tenuon, name: str) -> bool:
    """Return the boolean capability query *name* of *tenuon* (False if it is absent or fails)."""
    fn = getattr(tenuon, name, None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001 - a broken query means no support
        return False


def _missing_api(ops) -> list[str]:
    """Return the required operators (with absent keyword arguments) that *ops* lacks."""
    missing = []
    for name, keywords in TENUON_API.items():
        fn = getattr(ops, name, None)
        if fn is None or not callable(fn):
            missing.append(name)
            continue
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            missing.append(name)
            continue
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        absent = [key for key in keywords if key not in params]
        if absent:
            missing.append(f"{name}({', '.join(absent)})")
    dense = getattr(ops, "DenseLU", None)
    if dense is None or not callable(getattr(dense, "factorize", None)) or not callable(getattr(dense, "solve", None)):
        missing.append("DenseLU")
    return missing


def lattice_device():
    """Return the CUDA device of the lattice pipelines (:data:`ventorum.gpu.engine.DEVICE`) as a torch device.

    The parity check runs on this device, and its GPU name is a key of the
    parity record. With more than one GPU it can differ from the current
    CUDA device of PyTorch.
    """
    import torch

    from ventorum.gpu import engine

    return torch.device(engine.DEVICE)


def device_name(device) -> str | None:
    """Return the GPU name of the CUDA *device*, or None when PyTorch cannot give it."""
    try:
        import torch

        return str(torch.cuda.get_device_name(device))
    except Exception:  # noqa: BLE001 - no device name
        return None


def _probe() -> tuple[bool, str | None, dict]:
    """Probe Tenuon once; return (available, reason, metadata)."""
    from ventorum import gpu

    ok, reason = gpu._check()
    if not ok:
        return False, f"The GPU pipelines cannot run: {reason}", {}
    try:
        spec = importlib.util.find_spec("tenuon")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return False, "Tenuon is not installed (optional package 'tenuon').", {}
    try:
        tenuon = importlib.import_module("tenuon")
        ops = importlib.import_module("tenuon.ops")
    except (ImportError, OSError) as exc:
        hint = ""
        if sys.platform == "win32" and os.environ.get("CUDA_PATH") is None:
            hint = " On Windows, set CUDA_PATH to the CUDA toolkit folder before the import."
        return False, f"Tenuon cannot be imported ({type(exc).__name__}).{hint}", {}
    except Exception as exc:  # noqa: BLE001 - a broken installation
        return False, f"Tenuon cannot be imported ({type(exc).__name__}).", {}
    version = getattr(tenuon, "__version__", None)
    try:
        backends = sorted({str(b).lower() for b in tenuon.available_backends()})
    except Exception as exc:  # noqa: BLE001 - a broken capability query
        return False, f"Tenuon cannot report its backends ({type(exc).__name__}).", {}
    cuda_compiled = _call_flag(tenuon, "cuda_compiled")
    cusolver_compiled = _call_flag(tenuon, "cusolver_compiled")
    rocm_compiled = _call_flag(tenuon, "rocm_compiled")
    rocsolver_compiled = _call_flag(tenuon, "rocsolver_compiled")
    meta = {
        "version": version if isinstance(version, str) else None,
        "backends": backends,
        "cuda_compiled": cuda_compiled,
        "cusolver_compiled": cusolver_compiled,
        "rocm_compiled": rocm_compiled,
        "rocsolver_compiled": rocsolver_compiled,
        "gpu": None,
        "capabilities": {
            "version": version if isinstance(version, str) else None,
            "backends": backends,
            "cuda_compiled": cuda_compiled,
            "cusolver_compiled": cusolver_compiled,
            "rocm_compiled": rocm_compiled,
            "rocsolver_compiled": rocsolver_compiled,
        },
    }
    meta["gpu"] = device_name(lattice_device())
    parsed = _parse_version(version)
    if parsed is None or parsed < TENUON_MIN or parsed >= TENUON_MAX:
        return False, (f"Tenuon version {version!r} is outside the supported range "
                       f">={TENUON_MIN[0]}.{TENUON_MIN[1]}.{TENUON_MIN[2]},<{TENUON_MAX[0]}.{TENUON_MAX[1]}.0."), meta
    has_cuda = "cuda" in backends and cuda_compiled and cusolver_compiled
    has_rocm = "rocm" in backends and rocm_compiled and rocsolver_compiled
    if not backends or not any(name in backends for name in ("cuda", "rocm")):
        return False, (f"Tenuon has no GPU backend in this build (available backends: {backends}); "
                       "install the CUDA build of Tenuon."), meta
    if "cuda" in backends and not has_cuda and "rocm" not in backends:
        return False, "Tenuon was built without the CUDA or cuSOLVER support that the GPU wrappers need.", meta
    if "rocm" in backends and not has_rocm and "cuda" not in backends:
        return False, "Tenuon was built without the ROCm or rocSOLVER support that the GPU wrappers need.", meta
    missing = _missing_api(ops)
    if missing:
        return False, ("This Tenuon build lacks the operators that the GPU wrappers need: "
                       + ", ".join(missing) + "."), meta
    return True, None, meta


def tenuon_available() -> tuple[bool, str | None]:
    """Return (available, reason) for the Tenuon GPU kernel set; the probe runs once per process.

    The probe calls the capability queries of Tenuon, checks the supported
    version range, the CUDA (or ROCm) backend, the compiled solver support and
    the signatures of the operators that the wrappers call. A missing Tenuon,
    or a Tenuon import that fails (for example a missing CUDA runtime library),
    gives False with the reason and imports nothing further.
    """
    global _tenuon_status, _tenuon_meta
    with _lock:
        if _tenuon_status is not None:
            return _tenuon_status
        old_capabilities = _tenuon_meta.get("capabilities")
        ok, reason, meta = _probe()
        if old_capabilities is not None and old_capabilities != meta.get("capabilities"):
            # A new probe with another capability set: the old geometry handles
            # were built by the old Tenuon build and must not be reused.
            module = sys.modules.get("ventorum.panel3d.kernels_tenuon")
            if module is not None:
                module.release_geometry()
        _tenuon_meta = meta
        _tenuon_status = (ok, reason)
        return _tenuon_status


def tenuon_metadata() -> dict:
    """Return the capability data of the probe (version, backends, compiled flags, GPU, capabilities).

    ``"gpu"`` is the name of the GPU of the lattice pipelines (see :func:`lattice_device`).
    """
    tenuon_available()
    return dict(_tenuon_meta)


def tenuon_capabilities() -> dict | None:
    """Return the capability set of the available Tenuon build, or None."""
    ok, _ = tenuon_available()
    if not ok:
        return None
    return dict(_tenuon_meta.get("capabilities") or {})


def tenuon_selected(family: str = "lattice") -> bool:
    """Return True when the resolved GPU kernel backend of *family* is Tenuon.

    The result follows the GPU kernel backend switch: a manual ``"tenuon"``
    selection gives True; a tuned Tenuon choice with a valid parity record
    gives True for the families that it may switch (the lattice and VJP
    kernels, not the 3D panel kernels); the default ``"auto"`` resolution
    gives False. Without a GPU the result is False and Tenuon is not
    imported.

    Parameters
    ----------
    family : str, optional
        Kernel family of :data:`ventorum.gpu.TENUON_FAMILIES`.
    """
    from ventorum import gpu

    if not gpu.available():
        return False
    return gpu.kernel_backend(family) == "tenuon"


def tenuon_manual_selected() -> bool:
    """Return True when the user selected Tenuon for the GPU kernels by hand.

    A manual selection is ``gpu.set_kernel_backend("tenuon")`` or the
    environment variable ``VENTORUM_GPU_KERNELS=tenuon``. A tuned Tenuon
    choice of the machine profile gives False: the 2D panel and body kernels
    use Tenuon only by a manual selection. Without a GPU the result is False
    and Tenuon is not imported.
    """
    from ventorum import gpu

    if not gpu.available():
        return False
    if gpu.get_kernel_backend() != "tenuon":
        return False
    return gpu.kernel_backend("lattice") == "tenuon"
