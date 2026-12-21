# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon CUDA versions of the 3-D panel influence kernels.

The functions call the public Tenuon Laplace polygon operators
(https://github.com/manrd/Tenuon, MIT): ``precompute_polygons_3d`` for the
panel geometry and ``laplace_polygon_matrices``, ``laplace_polygon_double_sets``,
``laplace_polygon_single_matvec`` and ``laplace_polygon_pair_system`` for the
source and doublet potentials. The Tenuon operator set has no double-layer
matrix-free product, so :func:`doublet_pair_matvec_tenuon` uses the Warp or
PyTorch kernel of the fallback backend. The panel geometry handles are kept
per panel array content on the device (the operator takes a snapshot of the
corners); the operating arrays are rounded to float32 only on output, the
assembly runs in float64 in Tenuon.
"""

from __future__ import annotations

import numpy as np

from ventorum.panel3d.kernels_torch import BLOCK_BYTES, RHS_CHUNK  # noqa: F401 - module attributes of gpu.py

__all__ = [
    "influence_matrices_tenuon",
    "doublet_pair_matrix_tenuon",
    "doublet_pair_matvec_tenuon",
    "source_matrix_tenuon",
    "source_rhs_tenuon",
    "source_pair_rhs_tenuon",
    "pair_system_tenuon",
    "geometry_bytes",
    "release_geometry",
]

_GEOM_CACHE: dict = {}
_GEOM_CACHE_MAX = 32


def geometry_bytes() -> int:
    """Return the float64 corner bytes of the cached Tenuon panel geometry handles [B].

    A geometry handle keeps derived geometry on the device that its interface
    does not expose; the corner array of each cached panel set is the lower
    bound of the device memory that the cache holds.
    """
    return int(sum(int(entry[2]) for entry in _GEOM_CACHE.values()))


def release_geometry() -> int:
    """Remove the cached Tenuon panel geometry handles; return the freed corner bytes [B]."""
    freed = geometry_bytes()
    _GEOM_CACHE.clear()
    return freed


def _torch_device(device):
    """Return the CUDA torch device of *device* (None selects the current device)."""
    import torch

    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("The Tenuon panel kernels need a CUDA GPU, but PyTorch finds none.")
        return torch.device("cuda", torch.cuda.current_device())
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"The Tenuon panel kernels run on a CUDA device, not on {dev}.")
    if not torch.cuda.is_available():
        raise RuntimeError("The Tenuon panel kernels need a CUDA GPU, but PyTorch finds none.")
    return dev


def _precision_name(dtype, *arrays) -> str:
    """Return 'float32' or 'float64' of *dtype*, or read the inputs when *dtype* is None."""
    if dtype is None:
        if not arrays:
            return "float64"
        names = []
        for a in arrays:
            dt = getattr(a, "dtype", None)
            if dt is None:
                names.append("float64")
            else:
                text = str(dt).lower()
                names.append("float32" if "float32" in text else "float64")
        return "float32" if all(name == "float32" for name in names) else "float64"
    text = str(dtype).lower()
    if "float32" in text:
        return "float32"
    if "float64" in text or "double" in text:
        return "float64"
    raise ValueError(f"The Tenuon panel kernels use float32 or float64, not {dtype!r}.")


def _torch_dtype(name: str):
    import torch

    return torch.float64 if name == "float64" else torch.float32


def _as_tensor(x, dev, dtype):
    """Return *x* as a contiguous device tensor (a copy for a read-only numpy array)."""
    import torch

    if isinstance(x, torch.Tensor):
        return x.to(device=dev, dtype=dtype).contiguous()
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if not a.flags.writeable:
        a = a.copy()
    return torch.as_tensor(a, dtype=dtype, device=dev)


def _host_array(x) -> np.ndarray:
    """Return *x* as a contiguous float64 numpy array."""
    import torch

    if isinstance(x, torch.Tensor):
        return np.ascontiguousarray(x.detach().to("cpu").numpy(), dtype=np.float64)
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def _geometry(ops, panels, dev):
    """Return the Tenuon polygon geometry handle of *panels* (cached by array content)."""
    import torch

    host = _host_array(panels)
    key = (id(panels), host.shape, str(dev))
    entry = _GEOM_CACHE.get(key)
    if entry is not None and entry[0].shape == host.shape and np.array_equal(entry[0], host):
        return entry[1]
    corners = torch.as_tensor(host, dtype=torch.float64, device=dev)
    handle = ops.precompute_polygons_3d(corners)
    if len(_GEOM_CACHE) >= _GEOM_CACHE_MAX:
        _GEOM_CACHE.clear()
    _GEOM_CACHE[key] = (host.copy(), handle, int(host.nbytes))
    return handle


def _stream(dev):
    import torch

    return torch.cuda.current_stream(dev)


def _far_mode(far_ratio: float) -> tuple[float, str]:
    return float(far_ratio), "quadrupole"


def influence_matrices_tenuon(collocation, panels, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute the source potentials B and doublet potentials C on the CUDA device with Tenuon."""
    import torch
    from tenuon import ops

    dev = _torch_device(device)
    precision = _precision_name(dtype, collocation, panels)
    tdt = _torch_dtype(precision)
    pts = _as_tensor(collocation, dev, torch.float64)
    host = _host_array(panels)
    n_t, n_m = int(pts.shape[0]), int(host.shape[0])
    if n_t == 0 or n_m == 0:
        return (torch.empty((n_t, n_m), dtype=tdt, device=dev),
                torch.empty((n_t, n_m), dtype=tdt, device=dev))
    geom = _geometry(ops, panels, dev)
    ratio, mode = _far_mode(far_ratio)
    C, B = ops.laplace_polygon_matrices(
        pts, geom, plane_limit="minus_normal", far_field_ratio=ratio, far_field_mode=mode,
        out_dtype=precision, layout="row_major", stream=_stream(dev))
    return B, C


def source_matrix_tenuon(points, panels, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute only the source potential matrix ``B`` on the CUDA device with Tenuon.

    The caller passes a preallocated single-layer output, so the operator does
    not allocate the doublet matrix that this path does not use. The assembly
    runs in float64; *dtype* selects the dtype of the returned matrix.
    """
    import torch
    from tenuon import ops

    dev = _torch_device(device)
    precision = _precision_name(dtype, points, panels)
    tdt = _torch_dtype(precision)
    pts = _as_tensor(points, dev, torch.float64)
    host = _host_array(panels)
    n_t, n_m = int(pts.shape[0]), int(host.shape[0])
    if n_t == 0 or n_m == 0:
        return torch.empty((n_t, n_m), dtype=tdt, device=dev)
    geom = _geometry(ops, panels, dev)
    ratio, mode = _far_mode(far_ratio)
    out_single = torch.empty((n_t, n_m), dtype=tdt, device=dev)
    _out_double, out_single = ops.laplace_polygon_matrices(
        pts, geom, plane_limit="minus_normal", far_field_ratio=ratio, far_field_mode=mode,
        out_double=None, out_single=out_single, layout="row_major", stream=_stream(dev))
    return out_single


def doublet_pair_matrix_tenuon(points, panels_a, panels_b, sign: float = 1.0, far_ratio: float = 5.0,
                               device=None, dtype=None, out_dtype=None, block_rows: int | None = None):
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` on the CUDA device with Tenuon."""
    import torch
    from tenuon import ops

    dev = _torch_device(device)
    kern_prec = _precision_name(dtype, points, panels_a)
    out_prec = kern_prec if out_dtype is None else _precision_name(out_dtype, points, panels_a)
    tg = _as_tensor(points, dev, torch.float64)
    ratio, mode = _far_mode(far_ratio)
    geoms = [_geometry(ops, panels_a, dev)]
    weights = [1.0]
    if panels_b is not None:
        geoms.append(_geometry(ops, panels_b, dev))
        weights.append(float(sign))
    return ops.laplace_polygon_double_sets(
        tg, geoms, weights=weights, plane_limit="minus_normal", far_field_ratio=ratio,
        far_field_mode=mode, out_dtype=out_prec, layout="row_major", stream=_stream(dev))


def doublet_pair_matvec_tenuon(points, panels_a, panels_b, sign: float, x, far_ratio: float = 5.0,
                               device=None, block_rows: int | None = None):
    """Compute ``(C_a + sign * C_b) @ x`` in float64 with the fallback kernel (Tenuon has no double-layer matvec)."""
    from ventorum import gpu

    if gpu.warp_available():
        from ventorum.panel3d import kernels_warp as mod

        return mod.doublet_pair_matvec_warp(points, panels_a, panels_b, sign, x, far_ratio=far_ratio,
                                            device=device, block_rows=block_rows)
    from ventorum.panel3d import kernels_torch as mod

    return mod.doublet_pair_matvec_torch(points, panels_a, panels_b, sign, x, far_ratio=far_ratio,
                                         device=device, block_rows=block_rows)


def source_pair_rhs_tenuon(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
                           device=None, dtype=None):
    """Compute ``(B(points, panels_a) + sign * B(points, panels_b)) @ sigma`` in float64 with Tenuon."""
    import torch
    from tenuon import ops

    dev = _torch_device(device)
    tg = _as_tensor(points, dev, torch.float64)
    sig = _as_tensor(sigma, dev, torch.float64)
    squeeze = sig.ndim == 1
    if squeeze:
        sig = sig.reshape(-1, 1)
    ratio, mode = _far_mode(far_ratio)
    stream = _stream(dev)
    geom_a = _geometry(ops, panels_a, dev)
    result = ops.laplace_polygon_single_matvec(
        tg, geom_a, sig, plane_limit="minus_normal", far_field_ratio=ratio, far_field_mode=mode, stream=stream)
    if panels_b is not None:
        geom_b = _geometry(ops, panels_b, dev)
        other = ops.laplace_polygon_single_matvec(
            tg, geom_b, sig, plane_limit="minus_normal", far_field_ratio=ratio, far_field_mode=mode, stream=stream)
        result = result + float(sign) * other
    return result.reshape(-1) if squeeze else result


def source_rhs_tenuon(points, panels, sigma, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute ``B(points, panels) @ sigma`` in float64 with Tenuon."""
    return source_pair_rhs_tenuon(points, panels, None, 1.0, sigma, far_ratio=far_ratio, device=device, dtype=dtype)


def pair_system_tenuon(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
                       device=None, dtype=None, out_dtype=None, block_rows: int | None = None):
    """Compute the doublet pair matrix ``C_a + sign C_b`` and the source pair RHS with Tenuon."""
    import torch
    from tenuon import ops

    dev = _torch_device(device)
    kern_prec = _precision_name(dtype, points, panels_a)
    out_prec = kern_prec if out_dtype is None else _precision_name(out_dtype, points, panels_a)
    tg = _as_tensor(points, dev, torch.float64)
    sig = _as_tensor(sigma, dev, torch.float64)
    squeeze = sig.ndim == 1
    if squeeze:
        sig = sig.reshape(-1, 1)
    ratio, mode = _far_mode(far_ratio)
    geom_a = _geometry(ops, panels_a, dev)
    geom_b = _geometry(ops, panels_b, dev) if panels_b is not None else None
    C, R = ops.laplace_polygon_pair_system(
        tg, geom_a, geom_b, pair_scale=float(sign), density=sig, plane_limit="minus_normal",
        far_field_ratio=ratio, far_field_mode=mode, out_dtype=out_prec, want_double=True,
        stream=_stream(dev))
    if R is None:
        R = torch.zeros((int(tg.shape[0]), int(sig.shape[1])), dtype=torch.float64, device=dev)
    return C, (R.reshape(-1) if squeeze else R)
