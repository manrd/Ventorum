# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon kernels for the 3-D panel method, on the CPU and on the GPU.

CPU path (C++20/OpenMP)
-----------------------
This module wraps domain-neutral planar polygon Laplace layer operators from
``tenuon.ops`` to provide the same interface and sign conventions as
:mod:`ventorum.panel3d.kernels` and :mod:`ventorum.panel3d.kernels_numba`.

Conventions
-----------
* Geometry and near-field assembly run strictly in float64 arithmetic.
* ``tenuon.ops.laplace_polygon_matrices`` returns ``(double_layer, single_layer)``
  which corresponds to ``(C, B)`` in Ventorum; this wrapper returns ``(B, C)``.
* On-plane limit uses ``plane_limit="minus_normal"`` (body-side limit: +1/2
  inside, +1/4 on an edge, theta / (4 pi) at a corner, 0 outside).
* Far-field expansion uses ``far_field_mode="quadrupole"`` with the caller's
  ``far_ratio`` threshold (default 5.0; ``inf`` selects exact integration).

GPU path (CUDA)
---------------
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

The CPU path runs when the caller does not pass a device or dtype; the GPU
path takes ``device``, ``dtype`` and the other CUDA arguments.

References
----------
* J. L. Hess and A. M. O. Smith, "Calculation of potential flow about arbitrary
  bodies", Progress in Aeronautical Sciences 8 (1967) 1-138, Pergamon Press.
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001, section 10.4 and chapter 12.
* A. van Oosterom and J. Strackee, "The solid angle of a plane triangle", IEEE
  Transactions on Biomedical Engineering 30 (1983) 125-126.
* J. D. Jackson, "Classical Electrodynamics", 3rd ed., John Wiley and Sons,
  1999, section 4.1.
"""

from __future__ import annotations

import numpy as np

from ventorum.panel3d import kernels
from ventorum.panel3d.kernels_torch import BLOCK_BYTES, RHS_CHUNK  # noqa: F401 - module attributes of gpu.py
from ventorum.utils import tenuon as _tp

__all__ = [
    "add_to_fortran_tenuon",
    "copy_to_fortran_tenuon",
    "doublet_pair_matrix_tenuon",
    "doublet_pair_matvec_tenuon",
    "doublet_pair_sets_tenuon",
    "doublet_velocity_tenuon",
    "geometry_bytes",
    "influence_matrices_tenuon",
    "pair_system_tenuon",
    "release_geometry",
    "source_matrix_tenuon",
    "source_pair_rhs_tenuon",
    "source_rhs_tenuon",
    "source_velocity_tenuon",
]


# ---------------------------------------------------------------------------
# CUDA path (device, dtype and the other CUDA arguments select it)
# ---------------------------------------------------------------------------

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


def _influence_matrices_tenuon_cuda(collocation, panels, far_ratio: float = 5.0, device=None, dtype=None):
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


def _doublet_pair_matrix_tenuon_cuda(points, panels_a, panels_b, sign: float = 1.0, far_ratio: float = 5.0,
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


def _source_pair_rhs_tenuon_cuda(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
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


def _source_rhs_tenuon_cuda(points, panels, sigma, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute ``B(points, panels) @ sigma`` in float64 with Tenuon."""
    return _source_pair_rhs_tenuon_cuda(points, panels, None, 1.0, sigma, far_ratio=far_ratio, device=device, dtype=dtype)


def _pair_system_tenuon_cuda(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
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

# ---------------------------------------------------------------------------
# CPU path
# ---------------------------------------------------------------------------

def _require_tenuon() -> None:
    """Raise ``RuntimeError`` when the optional tenuon package is not available."""
    _tp.require()


def _as_f64_c(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float64 array (Tenuon accepts read-only ndarrays)."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _influence_matrices_tenuon_cpu(
    collocation: np.ndarray,
    panels: np.ndarray,
    far_ratio: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute source and doublet potential matrices ``(B, C)`` with Tenuon.

    Parameters
    ----------
    collocation : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the quadrupole expansion runs.

    Returns
    -------
    tuple of numpy.ndarray
        ``(B, C)`` with shape (P, M) in m (source) and [-] (doublet).
    """
    _require_tenuon()
    tops = _tp.ops()
    target_dtype, pts, pa, _, _, _, _, _ = kernels._pair_inputs(collocation, panels, None)
    pts_c = _as_f64_c(pts)
    pa_c = _as_f64_c(pa)
    geom = tops.precompute_polygons_3d(pa_c)
    mat_c, mat_b = tops.laplace_polygon_matrices(
        pts_c,
        geom,
        plane_limit="minus_normal",
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        layout="row_major",
    )
    return mat_b.astype(target_dtype, copy=False), mat_c.astype(target_dtype, copy=False)


def _doublet_pair_matrix_tenuon_cpu(
    points: np.ndarray,
    panels_a: np.ndarray,
    panels_b: np.ndarray | None,
    sign: float = 1.0,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` with Tenuon.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Primary panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Secondary (mirror or image) panel corners with shape (M, 4, 3) in m.
    sign : float, default=1.0
        Multiplier of *panels_b* [-] (+1 or -1).
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the quadrupole expansion runs.

    Returns
    -------
    numpy.ndarray
        Doublet potential sum [-] with shape (P, M).
    """
    _require_tenuon()
    tops = _tp.ops()
    target_dtype, pts, pa, pb, _, _, _, _ = kernels._pair_inputs(points, panels_a, panels_b)
    pts_c = _as_f64_c(pts)
    geom_a = tops.precompute_polygons_3d(_as_f64_c(pa))
    geom_b = tops.precompute_polygons_3d(_as_f64_c(pb)) if pb is not None else None
    mat_c, _ = tops.laplace_polygon_pair_system(
        pts_c,
        geom_a,
        geom_b,
        float(sign),
        None,
        plane_limit="minus_normal",
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        layout="row_major",
        out_dtype="float64",
        want_double=True,
    )
    return mat_c.astype(target_dtype, copy=False)


def _source_pair_rhs_tenuon_cpu(
    points: np.ndarray,
    panels_a: np.ndarray,
    panels_b: np.ndarray | None,
    sign: float,
    sigma: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute ``(B_a + sign * B_b) @ sigma`` with Tenuon without storing ``B``.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Primary panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Secondary panel corners with shape (M, 4, 3) in m, or None.
    sign : float
        Multiplier of *panels_b* [-] (+1 or -1).
    sigma : numpy.ndarray
        Source strengths with shape (M, K) or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the quadrupole expansion runs.

    Returns
    -------
    numpy.ndarray
        Source potentials in m^2/s with shape (P, K) or (P,).
    """
    _require_tenuon()
    tops = _tp.ops()
    _, pts, pa, pb, sig, flat, rhs_dtype, _ = kernels._pair_inputs(points, panels_a, panels_b, sigma)
    pts_c = _as_f64_c(pts)
    sig_c = _as_f64_c(sig)
    geom_a = tops.precompute_polygons_3d(_as_f64_c(pa))
    geom_b = tops.precompute_polygons_3d(_as_f64_c(pb)) if pb is not None else None
    _, rhs = tops.laplace_polygon_pair_system(
        pts_c,
        geom_a,
        geom_b,
        float(sign),
        sig_c,
        plane_limit="minus_normal",
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        want_double=False,
    )
    if flat:
        rhs = rhs.reshape(-1)
    return rhs.astype(rhs_dtype, copy=False)


def _source_rhs_tenuon_cpu(
    points: np.ndarray,
    panels: np.ndarray,
    sigma: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute ``B(points, panels) @ sigma`` with Tenuon without storing ``B``.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    sigma : numpy.ndarray
        Source strengths with shape (M, K) or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the quadrupole expansion runs.

    Returns
    -------
    numpy.ndarray
        Source potentials in m^2/s with shape (P, K) or (P,).
    """
    return _source_pair_rhs_tenuon_cpu(points, panels, None, 1.0, sigma, far_ratio=far_ratio)


def _pair_system_tenuon_cpu(
    points: np.ndarray,
    panels_a: np.ndarray,
    panels_b: np.ndarray | None,
    sign: float,
    sigma: np.ndarray,
    far_ratio: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute doublet pair matrix ``C`` and source pair products ``R`` in one fused pass.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Primary panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Secondary panel corners with shape (M, 4, 3) in m, or None.
    sign : float
        Multiplier of *panels_b* [-] (+1 or -1).
    sigma : numpy.ndarray
        Source strengths with shape (M, K) or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the quadrupole expansion runs.

    Returns
    -------
    tuple of numpy.ndarray
        ``(C, R)`` with shapes (P, M) [-] and (P, K) or (P,) in m^2/s.
    """
    _require_tenuon()
    tops = _tp.ops()
    target_dtype, pts, pa, pb, sig, flat, rhs_dtype, _ = kernels._pair_inputs(
        points, panels_a, panels_b, sigma
    )
    pts_c = _as_f64_c(pts)
    sig_c = _as_f64_c(sig)
    geom_a = tops.precompute_polygons_3d(_as_f64_c(pa))
    geom_b = tops.precompute_polygons_3d(_as_f64_c(pb)) if pb is not None else None
    mat_c, rhs = tops.laplace_polygon_pair_system(
        pts_c,
        geom_a,
        geom_b,
        float(sign),
        sig_c,
        plane_limit="minus_normal",
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        layout="row_major",
        out_dtype="float64",
        want_double=True,
    )
    if flat:
        rhs = rhs.reshape(-1)
    return mat_c.astype(target_dtype, copy=False), rhs.astype(rhs_dtype, copy=False)


def _validate_fortran_input(arr: np.ndarray, name: str) -> None:
    """Validate a 2-D float64 matrix input for layout copy/add operators."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.dtype != np.float64:
        raise ValueError(f"{name} must be a 2-D float64 numpy array.")
    if not (arr.flags.c_contiguous or arr.flags.f_contiguous):
        raise ValueError(f"{name} must be C- or F-contiguous.")


def _validate_fortran_output(a: np.ndarray, out: np.ndarray | None) -> np.ndarray:
    """Allocate or validate a writable Fortran-order float64 work matrix."""
    if out is None:
        return np.empty(a.shape, dtype=np.float64, order="F")
    _validate_fortran_input(out, "out")
    if out.shape != a.shape or not out.flags.f_contiguous or not out.flags.writeable:
        raise ValueError("out must have the input shape and be writable in Fortran order.")
    return out


def copy_to_fortran_tenuon(a: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Copy a 2-D float64 matrix into a Fortran-order work matrix with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    _validate_fortran_input(a, "a")
    dst = _validate_fortran_output(a, out)
    return tops.matrix_copy_layout(a, layout="col_major", out=dst)


def add_to_fortran_tenuon(
    a: np.ndarray,
    b: np.ndarray,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Add two 2-D float64 matrices into a Fortran-order work matrix with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    _validate_fortran_input(a, "a")
    _validate_fortran_input(b, "b")
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape.")
    dst = _validate_fortran_output(a, out)
    return tops.matrix_add_layout(a, b, layout="col_major", out=dst)


def doublet_pair_sets_tenuon(
    points: np.ndarray,
    panels_sets: list[np.ndarray],
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Sum the doublet potentials of several panel sets in one Tenuon pass."""
    _require_tenuon()
    tops = _tp.ops()
    sets = [np.asarray(p) for p in panels_sets]
    if not sets:
        raise ValueError("Supply at least one panel set.")
    shape = sets[0].shape
    if len(shape) != 3 or shape[1:] != (4, 3):
        raise ValueError(f"Each panel set must have shape (M, 4, 3), got {shape}.")
    for panels in sets[1:]:
        if panels.shape != shape:
            raise ValueError(
                "The panel sets of a stacked pair kernel must have the same shape, "
                f"got {shape} and {panels.shape}."
            )
    target_dtype = np.result_type(np.asarray(points).dtype, *(s.dtype for s in sets))
    pts_c = _as_f64_c(points)
    if pts_c.shape[0] == 0 or shape[0] == 0:
        return np.empty((pts_c.shape[0], shape[0]), dtype=target_dtype)
    geoms = [tops.precompute_polygons_3d(_as_f64_c(p)) for p in sets]
    mat = tops.laplace_polygon_double_sets(
        pts_c,
        geoms,
        plane_limit="minus_normal",
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        layout="row_major",
        out_dtype="float64",
    )
    return mat.astype(target_dtype, copy=False)


def source_velocity_tenuon(
    points: np.ndarray,
    panels: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute unit source induced velocity ``+grad(Phi_S)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    target_dtype, pts_f64, pans_f64, _ = kernels._prepare(points, panels)
    if pts_f64.shape[0] == 0 or pans_f64.shape[0] == 0:
        return np.empty((pts_f64.shape[0], pans_f64.shape[0], 3), dtype=target_dtype)
    geom = tops.precompute_polygons_3d(_as_f64_c(pans_f64))
    vel = tops.laplace_polygon_velocity_single(
        _as_f64_c(pts_f64),
        geom,
        plane_limit="minus_normal",
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        out_dtype="float64",
    )
    return vel.astype(target_dtype, copy=False)


def doublet_velocity_tenuon(
    points: np.ndarray,
    panels: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute unit doublet induced velocity ``+grad(Phi_D)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    target_dtype, pts_f64, pans_f64, _ = kernels._prepare(points, panels)
    if pts_f64.shape[0] == 0 or pans_f64.shape[0] == 0:
        return np.empty((pts_f64.shape[0], pans_f64.shape[0], 3), dtype=target_dtype)
    geom = tops.precompute_polygons_3d(_as_f64_c(pans_f64))
    vel = tops.laplace_polygon_velocity_double(
        _as_f64_c(pts_f64),
        geom,
        reg_radius=0.0,
        far_field_ratio=float(far_ratio),
        far_field_mode="quadrupole",
        out_dtype="float64",
    )
    return vel.astype(target_dtype, copy=False)


# ---------------------------------------------------------------------------
# Public dispatch: CPU path without CUDA arguments, CUDA path with them
# ---------------------------------------------------------------------------

def influence_matrices_tenuon(collocation, panels, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute source and doublet potential matrices ``(B, C)`` with Tenuon.

    Without ``device`` and ``dtype`` the CPU kernels run on numpy arrays.
    With them the CUDA kernels run on the device and return tensors.
    """
    if device is not None or dtype is not None:
        return _influence_matrices_tenuon_cuda(collocation, panels, far_ratio=far_ratio, device=device, dtype=dtype)
    return _influence_matrices_tenuon_cpu(collocation, panels, far_ratio=far_ratio)


def doublet_pair_matrix_tenuon(points, panels_a, panels_b, sign: float = 1.0, far_ratio: float = 5.0,
                               device=None, dtype=None, out_dtype=None, block_rows: int | None = None):
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` with Tenuon.

    Without CUDA arguments the CPU kernels run on numpy arrays. With them
    the CUDA kernels run on the device and return tensors.
    """
    if device is not None or dtype is not None or out_dtype is not None or block_rows is not None:
        return _doublet_pair_matrix_tenuon_cuda(
            points, panels_a, panels_b, sign, far_ratio=far_ratio, device=device, dtype=dtype,
            out_dtype=out_dtype, block_rows=block_rows)
    return _doublet_pair_matrix_tenuon_cpu(points, panels_a, panels_b, sign, far_ratio=far_ratio)


def source_pair_rhs_tenuon(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
                           device=None, dtype=None):
    """Compute ``(B_a + sign * B_b) @ sigma`` with Tenuon.

    Without ``device`` and ``dtype`` the CPU kernels run on numpy arrays.
    With them the CUDA kernels run on the device and return tensors.
    """
    if device is not None or dtype is not None:
        return _source_pair_rhs_tenuon_cuda(
            points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio, device=device, dtype=dtype)
    return _source_pair_rhs_tenuon_cpu(points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio)


def source_rhs_tenuon(points, panels, sigma, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute ``B(points, panels) @ sigma`` with Tenuon.

    Without ``device`` and ``dtype`` the CPU kernels run on numpy arrays.
    With them the CUDA kernels run on the device and return tensors.
    """
    if device is not None or dtype is not None:
        return _source_rhs_tenuon_cuda(points, panels, sigma, far_ratio=far_ratio, device=device, dtype=dtype)
    return _source_rhs_tenuon_cpu(points, panels, sigma, far_ratio=far_ratio)


def pair_system_tenuon(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
                       device=None, dtype=None, out_dtype=None, block_rows: int | None = None):
    """Compute the doublet pair matrix ``C_a + sign C_b`` and the source pair RHS with Tenuon.

    Without CUDA arguments the CPU kernels run on numpy arrays. With them
    the CUDA kernels run on the device and return tensors.
    """
    if device is not None or dtype is not None or out_dtype is not None or block_rows is not None:
        return _pair_system_tenuon_cuda(
            points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio, device=device, dtype=dtype,
            out_dtype=out_dtype, block_rows=block_rows)
    return _pair_system_tenuon_cpu(points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio)
