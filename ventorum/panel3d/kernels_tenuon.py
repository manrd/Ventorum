# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon C++20/OpenMP CPU backend for 3D panel Laplace kernels.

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

References
----------
* J. L. Hess and A. M. O. Smith, "Calculation of potential flow about arbitrary
  bodies", Progress in Aeronautical Sciences 8 (1967) 1-138, Pergamon Press.
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001, section 10.4 and chapter 12.
* A. van Oosterom and J. Strackee, "The solid angle of a plane triangle", IEEE
  Transactions on Biomedical Engineering 30 (1983) 125-126.
* J. D. Jackson, "Classical Electrodynamics", 3rd ed., John Wiley & Sons,
  1999, section 4.1.
"""

from __future__ import annotations

import numpy as np

from ventorum.panel3d import kernels
from ventorum.utils import tenuon as _tp

__all__ = [
    "add_to_fortran_tenuon",
    "copy_to_fortran_tenuon",
    "doublet_pair_matrix_tenuon",
    "doublet_pair_sets_tenuon",
    "doublet_velocity_tenuon",
    "influence_matrices_tenuon",
    "pair_system_tenuon",
    "source_pair_rhs_tenuon",
    "source_rhs_tenuon",
    "source_velocity_tenuon",
]


def _require_tenuon() -> None:
    """Raise ``RuntimeError`` when the optional tenuon package is not available."""
    _tp.require()


def _as_f64_c(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float64 array (Tenuon accepts read-only ndarrays)."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def influence_matrices_tenuon(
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


def doublet_pair_matrix_tenuon(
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


def source_pair_rhs_tenuon(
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


def source_rhs_tenuon(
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
    return source_pair_rhs_tenuon(points, panels, None, 1.0, sigma, far_ratio=far_ratio)


def pair_system_tenuon(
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
