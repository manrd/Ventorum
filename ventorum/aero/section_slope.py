"""Linear incidence feedback on a fixed multi-row vortex lattice.

S. Gallay and E. Laurendeau (2015, AIAA Journal 53, Eqs. 22-23) match a
section law by a change in incidence. V. Proulx-Cabana et al. (2022,
Fluids 7, section 2.7) use this principle on a vortex lattice. Ventorum
calibrates the linear law on the actual section with the discrete vortices
of C. Coulliette and A. Plotkin (1996, Aeronautical Journal 100, section 3.2).
See the vortex-lattice theory manual for the elimination and its limits.
"""

from __future__ import annotations

import numpy as np

from ventorum.core.errors import ValidityError


def correction_rows(a, b, cp, normal_bc, frac, chord, chord_dir, normal, a0, xp):
    """Return the signed update [1/m] for each row of each strip.

    The bound endpoints *a*, *b* and control points *cp* are in m. Project
    them at the same span fraction *frac* onto the strip chord and normal.
    The target *a0* [1/rad] is the free-air tangent at zero chord incidence.
    Use the same clean strip chord [m] for the isolated and wing lifts.
    *xp* is numpy or the tensor module of the adjoint.
    """
    ns = chord.shape[0]
    shape = (ns, -1, 3)
    left = a.reshape(shape)
    q = left + frac.reshape(ns, 1, 1) * (b.reshape(shape) - left)
    p = cp.reshape(shape)
    nb = normal_bc.reshape(shape)

    def project(direction):
        # Work relative to the first vortex to remove the strip offset.
        axis = direction[:, None, :]
        x = ((p - q[:, :1]) * axis).sum(-1)
        y = ((q - q[:, :1]) * axis).sum(-1)
        return x[:, :, None] - y[:, None, :], (nb * axis).sum(-1)

    dx, nx = project(chord_dir)
    dz, nz = project(normal)
    r2 = dx * dx + dz * dz
    if xp is np:
        if not np.all(np.isfinite(a0) & (a0 > 0)):
            raise ValidityError("The fixed control points need a finite positive section lift slope [1/rad].")
        if np.any(r2 == 0):
            raise ValidityError("A control point coincides with a vortex in the projected section.")
    # Unit onset speed. The derivative of the incidence residual is nz.
    a2 = (nx[:, :, None] * dz - nz[:, :, None] * dx) / (2 * np.pi * r2)
    try:
        u = xp.linalg.solve(a2, -nz[:, :, None])
    except np.linalg.LinAlgError as exc:
        raise ValidityError("The isolated section influence matrix is singular.") from exc
    slope = 2 * u[:, :, 0].sum(-1) / chord
    if xp is np and not np.all(np.isfinite(slope) & (slope > 0)):
        raise ValidityError("The isolated section must have a finite positive lift slope [1/rad].")
    k = 1 / a0 - 1 / slope
    return nz * (-2 * k / chord)[:, None]


def lattice_rows(lattice) -> np.ndarray:
    """Compute the correction [1/m] from the current geometry, including flap turns."""
    return correction_rows(lattice.a, lattice.b, lattice.cp, lattice.normal_bc, lattice.cp_frac,
                           lattice.chord, lattice.chord_dir, lattice.normal, lattice.a0, np)


def steady_rows(lattice) -> np.ndarray:
    """Keep the strip terms [1/m] with the fixed geometry of a steady sweep."""
    rows = lattice.geom_cache.get("section_slope_rows")
    if rows is None:
        rows = lattice_rows(lattice)
        rows.flags.writeable = False
        lattice.geom_cache["section_slope_rows"] = rows
    return rows


def check_feedback(response: np.ndarray, eps: float) -> None:
    """Reject a singularity on the path from zero to full incidence feedback.

    With the signed update U S, the determinant ratio at fraction t is
    det(I + t S A^-1 U). A real eigenvalue at or below -1 crosses a pole.
    Use the precision of the assembled matrix to resolve the endpoint.
    """
    values = np.linalg.eigvals(response)
    tol = eps * response.shape[-1] * np.maximum(1.0, abs(values))
    if np.any((abs(values.imag) <= tol) & (values.real <= -1 + tol)):
        raise ValidityError(
            "The fixed control point correction crosses a singular system in ground effect. "
            "Increase the clearance or use the control point shift."
        )


def check_ground(matrix: np.ndarray, rows: np.ndarray, *, rings: bool = False) -> None:
    """Check the real ground system before adding the strip blocks [1/m].

    Each column of U carries the signed change on one strip. S sums its
    horseshoe strengths or takes the last cumulative ring strength [m^2/s].
    Check all modes even if the current right-hand side is zero.
    """
    ns, nc = rows.shape
    forcing = np.zeros((ns * nc, ns))
    forcing[np.arange(ns * nc), np.repeat(np.arange(ns), nc)] = rows.ravel()
    try:
        u = np.linalg.solve(matrix, forcing).reshape(ns, nc, ns)
        check_feedback(u[:, -1] if rings else u.sum(axis=1), np.finfo(matrix.dtype).eps)
    except np.linalg.LinAlgError as exc:
        raise ValidityError("The ground system is singular before the section slope correction.") from exc
