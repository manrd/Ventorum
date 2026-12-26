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


#: Refuse a ground case when the smallest ``abs(1 + mu)`` of the strip feedback is
#: below this value, so that the feedback amplifies a mode by more than 10.
REFUSE_MARGIN = 0.1
#: Give a trust warning and a penalty when the margin is below this value
#: (an amplification between 2 and 10).
WARN_MARGIN = 0.5


def correction_rows(a, b, cp, normal_bc, frac, chord, chord_dir, normal, a0, xp, incidence=None):
    """Return the signed update [1/m] for each row of each strip.

    The bound endpoints *a*, *b* and control points *cp* are in m. Project
    them at the same span fraction *frac* onto the strip chord and normal.
    The target *a0* [1/rad] is the free-air tangent at zero chord incidence.
    Use the same clean strip chord [m] for the isolated and wing lifts.
    *xp* is numpy or the tensor module of the adjoint. *incidence* is the
    change of each boundary residual per unit incidence and speed [-],
    shape (n_panels,). None uses the projection of *normal_bc* on *normal*.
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
    inc = nz if incidence is None else incidence.reshape(ns, -1)
    r2 = dx * dx + dz * dz
    if xp is np:
        if not np.all(np.isfinite(a0) & (a0 > 0)):
            raise ValidityError("The fixed control points need a finite positive section lift slope [1/rad].")
        if np.any(r2 == 0):
            raise ValidityError("A control point coincides with a vortex in the projected section.")
    # Unit onset speed. The derivative of the incidence residual is inc.
    a2 = (nx[:, :, None] * dz - nz[:, :, None] * dx) / (2 * np.pi * r2)
    if xp is np:
        from numpy import linalg
    else:
        from ventorum.gpu import linalg
    try:
        u = linalg.solve(a2, -inc[:, :, None])
    except np.linalg.LinAlgError as exc:
        raise ValidityError("The isolated section influence matrix is singular.") from exc
    slope = 2 * u[:, :, 0].sum(-1) / chord
    if xp is np and not np.all(np.isfinite(slope) & (slope > 0)):
        raise ValidityError("The isolated section must have a finite positive lift slope [1/rad].")
    k = 1 / a0 - 1 / slope
    return inc * (-2 * k / chord)[:, None]


def stretched_rows(a, b, cp, normal_bc, frac, chord, chord_dir, normal, a0, xp, to_s, n_eff, normal_scale):
    """Return the update [1/m] of a Prandtl-Glauert stretched system.

    The stretched system is an incompressible problem on the stretched
    geometry. Thus calibrate the stretched section with the incompressible
    target *a0* [1/rad] and the stretched chord [m]. The physical section
    slope is then a0 / beta. *to_s* maps points [m] and *n_eff* maps
    vectors to the stretched free-stream axes (x divided by beta).
    *normal_scale* multiplies the result of *n_eff* to give the stretched
    surface normal, (beta^2, 1, 1). The incidence residual is physical,
    because the right-hand side of the stretched system is physical.
    """
    ns = chord.shape[0]
    incidence = (normal_bc.reshape(ns, -1, 3) * normal[:, None, :]).sum(-1)
    c = n_eff(chord_dir)
    length = (c * c).sum(-1) ** 0.5
    n = n_eff(normal) * normal_scale
    n = n / ((n * n).sum(-1) ** 0.5)[:, None]
    return correction_rows(to_s(a), to_s(b), to_s(cp), n_eff(normal_bc), frac, chord * length,
                           c / length[:, None], n, a0, xp, incidence=incidence)


def lattice_rows(lattice) -> np.ndarray:
    """Compute the correction [1/m] from the current geometry, including flap turns."""
    return correction_rows(lattice.a, lattice.b, lattice.cp, lattice.normal_bc, lattice.control_frac,
                           lattice.chord, lattice.chord_dir, lattice.normal, lattice.a0, np)


def steady_rows(lattice) -> np.ndarray:
    """Keep the strip terms [1/m] with the fixed geometry of a steady sweep."""
    rows = lattice.geom_cache.get("section_slope_rows")
    if rows is None:
        rows = lattice_rows(lattice)
        rows.flags.writeable = False
        lattice.geom_cache["section_slope_rows"] = rows
    return rows


def check_feedback(response: np.ndarray, eps: float) -> float:
    """Reject a singular or nearly singular incidence feedback and return its margin.

    With the signed update U S, the determinant ratio at fraction t is
    det(I + t S A^-1 U). A real eigenvalue at or below -1 crosses a pole.
    Use the precision of the assembled matrix to resolve the endpoint.
    The margin [-] is the smallest ``abs(1 + mu)`` of the eigenvalues mu. Its
    inverse is the largest amplification of a strip mode by the feedback.
    A margin below :data:`REFUSE_MARGIN` is also refused.
    """
    values = np.linalg.eigvals(response)
    tol = eps * response.shape[-1] * np.maximum(1.0, abs(values))
    margin = float(np.min(abs(1 + values))) if values.size else np.inf
    if np.any((abs(values.imag) <= tol) & (values.real <= -1 + tol)):
        raise ValidityError(
            "The fixed control point correction crosses a singular system in ground effect. "
            "Increase the clearance or use the control point shift."
        )
    if margin < REFUSE_MARGIN:
        raise ValidityError(
            f"The fixed control point correction is nearly singular in ground effect: it amplifies a "
            f"strip mode by {1 / margin:.3g}, above {1 / REFUSE_MARGIN:g}. Increase the clearance or use "
            "the control point shift."
        )
    return margin


def check_ground(matrix: np.ndarray, rows: np.ndarray, *, rings: bool = False) -> float:
    """Check the real ground system before adding the strip blocks [1/m].

    Each column of U carries the signed change on one strip. S sums its
    horseshoe strengths or takes the last cumulative ring strength [m^2/s].
    Check all modes even if the current right-hand side is zero. Return
    the margin of :func:`check_feedback` [-].
    """
    ns, nc = rows.shape
    forcing = np.zeros((ns * nc, ns))
    forcing[np.arange(ns * nc), np.repeat(np.arange(ns), nc)] = rows.ravel()
    try:
        u = np.linalg.solve(matrix, forcing).reshape(ns, nc, ns)
        return check_feedback(u[:, -1] if rings else u.sum(axis=1), np.finfo(matrix.dtype).eps)
    except np.linalg.LinAlgError as exc:
        raise ValidityError("The ground system is singular before the section slope correction.") from exc


def margin_key(normal, offset) -> tuple:
    """Return the cache key of the margin of one ground plane (unit normal, offset [m])."""
    return (np.asarray(normal, dtype=float).tobytes(), float(offset))


def record_margin(lattice, key: tuple, margin: float) -> None:
    """Keep the smallest margin [-] of a ground plane in the lattice cache."""
    store = lattice.geom_cache.setdefault("section_feedback_margin", {})
    store[key] = min(margin, store.get(key, np.inf))


def feedback_warning(margin: float) -> str:
    """Return the trust warning of a small feedback margin [-]."""
    return (
        f"Fixed control points in ground effect: the section slope feedback amplifies a strip mode by "
        f"{1 / margin:.3g} (margin |1 + mu| = {margin:.3g} < {WARN_MARGIN:g}). The linear incidence law "
        "is near its ground pole, so the loads are sensitive to the section slope and the clearance."
    )
