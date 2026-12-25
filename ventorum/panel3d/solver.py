# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Inviscid three-dimensional source-doublet panel solver for Ventorum-3DP.

This module provides the PanelSolver class and the PanelResult dataclass.
It solves the potential flow around arbitrary three-dimensional bodies
and lifting configurations with an internal Dirichlet boundary condition.
It supports symmetry folding about the y = 0 plane on half meshes and
ground effect using the method of images.

Published sources
-----------------
* Morino, L. and Kuo, C. C., 1974, Subsonic potential aerodynamics for
  complex configurations: A general theory, AIAA Journal, Vol. 12, No. 2,
  pp. 191-197.
* Maskew, B., 1987, Program VSAERO Theory Document, NASA CR-4023.
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 9.4 and chapter 12.
* Wieselsberger, C., 1921, Ueber den Fluegelwiderstand in der Naehe des Bodens,
  Zeitschrift fuer Flugtechnik und Motorluftschiffahrt, Vol. 12, No. 10.
* Kinnas, S. A. and Hsin, C. Y., 1992, Boundary element method for the
  analysis of the unsteady flow around extreme propeller geometries,
  AIAA Journal, Vol. 30, No. 3 (iterative pressure Kutta).
* Carson, E. and Higham, N. J., 2018, Accelerating the solution of linear
  systems by iterative refinement in three precisions, SIAM Journal on
  Scientific Computing, 40(2), A817-A847, Algorithm 1.1.
* Higham, N. J., 2002, Accuracy and Stability of Numerical Algorithms,
  2nd ed., SIAM, chapter 12.

Conventions
-----------
* Geometry axes: x aft [m], y right [m], z up [m].
* Flight dynamics body axes moments (AVL convention):
  Cl > 0 right wing down, Cm > 0 nose up, Cn > 0 nose right.
* Boundary condition: Zero total perturbation potential inside the body
  (internal Dirichlet boundary condition).
* Kutta condition: Constant doublet wake strips. Option "morino" sets
  mu_w = mu_upper - mu_lower. Option "pressure" adjusts the wake strengths
  to give equal pressure for the edge-reconstructed trailing-edge velocity
  at a common edge. Separate corners use the ordinary panel gradients.

Configurations and factorizations
---------------------------------
A configuration is the wake and the image system of a set of conditions.
In free air the wake follows the body x axis, so one configuration (and one
factorization of each system) serves all free-air conditions. In ground
effect the wake follows the free stream, parallel to the ground, and the
ground images depend on the attitude and the height, so each (attitude,
height) group is one configuration. Direct solves factorize each group.
The default CPU Morino ground solve reuses an anchor LU at the same
reference-point height and solves later groups with GMRES. The free-air
wake does not turn with the free stream, so the Trefftz plane is normal to
the body x axis. The far-field drag is then the induced force along the
body x axis, not along the free stream: it has a relative term of order
sin^2(alpha) (an estimate: about 1 % of CDi at alpha 6 deg and 7 % at
15 deg). The solver factorizes a system only when a condition needs it. On a half mesh the
symmetric system serves the symmetric unit onsets (u, w, q) and the
antisymmetric system the antisymmetric ones (v, p, r); the antisymmetric
system is factorized only when a condition has sideslip, roll rate or yaw
rate. The solver assembles only the systems that it factorizes: one pass
of the pair kernels of :mod:`ventorum.panel3d.kernels` gives the parity
matrix ``C_self + sign * C_mirror`` and the unit onset right-hand sides
``-(B_self + sign * B_mirror) @ sigma_unit``; the source matrix is never
stored. The free-air parity matrices of the body are kept (without the
wake) for the later configurations; a ground configuration adds its image
parity matrix ``C_image + sign * C_mirror_image`` and the wake strips. A
half mesh needs a flow configuration that is symmetric about
y = 0: in ground effect with sideslip (the wake follows the free stream)
or with bank (the ground normal has a y component) the solver solves the
full mesh instead. ``factorization_count`` counts the factorizations.

Kutta options
-------------
* "morino" (default): linear Morino condition.
* "pressure": Newton iteration on the wake strip strengths with residual
  Cp_upper - Cp_lower at each trailing-edge pair, starting from Morino.
  Use Ventorum's 3D extension and side selection for the auxiliary edge
  potential of Bose (1994) on a common edge. Use ordinary panel gradients
  for separate corners. Report a refusal if pressure cannot close.

Backends
--------
* "numpy" (default): reference kernels and SciPy dense solves on the CPU.
* "numba": compiled CPU kernels with the same formulas; SciPy solves.
* "gpu": Warp kernel assembly on the CUDA device, ``torch.linalg``
  factorization on the device (Tenuon ``DenseLU`` when that GPU kernel
  backend is selected; float64 matrices of 256 rows or more use the
  Tenuon mixed-precision mode, a float32 factor refined in float64), all
  unit onset right-hand sides together in each ``lu_solve`` call, array
  post-processing on the device, results returned as numpy. ``dtype=None``
  follows the Ventorum precision selection (float32 on consumer GPUs is
  accepted). Assembly runs in float64; the matrices are kept, factorized
  and solved in the requested dtype. A float32 solve uses the same factors
  for one correction.
  The residual and the update use float64. If the dense matrices do
  not fit in free device memory, the solver reports the size and stops.
  The gpu backend does no factorization on the CPU and keeps no
  copy of the matrices on the host.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.sparse.linalg

from ventorum.aero.system import freestream_direction, ground_normal, has_rates, rotation_velocity
from ventorum.core.datatypes import FlightCondition
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.panel3d.images import (
    _corner_limit,
    _repeated_corner,
    check_ground_clearance,
    ground_plane_parameters,
    mirror_panels_y,
    reconstruct_full_mesh,
    reflect_panels_plane,
)
from ventorum.panel3d.kernels import (
    _precompute_geometry,
    doublet_potential,
    influence_matrices,
    pair_system,
)
from ventorum.panel3d.kutta import (
    _EdgeGradient,
    _edge_gradient,
    _surface_cp,
    solve_pressure_kutta,
    strip_influence_matrix,
)
from ventorum.panel3d.mesh import PanelMesh, _junction_refusal
from ventorum.panel3d.post import (
    _condition_arrays,
    _force_coefficients_batch,
    _integrate_batch,
    _surface_velocity_batch,
    _trefftz_arms,
    _trefftz_batch,
    _trefftz_drag_and_yaw,
    _trefftz_factors,
    _trefftz_segments,
    _trefftz_side_batch,
    _trefftz_side_force,
    _trefftz_yaw_batch,
    build_surface_gradient_operator,
    compute_surface_velocity_and_cp,
    compute_trefftz_induced_drag,
    integrate_forces_and_moments,
    surface_gradient,
)
from ventorum.panel3d.wake import (
    DEFAULT_WAKE_CHORDS,
    PanelWake,
    _released_wake,
    _trace_strips,
    build_wake,
    check_wake_crossing,
    largest_streamwise_chord,
)

__all__ = ["PanelResult", "PanelSolver", "transposed_lu_solve"]

#: Unit onsets that are symmetric (u, w, q) and antisymmetric (v, p, r)
#: about the y = 0 plane.
_SYM_COLS = (0, 2, 4)
_ASYM_COLS = (1, 3, 5)

#: Tolerance on the y component of the ground normal and of the wake
#: direction for symmetry folding [-] (the same as
#: :func:`ventorum.aero.system.is_symmetric_condition`).
_SYMMETRY_TOL = 1e-12

#: Advice [-] for a wing on a body that touches the ground plane.
_JUNCTION_STRIKE_ADVICE = (
    "Increase the height above the ground, or decrease the angle of attack: a positive angle brings the tail of "
    "the body down."
)

#: Temporary array budget per host or device condition chunk [bytes].
_CONDITION_BATCH_BYTES = 256 * 2**20

#: Host strip budget of the ground attitude LRU cache [bytes].
_ATTITUDE_CACHE_BYTES = 512 * 2**20

#: Retained factor budgets as fractions of device free and host physical memory [-].
_FACTOR_BUDGET_DEVICE_FRACTION = 0.5
_FACTOR_BUDGET_HOST_FRACTION = 0.25
#: Maximum number of solved configurations, including free air [-].
_MAX_CONFIGURATIONS = 256

#: Machine epsilon of float64 [-].
_EPS = float(np.finfo(float).eps)

#: Ground GMRES relative true-residual limit [-] and inner iteration cap [-].
_GROUND_GMRES_RTOL = 1e-10
_GROUND_GMRES_MAXITER = 100
#: GMRES stops on its own (preconditioned) residual. This inner limit is a
#: decade below the true-residual limit, so that a converged solve passes the
#: final true-residual check instead of falling back to a direct factorization.
_GROUND_GMRES_INNER_RTOL = 0.1 * _GROUND_GMRES_RTOL


@dataclass(slots=True)
class PanelResult:
    """Aerodynamic result of the 3D source-doublet panel solver.

    Attributes
    ----------
    CL : float
        Lift coefficient in wind axes [-].
    CD_pressure : float
        Near-field pressure drag coefficient in wind axes [-].
    CDi_trefftz : float
        Far-field Trefftz plane induced drag coefficient [-].
    CY : float
        Side force coefficient in wind axes [-].
    Cl : float
        Rolling moment coefficient in body axes [-].
    Cm : float
        Pitching moment coefficient in body axes [-].
    Cn : float
        Yawing moment coefficient in body axes [-].
    cp : numpy.ndarray
        Surface pressure coefficients on body panels with shape (Np,) [-].
    mu : numpy.ndarray
        Doublet strengths on body panels with shape (Np,) [m^2/s].
    sigma : numpy.ndarray
        Source strengths on body panels with shape (Np,) [m/s].
    velocity : numpy.ndarray
        Surface velocity vectors with shape (Np, 3) [m/s].
    condition : FlightCondition
        The solved flight condition.
    kutta : str
        Kutta option used for this result ("morino" or "pressure").
    kutta_iters : int
        Number of pressure Kutta Newton steps.
    kutta_residual : float
        Final ``max abs(delta Cp)`` at the trailing-edge pairs [-]: the pressure
        jump with the reconstructed edge velocity for "pressure" on a
        common edge. Separate corners use the panel gradients. For the
        "morino" option it is a diagnostic only: the Morino condition sets
        the doublet jump, not the pressure jump, so this value does not go
        to zero.
    kutta_converged : bool
        For the "pressure" option, True when the pressure residual falls
        below the tolerance. For the "morino" option, True means only that
        the linear solve finished; it does not check the trailing-edge
        pressure jump (read kutta_residual for that).
    kutta_lstsq_steps : int
        Number of pressure Kutta Newton steps that used the least-squares
        solution because the Jacobian was singular. Zero for the Morino
        option.
    trust_note : str
        Pressure closure diagnostics or the reason for a refusal.
    kutta_panel_residual : float or None
        Largest absolute pressure jump [-] from the ordinary panel
        gradients of the corrected doublets. None without a pressure solve
        on a lifting mesh.
    reverse_flow_strips : tuple of int
        Zero-based full-wake strips without outflow on both sides.
    kutta_error : str or None
        Reason for a refused pressure condition in a batch. Its loads
        and distributions are NaN. None for a successful solve.
    mu_w : numpy.ndarray or None
        Wake strip strengths on the solved mesh with shape (Ns,) in m^2/s.
    Cn_trefftz : float or None
        Yawing-moment coefficient of the Trefftz-plane induced drag in
        stability axes [-] (``Cn > 0`` nose right), see
        :func:`ventorum.panel3d.post.compute_trefftz_yawing_moment`. None
        when a path does not compute it.
    CY_farfield : float or None
        Side-force coefficient of the trailing vortex sheet in the Trefftz
        plane, in wind axes [-] (positive to the right), see
        :func:`ventorum.panel3d.post.compute_trefftz_side_force`. None
        when a path does not compute it.
    """

    CL: float
    CD_pressure: float
    CDi_trefftz: float
    CY: float
    Cl: float
    Cm: float
    Cn: float
    cp: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    velocity: np.ndarray
    condition: FlightCondition
    kutta: str = "morino"
    kutta_iters: int = 0
    kutta_residual: float = 0.0
    kutta_converged: bool = True
    trust_note: str = ""
    mu_w: np.ndarray | None = None
    kutta_lstsq_steps: int = 0
    Cn_trefftz: float | None = None
    CY_farfield: float | None = None
    kutta_panel_residual: float | None = None
    reverse_flow_strips: tuple[int, ...] = ()
    kutta_error: str | None = None


def _pressure_diagnostics(edge, panel_cp, velocity):
    """Return the ordinary pressure jump [-] and check edge outflow [m/s]."""
    residual = edge.panel_residual(panel_cp)
    reverse = edge.reverse_strips(velocity)
    method = (
        "an auxiliary edge potential" if isinstance(edge, _EdgeGradient)
        else "ordinary panel gradients because the mesh has separate trailing-edge corners"
    )
    note = (
        f"Pressure Kutta uses {method}. "
        f"The ordinary panel gradient gives max|delta Cp|={residual:.6g}. "
        "Check the trailing-edge pressures and wake strengths with mesh refinement."
    )
    if reverse:
        indices = ", ".join(map(str, reverse))
        note = (
            f"Pressure Kutta found reverse flow or stagnation on full-wake strips {indices} "
            f"(zero-based). Attached flow is uncertain there. {note}"
        )
    return dict(kutta_panel_residual=residual, reverse_flow_strips=reverse, trust_note=note)


@dataclass
class _AttitudeWake:
    """Wake geometry in m and host float64 strips [-] shared between heights."""

    wake: PanelWake
    full_wake: PanelWake
    wake_panels_m: np.ndarray | None
    strips: dict = field(default_factory=dict)


@dataclass
class _Configuration:
    """Wake, images and solved systems of one set of conditions.

    Iteration counts [-] and relative true residuals [-] use unit-onset
    indices (u, v, w, p, q, r). Direct solves have zero iterations.
    Residuals are checked for eligible automatic or explicit Krylov ground solves. Fallbacks
    keep the failed iterative attempt before the direct solve replaces it.
    Matrix passes [-] count lockstep products across all parity systems,
    including residual checks and failed attempts. Direct anchors use none.
    Wake sharing records a geometry hit in the ground attitude cache.
    A system value of None marks solved units whose matrix was dropped.
    Float64 residuals [-] (float32 GPU solves only, unit-onset indices)
    are ``||b - A64 x|| / ||b||`` of the float32 unit solutions against
    the float64 system matrix; see ``PanelSolver._float64_unit_residuals``.
    """

    key: tuple
    wake_dir: np.ndarray | None
    ground: tuple[np.ndarray, float] | None
    wake: PanelWake
    full_wake: PanelWake
    wake_panels_m: np.ndarray | None
    systems: dict = field(default_factory=dict)
    unit_mu: np.ndarray | None = None
    unit_grad: np.ndarray | None = None
    unit_mu_t: object = None
    unit_grad_t: object = None
    strips: dict = field(default_factory=dict)
    trefftz_factors: object = None
    trefftz_arms: object = None
    trefftz_ref: object = None
    trefftz_segments: object = None
    gpu_post: object = None
    # Reference point [m] that the arms of gpu_post belong to.
    gpu_post_ref: object = None
    ground_solver: str = "direct"
    ground_solver_reason: str = ""
    iterations: dict = field(default_factory=dict)
    relative_residuals: dict = field(default_factory=dict)
    float64_residuals: dict = field(default_factory=dict)
    fallbacks: list = field(default_factory=list)
    matrix_passes: int = 0
    wake_shared: bool = False
    ground_anchor: bool = False
    factor_use: int = 0
    viscous_units: np.ndarray | None = None
    viscous_wake: tuple | None = None
    # Pressure Kutta wake response per symmetry case ("sym" or "asym").
    # Its bytes count in the factor pool; it is dropped with the factors.
    pressure_wake: dict = field(default_factory=dict)
    # Surface gradients [1/m] of the full-mesh wake response per symmetry
    # case, with the response that they belong to. The solve keeps them for
    # the conditions of one group only, as the strips.
    pressure_grad: dict = field(default_factory=dict)


def _standardize_panels(panels: np.ndarray, nodes: np.ndarray | None = None) -> np.ndarray:
    """Standardize triangle panels to repeat the third vertex in the fourth position.

    Parameters
    ----------
    panels : numpy.ndarray
        Panel corner node indices with shape (Np, 4).
    nodes : numpy.ndarray or None, optional
        Mesh node coordinates with shape (Nn, 3) in m.

    Returns
    -------
    numpy.ndarray
        Standardized panel corner node indices with shape (Np, 4).
    """
    pans = np.asarray(panels, dtype=int).copy()
    shifts = np.zeros(len(pans), dtype=int)
    found = np.zeros(len(pans), dtype=bool)
    limit = None
    # Search shifts in order. Do not read coordinates after an index match
    # or after an earlier shift matched, as in the loop reference.
    for shift in range(4):
        a, b = (2 + shift) % 4, (3 + shift) % 4
        match = pans[:, a] == pans[:, b]
        if nodes is not None:
            active = ~found & ~match
            coords = np.asarray(nodes)
            if limit is None:
                # The rows of the first coordinate test hold the rows of
                # all later tests. Read only their corners.
                limit = np.zeros(len(pans), dtype=float)
                limit[active] = _corner_limit(coords[pans[active]])
            match[active] = _repeated_corner(
                coords[pans[active, a]], coords[pans[active, b]], limit[active],
            )
        choose = ~found & match
        shifts[choose] = shift
        found |= match
    order = (np.arange(4)[None, :] + shifts[:, None]) % 4
    return pans[np.arange(len(pans))[:, None], order]


def _standardize_panels_reference(panels: np.ndarray, nodes: np.ndarray | None = None) -> np.ndarray:
    """Provide the loop reference of the panel index parity tests.

    Parameters
    ----------
    panels : numpy.ndarray
        Panel corner node indices with shape (Np, 4).
    nodes : numpy.ndarray or None, optional
        Mesh node coordinates with shape (Nn, 3) in m.

    Returns
    -------
    numpy.ndarray
        Standardized panel corner node indices with shape (Np, 4).
    """
    pans = np.asarray(panels, dtype=int).copy()
    for i in range(len(pans)):
        row = pans[i]
        for shift in range(4):
            shifted = np.roll(row, -shift)
            if shifted[2] == shifted[3]:
                pans[i] = shifted
                break
            if nodes is not None and _repeated_corner(
                nodes[shifted[2]], nodes[shifted[3]], _corner_limit(nodes[row])
            ):
                pans[i] = shifted
                break
    return pans


def _gradient_superposition(coeffs: np.ndarray, unit_grad: np.ndarray) -> np.ndarray:
    """Return the surface gradients of a set of conditions from the unit gradients.

    Each condition uses its own ``einsum`` call with one row of weights.
    The call of all rows together gives the same bits, but its iteration
    order made it about ten times slower per condition (0.165 s against
    0.016 s for 33 conditions on 12880 panels).

    Parameters
    ----------
    coeffs : numpy.ndarray
        Unit onset weights with shape (C, 6) in m/s and rad/s.
    unit_grad : numpy.ndarray
        Surface gradients of the six unit solutions with shape (Nf, 6, 3),
        in m/s per m/s of a velocity onset and in m/s per rad/s of a rate
        onset.

    Returns
    -------
    numpy.ndarray
        Gradients with shape (C, Nf, 3) in m/s.
    """
    coeffs = np.ascontiguousarray(coeffs)
    out = np.empty((len(coeffs), unit_grad.shape[0], unit_grad.shape[2]))
    for i in range(len(coeffs)):
        np.einsum("ck,nkd->cnd", coeffs[i:i + 1], unit_grad, out=out[i:i + 1], order="C")
    return out


def _fold_wake(mat_a, d_strip, wake: PanelWake):
    """Add the wake strip influences to the trailing-edge columns of A.

    Each wake strip carries mu_upper - mu_lower (Morino), so its summed
    potential column adds to the upper panel column and subtracts from the
    lower panel column. Works on numpy arrays and torch tensors.
    """
    if isinstance(mat_a, np.ndarray):
        np.add.at(mat_a.T, wake.wake_up, d_strip.T)
        np.subtract.at(mat_a.T, wake.wake_lo, d_strip.T)
    else:
        import torch

        up_idx = torch.as_tensor(wake.wake_up, dtype=torch.int64, device=mat_a.device)
        lo_idx = torch.as_tensor(wake.wake_lo, dtype=torch.int64, device=mat_a.device)
        mat_a.index_add_(1, up_idx, d_strip)
        mat_a.index_add_(1, lo_idx, -d_strip)
    return mat_a


def _as_ground(ground) -> tuple[np.ndarray, float] | None:
    """Return (unit normal, offset [m]) of a ground plane object or tuple, or None."""
    if ground is None:
        return None
    if hasattr(ground, "normal") and hasattr(ground, "offset"):
        normal, offset = ground.normal, ground.offset
    else:
        normal, offset = ground
    k = np.asarray(normal, dtype=float).reshape(3)
    k_norm = float(np.linalg.norm(k))
    if not np.isfinite(k_norm) or k_norm <= 0.0:
        raise ValueError(f"The ground normal must be a non-zero vector, got {normal}.")
    # The offset [m] scales with the normal, so that the plane stays the same
    # plane; a unit normal (to round-off) keeps its offset bit for bit.
    off = float(offset) if abs(k_norm - 1.0) <= 1e-12 else float(offset) / k_norm
    return k / k_norm, off


def _check_junction_condition(condition: FlightCondition, ground=None) -> None:
    """Refuse a flight condition for which the loads of a wing-body mesh are not checked.

    The checks of the junction are for symmetric flow, in free air or above a
    level ground plane. A level plane is not banked and lies below the
    aircraft. The height of the condition gives a plane that is parallel to
    the free stream.

    Parameters
    ----------
    condition : FlightCondition
        Flight condition. Its height sets the ground when *ground* is None.
    ground : GroundPlane or tuple or None, optional
        Explicit ground plane (normal [-] and offset [m]).

    Raises
    ------
    ValidityError
        With sideslip, with a body rate, above a banked ground, or for a
        plane that is not below the aircraft.
    """
    if float(condition.beta) != 0.0:
        raise _junction_refusal("Sideslip")
    if has_rates(condition):
        raise _junction_refusal("A body rate")
    if ground is not None:
        normal = _as_ground(ground)[0]
    elif condition.h is not None:
        normal = ground_normal(float(condition.alpha), 0.0, float(getattr(condition, "phi", 0.0)))
    else:
        return
    if abs(float(normal[1])) > _SYMMETRY_TOL:
        raise _junction_refusal("Bank in ground effect")
    if not float(normal[2]) > 0.0:
        raise _junction_refusal("A ground plane that is not below the aircraft")


def transposed_lu_solve(lu_info, rhs):
    """Solve ``A^T x = rhs`` with stored LU factors of ``A`` (no new factorization).

    Use the factors of :meth:`PanelSolver._factorize`: the SciPy factors of
    the CPU path (``lu_solve`` with ``trans=1``) or the torch factors of the
    torch LU path (CPU or device). For torch, the LU data gives ``A = P L U``;
    two triangular solves and the inverse row permutation give
    ``x = P U^{-T} L^{-T} rhs``. The result is float64 on the host.

    Parameters
    ----------
    lu_info : tuple
        The tuple returned by :meth:`PanelSolver._factorize`: SciPy
        ``(lu, piv)`` arrays, or torch ``(lu, piv)`` tensors.
    rhs : numpy.ndarray or torch.Tensor
        Right-hand sides with shape (N,) or (N, K), in the dtype of the
        factors (a numpy input is converted).

    Returns
    -------
    numpy.ndarray
        Solution with the shape of *rhs*, as float64 on the host.
    """
    if getattr(lu_info, "is_tenuon_factor", False):
        raise RuntimeError(
            "The Tenuon DenseLU factorization has no transposed solve; the panel adjoint needs the torch factors."
        )
    if isinstance(lu_info[0], np.ndarray):
        return scipy.linalg.lu_solve(lu_info, rhs, trans=1)
    import torch

    from ventorum.gpu import linalg

    lu, piv = lu_info
    is_numpy = isinstance(rhs, np.ndarray)
    if is_numpy:
        is_1d = rhs.ndim == 1
        b = torch.as_tensor(np.ascontiguousarray(rhs), dtype=lu.dtype, device=lu.device)
    else:
        is_1d = rhs.ndim == 1
        b = rhs.to(device=lu.device, dtype=lu.dtype)
    if is_1d:
        b = b.unsqueeze(-1)
    # A = P L U, so A^T = U^T L^T P^T: solve U^T y = b, L^T z = y, x = P z.
    y = linalg.solve_triangular(lu.mT, b, upper=False)
    z = linalg.solve_triangular(lu.mT, y, upper=True, unitriangular=True)
    # P applies the row swaps of the pivots in order. Track the swaps on the
    # identity indices on the host, then gather once on the device (the
    # gather of the row permutation P is the inverse of that index list).
    swaps = piv.detach().cpu().numpy().astype(np.int64) - 1
    perm = np.arange(lu.shape[0], dtype=np.int64)
    for i, j in enumerate(swaps):
        if i != j:
            perm[i], perm[j] = perm[j], perm[i]
    index = torch.as_tensor(np.argsort(perm), dtype=torch.int64, device=lu.device)
    x = z.index_select(0, index)
    x = x.to(torch.float64).cpu().numpy()
    return x.reshape(-1) if is_1d else x


class PanelSolver:
    """Three-dimensional source-doublet potential flow panel solver.

    This solver uses constant-strength planar source and doublet panels with an
    internal Dirichlet boundary condition. It supports symmetry folding on half
    meshes (PanelMesh.half=True) and ground effect using the method of images.
    The construction builds the geometry only; each system is assembled
    and factorized when a condition first needs it (see the module notes).

    Parameters
    ----------
    mesh : PanelMesh
        Surface mesh containing nodes, panels, and wake shedding edges.
        A lifting surface needs at least two panels along the chord on each side.
    wake_length : float or None, optional
        Length of the wake in m. If None, defaults to 50 times the largest
        streamwise chord of the mesh (see
        :func:`ventorum.panel3d.wake.largest_streamwise_chord`).
    n_wake : int, default=1
        Number of panels along each wake strip.
    far_ratio : float, default=6.0
        Distance-to-diameter ratio for point-singularity far-field transitions.
        The accuracy rule (CL, Cm and CDi within 0.2 % of exact integration on
        the spanwise refinement test set) is met at 6: the largest differences
        on that set are 0.029 % in CL, 0.092 % in Cm and 0.031 % in CDi. In
        ground effect they are 0.029 %, 0.022 % and 0.031 % at h/c 0.1 and
        0.0044 %, 0.035 % and 0.0073 % at h/c 0.2; in free air 0.0017 %, 0.092 %
        and 0.0033 %. At 5 the free-air Cm of an AR 8 wing at 160 spanwise
        panels is 0.27 % off. The assembly at 6 costs 1.04 to 1.14 times the
        assembly at 5 (1.14 to 1.27 at 8). ``np.inf`` uses exact integrals.
    S_ref : float or None, optional
        Reference area in m^2. If None, estimated from the mesh planform.
    b_ref : float or None, optional
        Reference span in m. If None, estimated from the mesh span.
    c_ref : float or None, optional
        Reference chord in m. If None, estimated as S_ref / b_ref.
    ref_point : numpy.ndarray or None, optional
        Moment reference center with shape (3,) in m. Default is the origin.
    kutta : str, default="morino"
        Kutta condition option: "morino" (linear, default) or "pressure"
        (iterative, reconstructs the velocity if the edge is common).
    backend : str, default="numpy"
        Kernel backend: "numpy" (reference), "numba" (compiled CPU),
        "tenuon" (the optional Tenuon CPU library) or "gpu" (Warp assembly
        and torch solve on the CUDA device).
    device : optional
        CUDA device of the "gpu" backend (for example ``"cuda:0"``).
        None selects the current CUDA device. Other backends ignore it.
    dtype : optional
        Arithmetic of the "gpu" backend. None follows the Ventorum
        precision selection. Other backends ignore it.
    ground_solver : str, default="auto"
        Ground solve: "auto", "direct" or "krylov". Auto uses Krylov
        for CPU ground configurations with Morino Kutta and direct LU
        elsewhere. Krylov reuses an anchor LU per ground height [m].
        Direct unit onsets, including anchors, record zero iterations and
        a relative residual of None: direct LU, residual not computed.

    Attributes
    ----------
    wake_length : float
        Wake length in m.
    gradient_stencil_stats : dict
        Counts of the surface gradient stencil fallbacks of the full mesh
        (keys "fold_rule", "n_fold_edges", "n_ls_reduced",
        "n_node_fallback"; see
        :func:`ventorum.panel3d.post.build_surface_gradient_operator`).
    """

    def __init__(
        self,
        mesh: PanelMesh,
        *,
        wake_length: float | None = None,
        n_wake: int = 1,
        far_ratio: float = 6.0,
        S_ref: float | None = None,
        b_ref: float | None = None,
        c_ref: float | None = None,
        ref_point: np.ndarray | None = None,
        kutta: str = "morino",
        backend: str = "numpy",
        device=None,
        dtype=None,
        ground_solver: str = "auto",
        cpu_lu: str | None = None,
        _reuse_full_from: PanelSolver | None = None,
    ) -> None:
        # The trailing-edge index is n_chord - 1. With one panel on
        # each side, the two sides of a closed section coincide.
        if mesh.chord_index is not None and len(mesh.wake_edges):
            upper = np.asarray(mesh.wake_edges)[:, 0]
            if np.any(np.asarray(mesh.chord_index)[upper] == 0):
                raise InputError("n_chord must be at least 2 for the 3D panel method.")
        if kutta not in ("morino", "pressure"):
            raise ValueError(f"Unknown kutta option {kutta!r}; use 'morino' or 'pressure'.")
        key = str(backend).strip().lower()
        if key not in ("numpy", "numba", "tenuon", "gpu"):
            raise ValueError(
                f"Unknown panel backend {backend!r}; use 'numpy', 'numba', 'tenuon' or 'gpu'."
            )
        if key == "tenuon":
            from ventorum.utils import tenuon as _tp

            if not _tp.available():
                raise RuntimeError("The tenuon panel backend needs the tenuon package.")
            from ventorum.utils import tenuon_parity as _tup

            _tup.ensure_parity()
        if int(n_wake) < 1:
            raise ValueError(f"n_wake must be at least 1, got {n_wake}.")
        if ground_solver not in ("auto", "direct", "krylov"):
            raise ValueError(f"Unknown ground_solver {ground_solver!r}; use 'auto', 'direct' or 'krylov'.")
        self.ground_solver = ground_solver
        self.backend = key
        self.kutta = str(kutta)
        if cpu_lu is None:
            from ventorum import gpu

            cpu_lu = gpu.cpu_lu()
        cpu_lu_key = str(cpu_lu).strip().lower()
        if cpu_lu_key not in ("scipy", "torch"):
            raise ValueError(f"Unknown cpu_lu option {cpu_lu!r}; use 'scipy' or 'torch'.")
        self.cpu_lu = cpu_lu_key
        self._cpu_lu = cpu_lu_key
        self.mesh = mesh
        self.far_ratio = float(far_ratio)
        self.n_wake = int(n_wake)
        self._device_arg = device
        self._dtype_arg = dtype
        self._own_factorizations = 0
        self._full_solver: PanelSolver | None = None
        # Adjoint gradient calls keep the LU factors and use the direct
        # ground solve (see ventorum.sensitivity.panel3d_adjoint).
        self._keep_factors_adjoint = False

        # Standardize triangular panels on given mesh
        if _reuse_full_from is None:
            self.standardized_panels = _standardize_panels(mesh.panels, mesh.nodes)
        else:
            self.standardized_panels = _reuse_full_from._standardized_full_panels
        self.body_verts = mesh.nodes[self.standardized_panels]

        # Precompute body geometry on given mesh
        geom = (
            _precompute_geometry(self.body_verts)
            if _reuse_full_from is None else _reuse_full_from._full_geom
        )
        self.centroids = geom.centroid
        self.normals = geom.normal
        self.areas = geom.area

        # Wake length: one value for the solved mesh, the full mesh and
        # every configuration.
        if wake_length is None:
            chord = largest_streamwise_chord(
                mesh.nodes, self.standardized_panels, mesh.wake_edges, mesh.component
            )
            self.wake_length = DEFAULT_WAKE_CHORDS * max(chord, 1.0e-3)
        else:
            self.wake_length = float(wake_length)
            if not np.isfinite(self.wake_length) or self.wake_length <= 0.0:
                raise ValueError(f"wake_length must be positive and finite, got {wake_length}.")

        # Body-axis wake of free air on the solved mesh
        self.wake: PanelWake = (
            self._build_wake(
                mesh.nodes, self.standardized_panels, mesh.wake_edges, self.normals,
                getattr(mesh, "wake_cp_frac", None), None, mesh.cut_edges,
            )
            if _reuse_full_from is None else _reuse_full_from._full_wake
        )

        # Reconstruct full mesh for post-processing and reference geometry if half mesh
        if mesh.half:
            self._full_mesh = reconstruct_full_mesh(mesh)
        else:
            self._full_mesh = mesh

        # Full mesh geometry and wake for global post-processing
        if _reuse_full_from is None:
            self._standardized_full_panels = _standardize_panels(
                self._full_mesh.panels, self._full_mesh.nodes
            )
            self._full_geom = _precompute_geometry(
                self._full_mesh.nodes[self._standardized_full_panels]
            )
            self._full_wake = self._build_wake(
                self._full_mesh.nodes,
                self._standardized_full_panels,
                self._full_mesh.wake_edges,
                self._full_geom.normal,
                getattr(self._full_mesh, "wake_cp_frac", None),
                None,
                self._full_mesh.cut_edges,
            )
            self.gradient_stencil_stats = {}
            self._grad_op = build_surface_gradient_operator(
                self._full_mesh.nodes,
                self._standardized_full_panels,
                self._full_geom.centroid,
                self._full_geom.normal,
                self._full_geom.area,
                self._full_mesh.wake_edges,
                kinds=self._full_mesh.kind,
                stats=self.gradient_stencil_stats,
                cut_edges=self._full_mesh.cut_edges,
            )
        else:
            # The parent already prepared these full-mesh pieces.
            self._standardized_full_panels = _reuse_full_from._standardized_full_panels
            self._full_geom = _reuse_full_from._full_geom
            self._full_wake = _reuse_full_from._full_wake
            self._grad_op = _reuse_full_from._grad_op
            self.gradient_stencil_stats = dict(_reuse_full_from.gradient_stencil_stats)

        # Reference center
        if ref_point is None:
            self.ref_point = np.zeros(3, dtype=np.float64)
        else:
            self.ref_point = np.asarray(ref_point, dtype=np.float64).reshape(3)

        # Reference geometry: estimated from full aircraft configuration
        if S_ref is not None:
            self.S_ref = float(S_ref)
        else:
            s_proj = float(
                np.sum(np.maximum(0.0, self._full_geom.normal[:, 2]) * self._full_geom.area)
            )
            if s_proj > 1e-6:
                self.S_ref = s_proj
            else:
                y_span = float(
                    np.max(self._full_mesh.nodes[:, 1]) - np.min(self._full_mesh.nodes[:, 1])
                )
                x_chord = float(
                    np.max(self._full_mesh.nodes[:, 0]) - np.min(self._full_mesh.nodes[:, 0])
                )
                self.S_ref = max(np.pi * 0.25 * y_span * x_chord, 1e-6)

        if b_ref is not None:
            self.b_ref = float(b_ref)
        else:
            y_span = float(
                np.max(self._full_mesh.nodes[:, 1]) - np.min(self._full_mesh.nodes[:, 1])
            )
            self.b_ref = max(y_span, 1e-3)

        if c_ref is not None:
            self.c_ref = float(c_ref)
        else:
            self.c_ref = self.S_ref / self.b_ref

        # Unit onset flow definitions: 6 onsets (u, v, w, p, q, r)
        self._v_unit, self._unit_sigma = self._unit_onsets(self.ref_point)
        # The reference point that the unit onsets belong to [m]. An edit of
        # the point of the solver rebuilds them (see _sync_unit_onsets).
        self._unit_ref = np.array(self.ref_point, copy=True)

        # Mirrored body geometry for the half mesh (backend independent)
        if self.mesh.half:
            self._body_verts_m = mirror_panels_y(self.body_verts)

        # Device and precision of the gpu backend (no assembly here)
        self._body_parts: dict | None = None
        self._configs: OrderedDict[tuple, _Configuration] = OrderedDict()
        self._attitude_cache: OrderedDict[tuple, _AttitudeWake] = OrderedDict()
        self._factor_budget_host = float("inf")
        self._factor_budget_device = float("inf")
        self._factor_clock = 0
        self._protected_factors: set[tuple] = set()
        self._factors_dropped = 0
        self._configurations_evicted = 0
        self._viscous_strips = None
        self._viscous_components = (0, 2)
        self._viscous_evaluator = None
        self._viscous_solve_count = 0
        self._viscous_rhs_count = 0
        self._pressure_solve_count = 0
        # Summary of the Tenuon dense solves of the current call, and the last one that served a solve.
        self._tenuon_solves: dict[str, object] | None = None
        self._tenuon_solve_last: dict[str, object] | None = None
        if self.backend == "gpu":
            import torch

            from ventorum.panel3d import gpu as gpu_mod

            self._gpu_device = gpu_mod.resolve_device(device)
            self._gpu_dtype = gpu_mod.resolve_dtype(dtype)
            self._gpu_unit_sigma = torch.as_tensor(
                np.asarray(self._unit_sigma, dtype=np.float64),
                dtype=self._gpu_dtype,
                device=self._gpu_device,
            )
        # Float64 device copies of the read-only host strip matrices of the
        # configuration in work, by strip name: (host array, device tensor).
        # Wake index tensors of that configuration: (wake_up, up, wake_lo, lo).
        self._gpu_strips: dict = {}
        self._gpu_wake_index: tuple | None = None
        # Kept float64 matrices of the gpu solve call in work (see _device_scope).
        self._float64_store = None

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    @property
    def factorization_count(self) -> int:
        """Number of dense LU factorizations done so far (CPU or device) [-].

        Include the factorizations of the full-mesh solve that a half mesh
        uses for asymmetric configurations in ground effect.
        """
        sub = self._full_solver.factorization_count if self._full_solver is not None else 0
        return int(self._own_factorizations + sub)

    def reset_dense_solve_record(self) -> None:
        """Forget the Tenuon dense solves of the current solve call.

        The last Tenuon dense solve that served the solver is kept for a call
        that uses cached unit solutions without a new dense solve.
        """
        self._tenuon_solves = None
        if self._full_solver is not None:
            self._full_solver.reset_dense_solve_record()

    def _record_tenuon_solve(self, factor) -> None:
        """Add one Tenuon dense solve to the summary of the current call."""
        info = {
            "mixed": bool(getattr(factor, "mixed", False)),
            "refinement_steps": int(getattr(factor, "last_refinement_iterations", 0)),
            "refinement_fallback": bool(getattr(factor, "refinement_fallback", False)),
        }
        self._tenuon_solves = self._join_solves([self._tenuon_solves, info])
        self._tenuon_solve_last = info

    @staticmethod
    def _join_solves(solves) -> dict[str, object] | None:
        """Return one summary of Tenuon dense-solve summaries (None entries do not count), or None."""
        solves = [solve for solve in solves if solve is not None]
        if not solves:
            return None
        return {
            "mixed": any(bool(solve["mixed"]) for solve in solves),
            "refinement_steps": max(int(solve["refinement_steps"]) for solve in solves),
            "refinement_fallback": any(bool(solve["refinement_fallback"]) for solve in solves),
        }

    def dense_solve_record(self) -> dict[str, object] | None:
        """Return the Tenuon dense solve that ran, or None when no Tenuon dense solve served the solver.

        Returns
        -------
        dict or None
            ``solve`` is ``"tenuon_mixed"`` when a mixed-precision factorization
            (float64, 256 rows or more) ran, else ``"tenuon"``. ``refinement_steps``
            is the largest refinement iteration count [-] of the mixed solves
            of the call and ``refinement_fallback`` is True when the float64
            LU fallback ran. Includes the full-mesh solver of a half mesh.
        """
        solvers = [self] if self._full_solver is None else [self, self._full_solver]
        ran = (self._join_solves([solver._tenuon_solves for solver in solvers])
               or self._join_solves([solver._tenuon_solve_last for solver in solvers]))
        if ran is None:
            return None
        return {
            "solve": "tenuon_mixed" if ran["mixed"] else "tenuon",
            "refinement_steps": ran["refinement_steps"],
            "refinement_fallback": ran["refinement_fallback"],
        }

    @property
    def _moment_points(self) -> np.ndarray:
        """Points of action of the full-mesh panel forces with shape (Np, 3) in m.

        The force of a constant Cp on a flat panel acts at the area centroid
        of the panel. On a skewed or tapered panel this point differs from
        the corner average (the collocation point). All the moment
        integrations (CPU, GPU and the viscous coupling) use these points.
        """
        return self._full_geom.far_centre

    @staticmethod
    def _factor_bytes(cfg: _Configuration) -> tuple[int, int]:
        """Return bytes held by factors, viscous and pressure Kutta responses [bytes]."""
        host = device = 0
        for factors in cfg.systems.values():
            if getattr(factors, "is_tenuon_factor", False):
                device += int(factors.nbytes)
                continue
            for array in factors or ():
                if isinstance(array, np.ndarray):
                    host += int(array.nbytes)
                elif array.device.type == "cpu":
                    host += array.numel() * array.element_size()
                else:
                    device += array.numel() * array.element_size()
        arrays = [cfg.viscous_units, *(cfg.viscous_wake or ())]
        # The cached pressure Kutta wake responses (solved and full mesh,
        # wake rows) are host arrays that are dropped with the factors.
        for cached in cfg.pressure_wake.values():
            arrays.extend(cached[:4])
        seen = set()
        for array in arrays:
            if isinstance(array, np.ndarray) and id(array) not in seen:
                host += int(array.nbytes)
                seen.add(id(array))
        return host, device

    def _unit_onsets(self, ref_point) -> tuple[np.ndarray, np.ndarray]:
        """Return the six unit onset velocities [m/s] and their source strengths [-].

        Onsets are (u, v, w, p, q, r) in body axes: unit translations in m/s
        and unit angular velocities in rad/s about the reference point in m.
        The source strengths on the body panels are ``sigma_j = -n_j . V_onset``.

        Parameters
        ----------
        ref_point : array-like
            Moment reference center with shape (3,) in m.

        Returns
        -------
        tuple of numpy.ndarray
            Velocities with shape (6, N, 3) in (m/s or 1/s) and source
            strengths with shape (N, 6) in (1 or m).
        """
        n_panels = len(self.centroids)
        r_rel = self.centroids - np.asarray(ref_point, dtype=np.float64).reshape(3)[None, :]
        rx = r_rel[:, 0]
        ry = r_rel[:, 1]
        rz = r_rel[:, 2]
        v_unit = np.zeros((6, n_panels, 3), dtype=np.float64)
        v_unit[0, :, 0] = 1.0
        v_unit[1, :, 1] = 1.0
        v_unit[2, :, 2] = 1.0
        v_unit[3, :, 1] = -rz
        v_unit[3, :, 2] = ry
        v_unit[4, :, 0] = -rz
        v_unit[4, :, 2] = rx
        v_unit[5, :, 0] = -ry
        v_unit[5, :, 1] = rx
        unit_sigma = -np.sum(self.normals[None, :, :] * v_unit, axis=-1).T
        return v_unit, unit_sigma

    def _sync_unit_onsets(self) -> None:
        """Rebuild the unit onsets when the reference point of the solver changed [m].

        The rate onsets (p, q, r) and the source strengths of the unit onsets
        turn about the reference point. The solver keeps a copy of the point
        that they belong to and rebuilds them when the point of the solver is
        not equal to that copy (an edit in place or a new array). The solved
        unit systems and the caches of the configurations hold the old
        onsets, so they are reset too (see :meth:`_reset_unit_state`).
        """
        ref_point = np.asarray(self.ref_point, dtype=np.float64).reshape(3)
        if np.array_equal(self._unit_ref, ref_point):
            return
        self._v_unit, self._unit_sigma = self._unit_onsets(ref_point)
        if self.backend == "gpu":
            import torch

            self._gpu_unit_sigma = torch.as_tensor(
                np.asarray(self._unit_sigma, dtype=np.float64),
                dtype=self._gpu_dtype,
                device=self._gpu_device,
            )
        self._reset_unit_state()
        # Keep the new point only when the rebuild is complete. If a step above
        # fails, the old point stays, and the next call rebuilds again.
        self._unit_ref = np.array(ref_point, copy=True)

    def _reset_unit_state(self) -> None:
        """Drop the solved unit systems and the caches that hold the unit onsets.

        The configurations keep their geometry, wake and strips, but a later
        call solves their unit systems again with the current onsets.
        """
        for cfg in self._configs.values():
            cfg.systems.clear()
            cfg.unit_mu = None
            cfg.unit_mu_t = None
            cfg.unit_grad = None
            cfg.unit_grad_t = None
            cfg.gpu_post = None
            cfg.gpu_post_ref = None
            cfg.pressure_wake.clear()
            cfg.pressure_grad.clear()
            cfg.viscous_units = None
            cfg.viscous_wake = None
            cfg.ground_anchor = False
            cfg.iterations.clear()
            cfg.relative_residuals.clear()
            cfg.float64_residuals.clear()
            cfg.fallbacks.clear()
            cfg.matrix_passes = 0
        self._body_parts = None

    def _read_factor_budgets(self) -> None:
        """Read the factor pool limits [bytes] at the start of a solve call."""
        from ventorum.hardware.detector import _get_total_ram_gb

        self._factor_budget_host = int(_FACTOR_BUDGET_HOST_FRACTION * _get_total_ram_gb() * 2**30)
        if self.backend == "gpu":
            import torch

            free, _ = torch.cuda.mem_get_info(self._gpu_device)
            held = sum(self._factor_bytes(c)[1] for c in self._configs.values())
            self._factor_budget_device = int(_FACTOR_BUDGET_DEVICE_FRACTION * free) + held

    def _touch_factors(self, cfg: _Configuration) -> None:
        """Record the most recent group or preconditioner use of factors."""
        self._factor_clock += 1
        cfg.factor_use = self._factor_clock

    def _drop_factors(self, cfg: _Configuration) -> None:
        """Drop each retained parity factor and release the anchor role."""
        for parity, factors in cfg.systems.items():
            if factors is not None:
                cfg.systems[parity] = None
                self._factors_dropped += 1
        cfg.ground_anchor = False
        cfg.pressure_wake.clear()
        cfg.pressure_grad.clear()
        if self._viscous_strips is not None:
            cfg.viscous_units = None
            cfg.viscous_wake = None
            cfg.systems.clear()

    def _trim_factors(self, incoming: tuple[int, int] = (0, 0)) -> None:
        """Make room for incoming host and device factors [bytes], in LRU order.

        The running group and its anchor can exceed a budget. Trim again
        after the group releases them, so a zero budget still permits a solve.
        """
        pool = [(cfg, self._factor_bytes(cfg)) for cfg in self._configs.values()]
        host = incoming[0] + sum(size[0] for _, size in pool)
        if self._viscous_strips is not None:
            # The free-air source sums belong to the shared body geometry.
            columns = len(self._viscous_components) * len(self._viscous_strips)
            host += sum(a[:, -columns:].nbytes
                        for key, a in (self._body_parts or {}).items() if key.startswith("rhs_"))
        device = incoming[1] + sum(size[1] for _, size in pool)
        for cfg, size in sorted(pool, key=lambda item: item[0].factor_use):
            if host <= self._factor_budget_host and device <= self._factor_budget_device:
                break
            if cfg.key in self._protected_factors or size == (0, 0):
                continue
            self._drop_factors(cfg)
            host -= size[0]
            device -= size[1]

    def _bound_configurations(self) -> None:
        """Evict the least recently used configurations at the start of a call.

        The configurations of the running call stay until the next call:
        the factory reads their dispatch records after the call.
        """
        while len(self._configs) > _MAX_CONFIGURATIONS:
            _, cfg = self._configs.popitem(last=False)
            self._drop_factors(cfg)
            self._configurations_evicted += 1

    def _build_wake(self, nodes, panels, wake_edges, normals, cp_frac, wake_dir, cut_edges=None) -> PanelWake:
        """Build one wake with the wake length and panel count of the solver.

        The caller gives ``cp_frac`` (the Trefftz control-point span fraction
        of each wake strip, or None) of the mesh that owns ``wake_edges``.
        The solver does not find it from the identity of the edge array, so a
        copy of the edges keeps its fractions. :func:`build_wake` checks the
        length of ``cp_frac`` against the strip count. ``cut_edges`` (the jump
        lines of a wing-body mesh, or None) sets the path of the root strips.
        """
        return build_wake(
            nodes,
            panels,
            wake_edges,
            normals,
            wake_length=self.wake_length,
            n_wake=self.n_wake,
            wake_dir=wake_dir,
            cp_frac=cp_frac,
            cut_edges=cut_edges,
        )

    def _factorize(self, mat_a):
        """Factorize one dense system (the only place of a factorization).

        The solver passes its own work copy of the system, so the CPU
        factorization overwrites it (no second copy of the matrix).
        """
        self._own_factorizations += 1
        if self.backend == "gpu":
            from ventorum.panel3d import gpu as gpu_mod

            if self._keep_factors_adjoint:
                # The transposed solve of the adjoint needs the torch factors.
                from ventorum.gpu import linalg

                return linalg.lu_factor(mat_a)
            return gpu_mod.lu_factor_device(mat_a)
        if self.cpu_lu == "torch":
            import torch

            if isinstance(mat_a, torch.Tensor):
                t = mat_a
            else:
                try:
                    t = torch.from_numpy(mat_a)
                except ValueError:
                    t = torch.as_tensor(mat_a, dtype=torch.float64, device="cpu")
            piv = torch.empty(t.shape[0], dtype=torch.int32, device=t.device)
            torch.linalg.lu_factor(t, out=(t, piv))
            return (t, piv)
        # SciPy warns on a zero pivot and returns unusable factors.
        # Stop before lu_solve, as the torch factorization does.
        factors = scipy.linalg.lu_factor(mat_a, overwrite_a=True)
        if np.any(factors[0].diagonal() == 0.0):
            raise RuntimeError("The panel system is singular. The LU factorization has a zero pivot.")
        return factors

    def _lu_solve(self, lu_info, rhs):
        """Solve with stored LU factors (numpy or torch right-hand sides)."""
        if getattr(lu_info, "is_tenuon_factor", False):
            from ventorum.gpu import linalg_tenuon

            solution = linalg_tenuon.solve_like(lu_info, rhs)
            self._record_tenuon_solve(lu_info)
            return solution
        if isinstance(lu_info[0], np.ndarray):
            # SciPy factors: the CPU path does not need torch.
            return scipy.linalg.lu_solve(lu_info, rhs)
        import torch

        from ventorum.gpu import linalg

        if isinstance(lu_info[0], torch.Tensor):
            lu, piv = lu_info
            if isinstance(rhs, np.ndarray):
                is_1d = rhs.ndim == 1
                rhs_arr = rhs if rhs.flags.c_contiguous else np.ascontiguousarray(rhs)
                rhs_t = torch.from_numpy(rhs_arr)
                if is_1d:
                    rhs_t = rhs_t.unsqueeze(-1)
                if lu.device.type != "cpu" or rhs_t.dtype != lu.dtype:
                    rhs_t = rhs_t.to(device=lu.device, dtype=lu.dtype)
                sol_t = linalg.lu_solve(lu, piv, rhs_t)
                if lu.device.type != "cpu":
                    sol_t = sol_t.to(torch.float64).cpu()
                return sol_t.squeeze(-1).numpy() if is_1d else sol_t.numpy()
            is_1d = rhs.ndim == 1
            rhs_t = rhs.unsqueeze(-1) if is_1d else rhs
            if rhs_t.device != lu.device or rhs_t.dtype != lu.dtype:
                rhs_t = rhs_t.to(device=lu.device, dtype=lu.dtype)
            sol_t = linalg.lu_solve(lu, piv, rhs_t)
            return sol_t.squeeze(-1) if is_1d else sol_t
        return scipy.linalg.lu_solve(lu_info, rhs)

    def _solve_host(self, cfg: _Configuration, parity: str, rhs: np.ndarray) -> np.ndarray:
        """Solve one stored system for host right-hand sides; return float64 numpy.

        The pressure Kutta uses this solve for the strip sensitivities.
        On the float32 GPU path, apply one step of Carson and Higham
        (2018), Algorithm 1.1, as for the unit solutions (see
        :meth:`_unit_solutions`). The residual uses the original float64
        system and the update stays in float64.
        """
        lu_info = cfg.systems[parity]
        if self.backend != "gpu":
            if isinstance(lu_info[0], np.ndarray):
                return scipy.linalg.lu_solve(lu_info, rhs)
            return self._lu_solve(lu_info, rhs)
        import torch

        b64 = torch.as_tensor(
            np.ascontiguousarray(rhs, dtype=np.float64),
            dtype=torch.float64,
            device=self._gpu_device,
        )
        squeeze = b64.ndim == 1
        if squeeze:
            b64 = b64.reshape(-1, 1)
        sol = self._lu_solve(lu_info, b64.to(self._gpu_dtype))
        if self._float32_gpu:
            image, image_m = self._ground_images(cfg)
            # The defect takes the source sums R of b = -R.
            residual = self._unit_defect(cfg, parity, -b64, sol, image, image_m)
            correction = self._lu_solve(lu_info, residual.to(self._gpu_dtype))
            sol = sol.to(torch.float64) + correction.to(torch.float64)
        sol = sol.to(torch.float64).cpu().numpy()
        return sol.reshape(-1) if squeeze else sol

    def _ground_images(self, cfg: _Configuration) -> tuple:
        """Return the ground image panels of the body and of its mirror.

        Returns
        -------
        tuple
            ``(image, image_m)``: panel corners with shape (N, 4, 3) in m,
            or None. Free air gives ``(None, None)``. A full mesh gives
            ``image_m = None``.
        """
        if cfg.ground is None:
            return None, None
        normal, offset = cfg.ground
        image = reflect_panels_plane(self.body_verts, normal, offset)
        image_m = (
            reflect_panels_plane(self._body_verts_m, normal, offset) if self.mesh.half else None
        )
        return image, image_m

    def _matrices(
        self, collocation: np.ndarray, panels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (B, C) with the selected backend (device tensors for gpu)."""
        if self.backend == "gpu":
            import torch

            from ventorum.panel3d import gpu as gpu_mod

            mat_b, mat_c = gpu_mod.influence_matrices_device(
                collocation,
                panels,
                device=self._gpu_device,
                dtype=torch.float64,
                far_ratio=self.far_ratio,
            )
            if self._gpu_dtype != torch.float64:
                mat_b = mat_b.to(self._gpu_dtype)
                mat_c = mat_c.to(self._gpu_dtype)
            return mat_b, mat_c
        if self.backend == "numba":
            from ventorum.panel3d.kernels_numba import influence_matrices_numba

            return influence_matrices_numba(
                np.asarray(collocation),
                np.asarray(panels),
                far_ratio=self.far_ratio,
            )
        if self.backend == "tenuon":
            from ventorum.panel3d.kernels_tenuon import influence_matrices_tenuon

            return influence_matrices_tenuon(
                np.asarray(collocation),
                np.asarray(panels),
                far_ratio=self.far_ratio,
            )
        return influence_matrices(
            collocation, panels, far_ratio=self.far_ratio
        )

    def _pair_system(self, panels_a: np.ndarray, panels_b: np.ndarray | None, sign: float, cols) -> tuple:
        """Return one parity system at the collocation points with the selected backend.

        Returns ``(C_a + sign * C_b, (B_a + sign * B_b) @ sigma_unit[:, cols])``:
        the doublet matrix with shape (N, N) [-] and the source sums with
        shape (N, K) in m^2/s per unit onset. The gpu backend returns
        device tensors: the matrix in the solve dtype and the sums in
        float64.
        """
        sigma = np.ascontiguousarray(self._unit_sigma[:, list(cols)])
        if self._viscous_strips is not None:
            return self._viscous_pair_system(panels_a, panels_b, sign, sigma)
        if self.backend == "gpu":
            from ventorum.panel3d import gpu as gpu_mod

            return gpu_mod.pair_system_device(
                self.centroids,
                panels_a,
                panels_b,
                sign,
                sigma,
                device=self._gpu_device,
                dtype=self._gpu_dtype,
                far_ratio=self.far_ratio,
            )
        if self.backend == "numba":
            from ventorum.panel3d.kernels_numba import pair_system_numba

            return pair_system_numba(
                self.centroids, panels_a, panels_b, sign, sigma, far_ratio=self.far_ratio
            )
        if self.backend == "tenuon":
            from ventorum.panel3d.kernels_tenuon import pair_system_tenuon

            return pair_system_tenuon(
                self.centroids, panels_a, panels_b, sign, sigma, far_ratio=self.far_ratio
            )
        return pair_system(self.centroids, panels_a, panels_b, sign, sigma, far_ratio=self.far_ratio)

    def _set_viscous_strips(self, strips, lateral: bool = False) -> None:
        """Enable strip source sums before assembly (panel indices, no units).

        The strip source sums hold the x and z unit onsets. With *lateral*
        they also hold the y unit onset, for strips whose span axis is not
        the y axis (dihedral, fins): their section angle turns the onset
        about another axis.
        """
        if self.backend == "gpu":
            raise ValueError("Viscous panel coupling requires a CPU backend; GPU is not supported.")
        if self.ground_solver == "krylov":
            raise ValueError("Viscous panel coupling requires one direct LU per configuration.")
        if self._configs or self._body_parts is not None:
            raise ValueError("Set viscous strips before the first panel solve.")
        maps = [np.asarray(ids, dtype=int) for ids in strips]
        if not maps or not np.array_equal(np.sort(np.concatenate(maps)), np.arange(len(self.centroids))):
            raise ValueError("Viscous strips must partition every body panel exactly once.")
        self._viscous_strips = maps
        self._viscous_components = (0, 2, 1) if lateral else (0, 2)

    def _viscous_pair_system(self, panels_a, panels_b, sign, sigma):
        """Accumulate unit and strip source sums from each bounded kernel chunk.

        Each source/doublet pair is evaluated once. The source matrix is
        discarded after its target chunk. The strip column blocks hold the
        x, z and (for lateral strips) y unit source sums (m^2/s per unit
        onset).
        """
        from ventorum.panel3d.kernels import _CHUNK_BUDGET

        n = len(self.centroids)
        ns = len(self._viscous_strips)
        k = sigma.shape[1]
        matrix = np.empty((n, n))
        components = self._viscous_components
        rhs = np.empty((n, k + len(components) * ns))
        size = max(1, _CHUNK_BUDGET // n)
        for start in range(0, n, size):
            stop = min(n, start + size)
            b, c = self._matrices(self.centroids[start:stop], panels_a)
            if panels_b is not None:
                bm, cm = self._matrices(self.centroids[start:stop], panels_b)
                b += sign * bm
                c += sign * cm
                del bm, cm
            matrix[start:stop] = c
            rhs[start:stop, :k] = b @ sigma
            for j, ids in enumerate(self._viscous_strips):
                for block, component in enumerate(components):
                    rhs[start:stop, k + block * ns + j] = b[:, ids] @ self._unit_sigma[ids, component]
        return matrix, rhs

    def _viscous_response(self, cfg, condition, directions=None):
        """Return body doublet sensitivity (m^2/s per rad) to strip corrections.

        A correction of strip k changes the onset of its panels by
        ``-V u_k``. The source change is ``V n dot u_k``. With
        ``U = -A^-1 R`` per unit onset component,
        ``G_k = -V (u_kx U_x + u_ky U_y + u_kz U_z)``. Without *directions*,
        ``u_k = cos(beta) [-sin(alpha), 0, cos(alpha)]`` for every strip, so
        ``G = V cos(beta) (sin(alpha) U_x - cos(alpha) U_z)``. No angle needs
        an LU solve.

        Parameters
        ----------
        cfg : _Configuration
            Configuration with the strip responses ``viscous_units``.
        condition : FlightCondition
            Flight condition (speed V_inf [m/s], alpha and beta [rad]).
        directions : numpy.ndarray or None
            Onset change per unit strip angle ``u_k`` [1/rad], shape
            (n_strips, 3). A y component needs lateral strip responses.

        Returns
        -------
        numpy.ndarray
            Doublet change per unit strip angle [m^2/s per rad], shape
            (n_panels, n_strips).
        """
        ns = len(self._viscous_strips)
        units = cfg.viscous_units
        if directions is None:
            return float(condition.V_inf) * np.cos(condition.beta) * (
                np.sin(condition.alpha) * units[:, :ns]
                - np.cos(condition.alpha) * units[:, ns:2 * ns]
            )
        directions = np.asarray(directions, dtype=float)
        response = units[:, :ns] * directions[:, 0] + units[:, ns:2 * ns] * directions[:, 2]
        if len(self._viscous_components) > 2:
            response = response + units[:, 2 * ns:3 * ns] * directions[:, 1]
        elif np.any(directions[:, 1] != 0.0):
            raise ValueError("Strip corrections with a y onset need lateral strip responses.")
        return -float(condition.V_inf) * response

    def _viscous_pressure_response(self, cfg, coeffs):
        """Cache the wake response once per configuration (m^2/s per m^2/s)."""
        if self._viscous_strips is not None and self.mesh.half and np.any(coeffs[list(_ASYM_COLS)] != 0.0):
            raise ValueError(
                "Viscous panel coupling does not support asymmetric flow on a half mesh; use a full mesh."
            )
        if cfg.viscous_wake is None:
            cfg.viscous_wake = self._pressure_sensitivity(cfg, coeffs)
            self._viscous_solve_count += 1
            self._viscous_rhs_count += cfg.viscous_wake[0].shape[1]
        return cfg.viscous_wake

    def _doublet(self, points: np.ndarray, panels: np.ndarray) -> np.ndarray:
        """Return the doublet potentials with the selected CPU backend."""
        if self.backend == "numba":
            from ventorum.panel3d.kernels_numba import doublet_pair_matrix_numba

            return doublet_pair_matrix_numba(
                np.asarray(points),
                np.asarray(panels),
                None,
                far_ratio=self.far_ratio,
            )
        if self.backend == "tenuon":
            from ventorum.panel3d.kernels_tenuon import doublet_pair_matrix_tenuon

            return doublet_pair_matrix_tenuon(
                np.asarray(points),
                np.asarray(panels),
                None,
                far_ratio=self.far_ratio,
            )
        return doublet_potential(points, panels, far_ratio=self.far_ratio)

    def _strip_matrix(self, wake_panels: np.ndarray, wake: PanelWake) -> tuple:
        """Return the summed wake strip potentials (host float64, backend array)."""
        strips = wake.strip_panel_indices
        n_solve = len(self.centroids)
        if len(strips) == 0:
            host = np.zeros((n_solve, 0), dtype=float)
            if self.backend == "gpu":
                import torch

                return host, torch.zeros((n_solve, 0), dtype=self._gpu_dtype, device=self._gpu_device)
            return host, host
        if self.backend == "gpu":
            import torch

            from ventorum.panel3d import gpu as gpu_mod

            mat_cw = gpu_mod.doublet_potential_device(
                self.centroids,
                wake_panels,
                device=self._gpu_device,
                dtype=torch.float64,
                far_ratio=self.far_ratio,
            )
            d64 = gpu_mod.strip_sum(mat_cw, strips)
            del mat_cw
            host = d64.cpu().numpy()
            return host, d64.to(self._gpu_dtype)
        host = strip_influence_matrix(self._doublet(self.centroids, wake_panels), strips)
        return host, host

    def _copy(self, mat):
        """Return a work copy of a numpy array (Fortran order) or torch tensor.

        The Fortran order lets the CPU factorization overwrite the copy.
        """
        if self.backend == "gpu":
            return mat.clone()
        if self.backend == "numba":
            from ventorum.panel3d.kernels_numba import copy_to_fortran_numba

            return copy_to_fortran_numba(mat)
        if self.backend == "tenuon":
            from ventorum.panel3d.kernels_tenuon import copy_to_fortran_tenuon

            return copy_to_fortran_tenuon(mat)
        return np.array(mat, order="F", copy=True)

    def _add(self, mat_a, mat_b):
        """Return the sum of two matrices as a new work matrix (see :meth:`_copy`)."""
        if self.backend == "gpu":
            return mat_a + mat_b
        if self.backend == "numba":
            from ventorum.panel3d.kernels_numba import add_to_fortran_numba

            return add_to_fortran_numba(mat_a, mat_b)
        if self.backend == "tenuon":
            from ventorum.panel3d.kernels_tenuon import add_to_fortran_tenuon

            return add_to_fortran_tenuon(mat_a, mat_b)
        return np.add(mat_a, mat_b, order="F")

    def _check_gpu_memory(self, half: bool, ground: bool, n_systems: int, body_cached: bool) -> None:
        """Refuse a configuration that does not fit in the device memory.

        In a solve call (see :meth:`solve_conditions`) the float32 assembly
        can keep float64 blocks for the residual products. Their budget is
        the device memory that is free beyond the estimate of this
        configuration, so the estimate and the kept blocks fit together.
        """
        if self.backend != "gpu":
            return
        from ventorum.panel3d import gpu as gpu_mod
        from ventorum.panel3d.kernels_warp import _active_matrix_store

        options = dict(n_systems=n_systems, half=half, ground=ground, body_cached=body_cached, assembly="fused")
        gpu_mod.check_device_memory(len(self.centroids), self._gpu_dtype, self._gpu_device, **options)
        store = _active_matrix_store()
        if store is not None:
            need = gpu_mod.required_bytes(len(self.centroids), self._gpu_dtype, **options)
            store.budget = max(int(gpu_mod.free_device_bytes(self._gpu_device)) - int(need), 0)

    @staticmethod
    def _parity_sign_cols(parity: str) -> tuple[float, tuple[int, ...]]:
        """Return the mirror sign [-] and the unit onset columns of one system."""
        if parity == "full":
            return 1.0, tuple(range(6))
        if parity == "sym":
            return 1.0, _SYM_COLS
        return -1.0, _ASYM_COLS

    def _body_system(self, parity: str) -> tuple:
        """Return the free-air body system of one parity (computed once, then kept).

        Returns ``(A, R)``: ``A = C_self + sign * C_mirror`` without the
        wake (``C_self`` on a full mesh) and ``R = (B_self + sign *
        B_mirror) @ sigma_unit`` for the unit onset columns of the system.
        """
        parts = self._body_parts if self._body_parts is not None else {}
        if f"A_{parity}" not in parts:
            sign, cols = self._parity_sign_cols(parity)
            panels_m = self._body_verts_m if self.mesh.half else None
            mat_a, rhs = self._pair_system(self.body_verts, panels_m, sign, cols)
            parts[f"A_{parity}"] = mat_a
            parts[f"rhs_{parity}"] = rhs
            self._body_parts = parts
        return parts[f"A_{parity}"], parts[f"rhs_{parity}"]

    # ------------------------------------------------------------------
    # Free-air matrices on the host (inspection and tests)
    # ------------------------------------------------------------------

    def _free_matrices_host(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the free-air full-mesh system (A, B) on the host."""
        if self.mesh.half:
            raise AttributeError(
                "A and B are defined for a full mesh; a half mesh has a symmetric "
                "and an antisymmetric system."
            )
        # The solver keeps no source matrix, so the separate kernels give B and C.
        mat_b, mat_a = self._matrices(self.centroids, self.body_verts)
        if len(self.wake.panels) > 0:
            _, d_dev = self._strip_matrix(self.wake.panels, self.wake)
            _fold_wake(mat_a, d_dev, self.wake)
        if self.backend == "gpu":
            import torch

            return (
                mat_a.to(torch.float64).cpu().numpy(),
                mat_b.to(torch.float64).cpu().numpy(),
            )
        return mat_a, mat_b

    @property
    def A(self) -> np.ndarray:
        """Free-air doublet system matrix of a full mesh with shape (N, N) [-]."""
        return self._free_matrices_host()[0]

    @property
    def B(self) -> np.ndarray:
        """Source influence matrix of a full mesh with shape (N, N) in m."""
        return self._free_matrices_host()[1]

    # ------------------------------------------------------------------
    # Configurations
    # ------------------------------------------------------------------

    def _ground_of(self, condition: FlightCondition, ground) -> tuple[np.ndarray, float] | None:
        """Return the ground plane of one condition: explicit plane, else condition.h."""
        if ground is not None:
            return _as_ground(ground)
        gp = ground_plane_parameters(condition, self.ref_point)
        if gp is None:
            return None
        return np.asarray(gp[0], dtype=float), float(gp[1])

    @staticmethod
    def _ground_wake_dir(condition: FlightCondition, normal: np.ndarray) -> np.ndarray:
        """Return the free-stream direction projected on the ground plane.

        The ground of ``condition.h`` is parallel to the free stream, so the
        projection keeps the free-stream direction. An explicit ground plane
        that is not parallel to the free stream gets the wake along the
        projection of the free stream on the ground.
        """
        d = freestream_direction(float(condition.alpha), float(condition.beta))
        dot = float(np.dot(d, normal))
        if abs(dot) <= 1.0e-12:
            return d
        d_t = d - dot * normal
        n_t = float(np.linalg.norm(d_t))
        if n_t <= 1.0e-9:
            raise ValueError("The free stream is normal to the ground plane; no wake direction is defined.")
        return d_t / n_t

    def _config_key(self, condition: FlightCondition, ground) -> tuple:
        """Return the configuration key and its data for one condition."""
        gp = self._ground_of(condition, ground)
        if self.mesh.cut_edges is not None:
            _check_junction_condition(condition, gp)
        if gp is None:
            return ("free",), None, None
        normal, offset = gp
        wake_dir = self._ground_wake_dir(condition, normal)
        key = (
            "ground",
            tuple(np.round(normal, 12).tolist()),
            round(offset, 12),
            tuple(np.round(wake_dir, 12).tolist()),
        )
        return key, wake_dir, (normal, offset)

    def _check_clearance(self, points: np.ndarray, ground: tuple[np.ndarray, float]) -> None:
        """Refuse points [m] that touch or cross the ground plane, with advice for a wing on a body.

        Raises
        ------
        GroundStrikeError
            If a point is not above the plane.
        """
        try:
            check_ground_clearance(points, ground[0], ground[1])
        except GroundStrikeError as exc:
            if self.mesh.cut_edges is None:
                raise
            raise GroundStrikeError(f"{exc} {_JUNCTION_STRIKE_ADVICE}") from None

    def _symmetric_config(self, wake_dir, ground) -> bool:
        """Return True if a configuration is symmetric about y = 0."""
        if wake_dir is not None and abs(float(wake_dir[1])) > _SYMMETRY_TOL:
            return False
        if ground is not None and abs(float(ground[0][1])) > _SYMMETRY_TOL:
            return False
        return True

    def _check_wake_crossing(self, full_wake: PanelWake) -> None:
        """Refuse a wake sheet that touches or crosses another closed surface.

        The rigid flat wake of constant doublet strength makes the
        perturbation potential jump inside a closed surface that it
        crosses, and the internal Dirichlet condition then has no solution
        (see :func:`ventorum.panel3d.wake.check_wake_crossing`). A tandem
        wing at the height of the front wing, 2 m behind it, gave CL of
        about -2.5 at alpha 4 deg instead of about 0.54.

        The root wake of a wing on a body lies against the body side by
        construction. The check uses these strips slightly away from the
        surface (see :func:`ventorum.panel3d.wake._released_wake`), so it
        finds a wake that enters the body, for example of a body that grows
        behind the wing.

        Parameters
        ----------
        full_wake : PanelWake
            Wake of the full mesh of the configuration.

        Raises
        ------
        ValidityError
            If a wake sheet touches or crosses another component.
        """
        cut_edges = self._full_mesh.cut_edges
        crossing = check_wake_crossing(
            self._full_mesh.nodes,
            self._standardized_full_panels,
            self._full_mesh.component,
            full_wake if cut_edges is None else _released_wake(full_wake, cut_edges),
        )
        if not crossing["crossing_pairs"]:
            return
        src, dst, n_edges = crossing["crossing_pairs"][0]
        if cut_edges is not None:
            raise ValidityError(
                f"The wake of the wing enters the body behind the trailing edge ({n_edges} body or wake edges touch "
                "or cross the other surface). The wake is rigid and straight (along the body x axis in free air, along "
                "the ground in ground effect), so the body must not be wider behind the wing than the first wake strip "
                "leaves free. Move the wing aft, or use fewer, wider spanwise panels at the root."
            )
        raise ValidityError(
            f"The wake of 3D panel component {src} touches or passes through component {dst} "
            f"({n_edges} body or wake edges touch or cross the other surface; the "
            "component index is the order of the surfaces in the aircraft). The 3D panel "
            "method sheds a rigid flat wake (along the body x axis in free air, along the free "
            "stream in ground effect). A wake sheet inside a closed surface makes the potential "
            "jump inside that surface, and the loads are then wrong. Move the surface above or "
            "below the wake of the surface in front of it."
        )

    def _new_config(self, key, wake_dir, ground) -> _Configuration:
        """Build the wake geometry of a configuration (no matrices yet)."""
        attitude_key = (key[1], key[3]) if ground is not None else None
        shared = self._attitude_cache.get(attitude_key)
        if shared is not None:
            self._attitude_cache.move_to_end(attitude_key)
            wake, full_wake = shared.wake, shared.full_wake
        elif wake_dir is None:
            wake = self.wake
            full_wake = self._full_wake
        else:
            wake = self._build_wake(
                self.mesh.nodes, self.standardized_panels, self.mesh.wake_edges, self.normals,
                getattr(self.mesh, "wake_cp_frac", None), wake_dir, self.mesh.cut_edges,
            )
            full_wake = self._build_wake(
                self._full_mesh.nodes,
                self._standardized_full_panels,
                self._full_mesh.wake_edges,
                self._full_geom.normal,
                getattr(self._full_mesh, "wake_cp_frac", None),
                wake_dir,
                self._full_mesh.cut_edges,
            )
        if shared is None:
            self._check_wake_crossing(full_wake)
        if ground is not None:
            self._check_clearance(self._full_mesh.nodes, ground)
            if len(full_wake.panels) > 0:
                try:
                    self._check_clearance(full_wake.panels.reshape(-1, 3), ground)
                except GroundStrikeError as exc:
                    raise GroundStrikeError(f"The wake goes below the ground plane: {exc}") from None
        wake_m = shared.wake_panels_m if shared is not None else None
        if self.mesh.half and shared is None:
            wake_m = (
                mirror_panels_y(wake.panels)
                if len(wake.panels) > 0
                else np.empty((0, 4, 3), dtype=float)
            )
        if ground is not None and shared is None:
            # The strip shapes are known before assembly. Do not retain
            # geometry for an entry whose strips cannot fit by themselves.
            strip_bytes = len(self.centroids) * len(wake.wake_up) * 8 * (2 if self.mesh.half else 1)
            if strip_bytes <= _ATTITUDE_CACHE_BYTES:
                self._attitude_cache[attitude_key] = _AttitudeWake(wake, full_wake, wake_m)
        return _Configuration(
            key=key,
            wake_dir=wake_dir,
            ground=ground,
            wake=wake,
            full_wake=full_wake,
            wake_panels_m=wake_m,
            wake_shared=shared is not None,
            ground_solver_reason=(
                "auto: direct on gpu backend" if self.ground_solver == "auto" and self.backend == "gpu"
                else "auto: direct with pressure Kutta" if self.ground_solver == "auto" and self.kutta == "pressure"
                else "auto: direct in free air" if self.ground_solver == "auto" and ground is None
                else "krylov not used: gpu backend" if self.ground_solver == "krylov" and self.backend == "gpu"
                else "krylov not used: pressure Kutta" if self.ground_solver == "krylov" and self.kutta == "pressure"
                else "krylov not used: free air" if self.ground_solver == "krylov" and ground is None
                else ""
            ),
        )

    def _parities_needed(self, coeff_rows: list[np.ndarray]) -> list[str]:
        """Return the systems that a set of conditions needs."""
        if not self.mesh.half:
            return ["full"]
        needed = ["sym"]
        if any(np.any(c[list(_ASYM_COLS)] != 0.0) for c in coeff_rows):
            needed.append("asym")
        return needed

    def _config_strips(self, cfg: _Configuration) -> None:
        """Compute the wake strip matrices of a configuration once (host float64).

        The keys are "self" (the wake), "m" (its mirror on a half mesh),
        "g" (its ground image) and "yg" (the ground image of the mirror).
        The gpu backend computes the missing matrices of the configuration
        with one kernel launch (see :meth:`_strip_matrices`).
        """
        if len(cfg.wake.panels) == 0 or "self" in cfg.strips:
            return
        attitude_key = (cfg.key[1], cfg.key[3]) if cfg.ground is not None else None
        shared = self._attitude_cache.get(attitude_key)
        if shared is not None:
            self._attitude_cache.move_to_end(attitude_key)
        sets = {}
        if shared is not None and shared.strips:
            cfg.strips.update(shared.strips)
        else:
            sets["self"] = cfg.wake.panels
            if self.mesh.half:
                sets["m"] = cfg.wake_panels_m
        if cfg.ground is not None:
            normal, offset = cfg.ground
            sets["g"] = reflect_panels_plane(cfg.wake.panels, normal, offset)
            if self.mesh.half:
                sets["yg"] = reflect_panels_plane(cfg.wake_panels_m, normal, offset)
        computed = self._strip_matrices(sets, cfg.wake)
        own = {name: computed[name] for name in ("self", "m") if name in computed}
        cfg.strips.update(own)
        if own and shared is not None:
            # The attitude entry shares the wake and its mirror, not the images.
            shared.strips.update(own)
            total = sum(a.nbytes for entry in self._attitude_cache.values()
                        for a in entry.strips.values())
            while total > _ATTITUDE_CACHE_BYTES:
                _, oldest = self._attitude_cache.popitem(last=False)
                total -= sum(a.nbytes for a in oldest.strips.values())
        for name in ("g", "yg"):
            if name in computed:
                cfg.strips[name] = computed[name]

    def _strip_matrices(self, sets: dict, wake: PanelWake) -> dict:
        """Return the summed wake strip potentials of panel sets (host float64, by set name).

        The CPU backends call :meth:`_strip_matrix` for each set. The gpu
        backend joins the sets into one panel array, so one launch of the
        doublet kernel gives the potentials of all of them, and sums each
        column block per strip as :func:`ventorum.panel3d.gpu.strip_sum`
        does. A (target, panel) value does not depend on the other panels
        of the launch, so each matrix has the bits of a separate call. The
        gpu host arrays are read-only, one array per set. Their float64
        device copies stay for the strip systems of the configuration until
        its strips are cleared or the solve call ends (see
        :meth:`_strip_system_device`).

        Parameters
        ----------
        sets : dict
            Wake panel corners with shape (Nw, 4, 3) in m, by strip name.
            All sets have the strips of *wake*.
        wake : PanelWake
            Wake that gives the panel indices of each strip.

        Returns
        -------
        dict
            Strip influence matrices with shape (N, Ns) [-], by strip name.
        """
        shapes = {np.shape(panels) for panels in sets.values()}
        joinable = (len(shapes) == 1 and len(wake.strip_panel_indices) > 0
                    and all(np.asarray(p).dtype == np.float64 for p in sets.values()))
        if self.backend != "gpu" or not sets or not joinable:
            return {name: self._strip_matrix(panels, wake)[0] for name, panels in sets.items()}
        import torch

        from ventorum.panel3d import gpu as gpu_mod

        names = list(sets)
        joined = np.concatenate([sets[name] for name in names]) if len(names) > 1 else sets[names[0]]
        mat_cw = gpu_mod.doublet_potential_device(
            self.centroids,
            joined,
            device=self._gpu_device,
            dtype=torch.float64,
            far_ratio=self.far_ratio,
        )
        sums = gpu_mod._strip_sums(mat_cw, wake.strip_panel_indices, len(names))
        del mat_cw
        # One copy to the host for all sets, then one array of its own per
        # set: an attitude entry that keeps the wake strips keeps no image data.
        stacked = torch.stack(sums).cpu().numpy()
        out = {}
        for k, name in enumerate(names):
            host = np.array(stacked[k], copy=True)
            host.flags.writeable = False
            out[name] = host
            # The device copy is found by the identity of its host array.
            self._gpu_strips[name] = (host, sums[k])
        return out

    def _strip_system_device(self, cfg: _Configuration, parity: str):
        """Return the float64 strip influence matrix of one system on the device [-].

        Same operations in the same order as :meth:`_strip_system`, on the
        device. A read-only host strip matrix gets one device copy, which
        serves while the configuration keeps that host array. The copies go
        with :meth:`_clear_strips` or at the end of the solve call, and the
        copies of one configuration only are kept.
        """
        import torch

        sign = -1.0 if parity == "asym" else 1.0

        def device(name):
            host = cfg.strips[name]
            kept = self._gpu_strips.get(name)
            if kept is not None and kept[0] is host:
                return kept[1]
            frozen = isinstance(host, np.ndarray) and not host.flags.writeable
            # PyTorch does not wrap a read-only array: upload a writeable copy.
            data = np.array(host, dtype=np.float64, copy=True) if frozen else np.asarray(host, dtype=np.float64)
            copy = torch.as_tensor(data, dtype=torch.float64, device=self._gpu_device)
            if frozen:
                self._gpu_strips[name] = (host, copy)
            return copy

        d_mat = device("self")
        if "m" in cfg.strips:
            d_mat = d_mat + sign * device("m")
        if "g" in cfg.strips:
            d_mat = d_mat + device("g")
        if "yg" in cfg.strips:
            d_mat = d_mat + sign * device("yg")
        return d_mat

    def _wake_index_device(self, wake: PanelWake) -> tuple:
        """Return the upper and lower trailing-edge panel indices of *wake* as device int64 tensors.

        The tensors of the last wake are kept with a copy of its index
        arrays; they serve while the index values stay the same.
        """
        import torch

        wake_up = np.asarray(wake.wake_up, dtype=np.int64)
        wake_lo = np.asarray(wake.wake_lo, dtype=np.int64)
        kept = self._gpu_wake_index
        if kept is not None and np.array_equal(kept[0], wake_up) and np.array_equal(kept[2], wake_lo):
            return kept[1], kept[3]
        up = torch.as_tensor(wake_up, device=self._gpu_device)
        lo = torch.as_tensor(wake_lo, device=self._gpu_device)
        self._gpu_wake_index = (wake_up.copy(), up, wake_lo.copy(), lo)
        return up, lo

    def _clear_strips(self, cfg: _Configuration) -> None:
        """Drop the strip matrices of a configuration and their device copies (gpu backend)."""
        held = list(cfg.strips.values())
        cfg.strips.clear()
        for name, kept in list(self._gpu_strips.items()):
            if any(kept[0] is host for host in held):
                del self._gpu_strips[name]

    def _uses_ground_krylov(self, cfg: _Configuration) -> bool:
        """Return whether this configuration can use CPU float64 GMRES.

        A viscous evaluator (V2) needs the LU factors of every configuration:
        it solves the unit systems again for each strip source. The shared
        ground anchor drops them, so it is not used then. A gradient call
        (the adjoint) keeps the factors too, and uses the direct LU.
        """
        return (self.ground_solver in ("auto", "krylov") and cfg.ground is not None
                and self.backend != "gpu" and self.kutta == "morino"
                and self._viscous_strips is None and self._viscous_evaluator is None
                and not self._keep_factors_adjoint)

    def _ground_height(self, cfg: _Configuration) -> float:
        """Return the height [m] of the moment reference point above the ground of *cfg*.

        Ground configurations with the same height share one anchor LU. The
        plane offset itself is not a height: with a reference point away
        from the origin it changes with the attitude at a fixed height.
        """
        normal, offset = cfg.ground
        return round(float(np.dot(self.ref_point, normal)) - float(offset), 12)

    def _ground_matrix(self, cfg, parity):
        """Assemble one ground system [-] and source sums [m^2/s per onset]."""
        sign, cols = self._parity_sign_cols(parity)
        a_body, rhs = self._body_system(parity)
        normal, offset = cfg.ground
        image = reflect_panels_plane(self.body_verts, normal, offset)
        image_m = (reflect_panels_plane(self._body_verts_m, normal, offset)
                   if self.mesh.half else None)
        a_img, rhs_img = self._pair_system(image, image_m, sign, cols)
        mat_a = self._add(a_body, a_img)
        self._config_strips(cfg)
        if len(cfg.wake.panels):
            _fold_wake(mat_a, self._strip_system(cfg, parity), cfg.wake)
        return mat_a, rhs + rhs_img

    def _ground_gmres(self, mat_a, lu_info, rhs, initial):
        """Retain the single-column SciPy reference for parity tests only.

        Use Saad and Schultz (1986), SIAM J. Sci. Stat. Comput. 7(3),
        pp. 856-869, and Saad (2003), Iterative Methods for Sparse Linear
        Systems, second edition, chapters 6 and 9. Specific page and
        equation numbers for right preconditioning: to be checked.
        Solve A M^-1 y = b - A x_anchor, then x = x_anchor + M^-1 y.
        Inputs are A [-] and unit doublets and right-hand sides in
        m^2/s per unit onset. Return x, inner iterations [-], relative
        true residual [-], and convergence status.
        """
        norm_b = float(np.linalg.norm(rhs))
        if norm_b == 0.0:
            return np.zeros_like(rhs), 0, 0.0, True

        def inverse(v):
            return self._lu_solve(lu_info, v)

        operator = scipy.sparse.linalg.LinearOperator(
            mat_a.shape, matvec=lambda v: mat_a @ inverse(v), dtype=np.float64,
        )
        count = 0

        def iteration(_):
            nonlocal count
            count += 1

        # SciPy before 1.12 calls the relative tolerance "tol".
        parameters = inspect.signature(scipy.sparse.linalg.gmres).parameters
        tolerance = "tol" if "tol" in parameters and "rtol" not in parameters else "rtol"
        correction, info = scipy.sparse.linalg.gmres(
            operator, rhs - mat_a @ initial, restart=50,
            maxiter=_GROUND_GMRES_MAXITER, atol=0.0,
            callback=iteration, callback_type="legacy", **{tolerance: _GROUND_GMRES_INNER_RTOL},
        )
        solution = initial + inverse(correction)
        residual = float(np.linalg.norm(rhs - mat_a @ solution) / norm_b)
        return solution, count, residual, info == 0 and np.isfinite(residual) and residual <= _GROUND_GMRES_RTOL

    def _ground_gmres_lockstep(self, mat_a, lu_info, rhs, initial):
        """Solve independent right-preconditioned GMRES columns in lockstep.

        Follow Saad and Schultz (1986), SIAM J. Sci. Stat. Comput. 7(3),
        pp. 856-869, and Saad (2003), Iterative Methods for Sparse Linear
        Systems, second edition, chapters 6 and 9. Use modified
        Gram-Schmidt and Givens rotations. Algorithm and equation
        numbers: to be checked. Each column has its own Krylov space.

        Parameters
        ----------
        mat_a : numpy.ndarray
            System matrix with shape (N, N) [-].
        lu_info : tuple
            Anchor LU factors and pivots of the right preconditioner [-].
        rhs : numpy.ndarray
            Right-hand sides with shape (N, K) in m^2/s per unit onset.
        initial : numpy.ndarray
            Anchor solutions with shape (N, K) in m^2/s per unit onset.

        Returns
        -------
        solution : numpy.ndarray
            Solutions with shape (N, K) in m^2/s per unit onset.
        counts : numpy.ndarray
            Inner iteration counts per column [-].
        residuals : numpy.ndarray
            Relative true residuals per column [-].
        accepted : numpy.ndarray
            Inner convergence and true-residual acceptance per column.
        matrix_passes : int
            Products with mat_a [-]. Count each initial, restart and final
            residual pass, and each shared Arnoldi pass. All-zero right-hand
            sides need no passes. Direct solves do not use this counter.
        """
        n, k = rhs.shape
        solution = np.array(initial, dtype=np.float64, copy=True)
        counts = np.zeros(k, dtype=int)
        residuals = np.zeros(k)
        inner_done = np.zeros(k, dtype=bool)
        norm_b = np.linalg.norm(rhs, axis=0)
        nonzero = np.flatnonzero(norm_b != 0.0)
        solution[:, norm_b == 0.0] = 0.0
        inner_done[norm_b == 0.0] = True
        if not len(nonzero):
            return solution, counts, residuals, inner_done, 0

        residual = np.zeros_like(solution)
        residual[:, nonzero] = rhs[:, nonzero] - mat_a @ solution[:, nonzero]
        matrix_passes = 1
        # Match the reference correction solve: its RHS is b - A x_anchor.
        limit = _GROUND_GMRES_INNER_RTOL * np.linalg.norm(residual, axis=0)
        inner_done[nonzero] = np.linalg.norm(residual[:, nonzero], axis=0) == 0.0
        active = np.flatnonzero(~inner_done)
        restart = min(50, n)
        for start in range(0, _GROUND_GMRES_MAXITER, restart):
            if not len(active):
                break
            steps = min(restart, _GROUND_GMRES_MAXITER - start)
            basis = np.zeros((k, n, steps + 1))
            preconditioned = np.zeros((k, n, steps))
            hessenberg = np.zeros((k, steps + 1, steps))
            cosine = np.zeros((k, steps))
            sine = np.zeros((k, steps))
            projected = np.zeros((k, steps + 1))
            for col in active:
                beta = float(np.linalg.norm(residual[:, col]))
                basis[col, :, 0] = residual[:, col] / beta
                projected[col, 0] = beta
            remaining = []
            for step in range(steps):
                # The only dense inverse and matrix passes of this iteration.
                vectors = basis[active, :, step].T
                z = self._lu_solve(lu_info, vectors)
                work = mat_a @ z
                matrix_passes += 1
                next_active = []
                counts[active] += 1
                for j, col in enumerate(active):
                    preconditioned[col, :, step] = z[:, j]
                    w = work[:, j].copy()
                    before = float(np.linalg.norm(w))
                    h = hessenberg[col]
                    v = basis[col]
                    # Modified Gram-Schmidt: the same dot products of the
                    # strided basis columns as before, one row at a time.
                    for row in range(step + 1):
                        coefficient = np.dot(v[:, row], w)
                        h[row, step] = coefficient
                        w -= coefficient * v[:, row]
                    h[step + 1, step] = np.linalg.norm(w)
                    breakdown = h[step + 1, step] <= _EPS * before
                    if not breakdown:
                        v[:, step + 1] = w / h[step + 1, step]
                    if step:
                        # Earlier rotations on Python floats: the same IEEE
                        # double operations as on NumPy scalars, faster.
                        column = h[:step + 1, step].tolist()
                        c_rot = cosine[col, :step].tolist()
                        s_rot = sine[col, :step].tolist()
                        for row in range(step):
                            upper, lower = column[row], column[row + 1]
                            column[row] = c_rot[row] * upper + s_rot[row] * lower
                            column[row + 1] = -s_rot[row] * upper + c_rot[row] * lower
                        h[:step + 1, step] = column
                    diagonal = float(np.hypot(h[step, step], h[step + 1, step]))
                    if diagonal == 0.0 or not np.isfinite(diagonal):
                        # No valid correction exists in this column's space.
                        continue
                    cosine[col, step] = h[step, step] / diagonal
                    sine[col, step] = h[step + 1, step] / diagonal
                    h[step, step] = diagonal
                    h[step + 1, step] = 0.0
                    projected[col, step + 1] = -sine[col, step] * projected[col, step]
                    projected[col, step] *= cosine[col, step]
                    inner_done[col] = abs(projected[col, step + 1]) <= limit[col]
                    if inner_done[col] or breakdown or step + 1 == steps:
                        size = step + 1
                        weights = scipy.linalg.solve_triangular(h[:size, :size], projected[col, :size])
                        solution[:, col] += preconditioned[col, :, :size] @ weights
                        if not inner_done[col] and not breakdown:
                            remaining.append(col)
                    else:
                        next_active.append(col)
                active = np.asarray(next_active, dtype=int)
                if not len(active):
                    break
            active = np.asarray(remaining, dtype=int)
            if len(active) and start + steps < _GROUND_GMRES_MAXITER:
                residual[:, active] = rhs[:, active] - mat_a @ solution[:, active]
                matrix_passes += 1
                inner_done[active] = np.linalg.norm(residual[:, active], axis=0) <= limit[active]
                active = active[~inner_done[active]]

        final = rhs[:, nonzero] - mat_a @ solution[:, nonzero]
        matrix_passes += 1
        residuals[nonzero] = np.linalg.norm(final, axis=0) / norm_b[nonzero]
        accepted = inner_done & np.isfinite(residuals) & (residuals <= _GROUND_GMRES_RTOL)
        return solution, counts, residuals, accepted, matrix_passes

    def _ensure(self, cfg: _Configuration, parities: list[str]) -> None:
        """Solve missing unit systems, with an optional ground LU anchor."""
        if not self._uses_ground_krylov(cfg):
            if (self._viscous_strips is not None or self._viscous_evaluator is not None) and cfg.ground is not None:
                cfg.ground_solver_reason = "viscous coupling: one direct LU per configuration"
            self._ensure_direct(cfg, parities)
            return
        missing = [p for p in parities if p not in cfg.systems]
        if not missing:
            return
        height = self._ground_height(cfg)
        anchor = next((c for c in self._configs.values()
                       if c.ground_anchor and self._ground_height(c) == height), None)
        if anchor is None or anchor is cfg:
            cfg.ground_anchor = True
            if cfg.ground_solver == "krylov":
                # A cached iterative configuration needs direct units before
                # it can supply the initial guess of a new anchor.
                missing = list(dict.fromkeys([*cfg.systems, *parities]))
                cfg.systems.clear()
                cfg.ground_solver = "direct"
            self._ensure_direct(cfg, missing)
            self._clear_strips(cfg)
            return
        self._protected_factors.add(anchor.key)
        self._touch_factors(anchor)
        # An onset added on a later call also needs its anchor unit solution.
        self._ensure_direct(anchor, missing)
        self._clear_strips(anchor)
        if cfg.unit_mu is None:
            cfg.unit_mu = np.zeros((len(self.centroids), 6), dtype=np.float64)
        cfg.ground_solver = "krylov"
        if self.ground_solver == "auto":
            cfg.ground_solver_reason = "auto: krylov in ground effect"
        for parity in missing:
            _, cols = self._parity_sign_cols(parity)
            mat_a, rhs = self._ground_matrix(cfg, parity)
            sol, counts, residuals, ok, passes = self._ground_gmres_lockstep(
                mat_a, anchor.systems[parity], -rhs, anchor.unit_mu[:, list(cols)],
            )
            cfg.unit_mu[:, list(cols)] = sol
            cfg.matrix_passes += passes
            for idx, col in enumerate(cols):
                cfg.iterations[col] = int(counts[idx])
                cfg.relative_residuals[col] = float(residuals[idx])
            del mat_a
            if not np.all(ok):
                cfg.fallbacks.append({"parity": parity, "iterations": dict(cfg.iterations),
                                      "relative_residuals": dict(cfg.relative_residuals)})
                # All unit solutions of this configuration must become direct.
                needed = list(dict.fromkeys([*cfg.systems, *parities]))
                cfg.systems.clear()
                cfg.ground_solver = "direct"
                cfg.ground_anchor = True
                self._ensure_direct(cfg, needed)
                self._drop_factors(anchor)
                self._clear_strips(cfg)
                return
            # The unit solutions suffice for later conditions. Drop the matrix.
            cfg.systems[parity] = None
        self._update_unit_gradients(cfg)
        self._clear_strips(cfg)

    def _ensure_direct(self, cfg: _Configuration, parities: list[str]) -> None:
        """Assemble and factorize the missing systems of a configuration.

        Each system is ``A = A_body + A_image + fold(D)``: the kept
        free-air body parity matrix, the image parity matrix of the pair
        kernel in ground effect, and the summed wake strips of the system
        on the trailing-edge columns. Only the factorized systems, the
        body parity matrices and the strip matrices are kept.
        """
        if self._viscous_strips is not None and "asym" in parities:
            raise ValueError(
                "Viscous panel coupling does not support asymmetric flow on a half mesh; use a full mesh."
            )
        # Transpiration needs arbitrary source columns after the unit onsets.
        # CPU angle correction uses strip sums. The GPU has its own solve,
        # except for the V2 strip layers, which solve source columns there too.
        transpiration = (
            self._viscous_evaluator is not None
            and self._viscous_strips is None
            and (self.backend != "gpu" or getattr(self, "_v2_strip_layers", False))
        )
        keep_factors = (self.kutta == "pressure" or cfg.ground_anchor or transpiration
                        or self._keep_factors_adjoint)
        missing = [p for p in parities if p not in cfg.systems
                   or (keep_factors and cfg.systems[p] is None)]
        if not missing:
            return
        if self.ground_solver == "auto" and cfg.ground_anchor:
            cfg.ground_solver_reason = "auto: direct anchor"
        half = bool(self.mesh.half)
        in_ground = cfg.ground is not None
        parts = self._body_parts or {}
        body_cached = all(f"A_{p}" in parts for p in missing)
        n_panels = len(self.centroids)
        itemsize = self._gpu_dtype.itemsize if self.backend == "gpu" else 8
        incoming = (len(missing) * (n_panels * n_panels * itemsize + n_panels * 4)
                    if keep_factors else 0)
        if self._viscous_strips is not None:
            incoming += n_panels * len(self._viscous_components) * len(self._viscous_strips) * 8
        self._trim_factors((0, incoming) if self.backend == "gpu" else (incoming, 0))
        self._check_gpu_memory(half, in_ground, len(missing), body_cached)
        has_wake = len(cfg.wake.panels) > 0
        self._config_strips(cfg)
        image, image_m = self._ground_images(cfg)

        if cfg.unit_mu is None:
            cfg.unit_mu = np.zeros((n_panels, 6), dtype=np.float64)
        for parity in missing:
            sign, cols = self._parity_sign_cols(parity)
            a_body, rhs = self._body_system(parity)
            if in_ground:
                # Ground images: equal source and doublet strengths, reflected panels.
                a_img, rhs_img = self._pair_system(image, image_m, sign, cols)
                mat_a = self._add(a_body, a_img)
                del a_img
                rhs = rhs + rhs_img
            else:
                mat_a = self._copy(a_body)
            if has_wake:
                if self.backend == "gpu":
                    d_mat = self._strip_system_device(cfg, parity).to(self._gpu_dtype)
                else:
                    d_mat = self._strip_system(cfg, parity)
                _fold_wake(mat_a, d_mat, cfg.wake)
            lu_info = self._factorize(mat_a)
            del mat_a
            cfg.systems[parity] = lu_info
            if self._viscous_strips is None:
                self._unit_solutions(cfg, lu_info, rhs, cols, parity, image, image_m)
            elif parity in ("sym", "full"):
                self._unit_solutions(cfg, lu_info, rhs[:, :len(cols)], cols, parity)
                cfg.viscous_units = self._lu_solve(lu_info, -rhs[:, len(cols):])
                self._viscous_solve_count += (1 if parity == "full" else len(cols)) + 1
                self._viscous_rhs_count += rhs.shape[1]
            cfg.iterations.update(dict.fromkeys(cols, 0))
            cfg.relative_residuals.update(dict.fromkeys(cols))
            if not keep_factors:
                cfg.systems[parity] = None
                self._factors_dropped += 1
            del lu_info
        self._update_unit_gradients(cfg)
        if self.kutta == "morino":
            self._clear_strips(cfg)

    def _unit_solutions(self, cfg, lu_info, rhs, cols, parity, image=None, image_m=None) -> None:
        """Solve the unit onset right-hand sides of one system.

        *rhs* holds the source sums ``B @ sigma_unit[:, cols]`` with shape
        (N, K) in m^2/s per unit onset. The right-hand sides are ``-rhs``.
        For float32 LU, apply one step of Carson and Higham (2018),
        Algorithm 1.1. Use the original float64 system for the residual.
        Keep the update in float64 for the surface gradient. A difference
        of rounded doublets loses accuracy on short trailing-edge panels.
        """
        if self.backend == "gpu":
            import torch

            sol = self._lu_solve(lu_info, (-rhs).to(self._gpu_dtype))
            if self._float32_gpu:
                residual = self._unit_defect(cfg, parity, rhs, sol, image, image_m)
                correction = self._lu_solve(lu_info, residual.to(self._gpu_dtype))
                updated = sol.to(torch.float64) + correction.to(torch.float64)
                sol = updated.to(self._gpu_dtype)
                # Report the residual of the final device field, after rounding.
                res = self._float64_unit_residuals(cfg, parity, rhs, sol, image, image_m)
                cfg.float64_residuals.update(zip(cols, res.tolist()))
            else:
                updated = sol
            if cfg.unit_mu_t is None:
                cfg.unit_mu_t = torch.zeros(
                    (len(self.centroids), 6), dtype=self._gpu_dtype, device=self._gpu_device
                )
            cfg.unit_mu_t[:, list(cols)] = sol
            cfg.unit_mu[:, list(cols)] = updated.cpu().numpy()
            return
        if parity == "full":
            # Keep the memory layout of the solve output: the superposition
            # products then round as in every earlier version.
            cfg.unit_mu = self._lu_solve(lu_info, -np.ascontiguousarray(rhs))
            return
        # Solve all unit onsets of the system in one call, as the full
        # system does. A PyTorch CPU solve of one column on several threads
        # was up to 100 times slower than a solve of three columns. One
        # call changes the order of the triangular solve operations only.
        cfg.unit_mu[:, list(cols)] = self._lu_solve(lu_info, -np.ascontiguousarray(rhs))

    @property
    def _float32_gpu(self) -> bool:
        """Return True for the gpu backend with a float32 factorization and solve."""
        if self.backend != "gpu":
            return False
        import torch

        return self._gpu_dtype == torch.float32

    def _unit_defect(self, cfg, parity, rhs, x, image=None, image_m=None):
        """Return the float64 residual vectors of solutions of one system on the device.

        The float32 GPU path rounds the system matrix to float32 before
        the LU factorization. Each call forms ``A64 x`` in float64, one
        block of rows at a time (see
        :func:`ventorum.panel3d.gpu.doublet_pair_matvec_device`): with the
        float64 blocks that the assembly kept in this solve call when it
        kept them, else with a new pass of the original float64 doublet
        pair kernels, without storing ``A64``. Both give the same bits. The
        system is ``A64 = C_body + sign * C_mirror`` (+ the ground image
        pair) + the fold of the float64 wake strips on the trailing-edge
        columns. Each call needs one pass per panel set. It reuses the
        right-hand sides and does no factorization. The unit solutions
        and the strip sensitivities of the pressure Kutta use it.

        Parameters
        ----------
        cfg : _Configuration
            Configuration of the system (wake strips must be present).
        parity : str
            ``"full"``, ``"sym"`` or ``"asym"``.
        rhs : torch.Tensor
            Float64 sums ``R`` with shape (N, K); the right-hand sides are
            ``b = -R``. Unit onsets give source sums in m^2/s per unit
            onset. Strip sensitivities give strip influences [-].
        x : torch.Tensor
            Solutions with shape (N, K) in the units of ``R``.
        image, image_m : numpy.ndarray or None
            Ground image panels of the body and of its mirror with shape
            (N, 4, 3) in m, or None in free air.

        Returns
        -------
        torch.Tensor
            ``b - A64 x`` with shape (N, K) in the units of ``R``.
        """
        import torch

        from ventorum.panel3d import gpu as gpu_mod

        sign, _ = self._parity_sign_cols(parity)
        x64 = x.to(torch.float64)
        panels_m = self._body_verts_m if self.mesh.half else None
        ax = gpu_mod.doublet_pair_matvec_device(
            self.centroids, self.body_verts, panels_m, sign, x64,
            device=self._gpu_device, far_ratio=self.far_ratio,
        )
        if image is not None:
            ax += gpu_mod.doublet_pair_matvec_device(
                self.centroids, image, image_m, sign, x64,
                device=self._gpu_device, far_ratio=self.far_ratio,
            )
        if len(cfg.wake.panels) > 0:
            d64 = self._strip_system_device(cfg, parity)
            up, lo = self._wake_index_device(cfg.wake)
            # The fold adds strip s to column up_s and subtracts it from column lo_s.
            ax += d64 @ (x64.index_select(0, up) - x64.index_select(0, lo))
        return -rhs.to(torch.float64) - ax

    def _float64_unit_residuals(self, cfg, parity, rhs, x, image=None, image_m=None) -> np.ndarray:
        """Return the float64 relative residuals of the unit solutions [-].

        Use the inputs of :meth:`_unit_defect`. Divide each residual norm
        by the norm of its right-hand side unless that norm is zero.
        """
        import torch

        residual = self._unit_defect(cfg, parity, rhs, x, image, image_m)
        norm_r = torch.linalg.vector_norm(residual, dim=0)
        norm_b = torch.linalg.vector_norm(rhs.to(torch.float64), dim=0)
        rel = torch.where(norm_b > 0.0, norm_r / torch.where(norm_b > 0.0, norm_b, 1.0), norm_r)
        return rel.cpu().numpy()

    def _full_unit_mu(self, unit_mu: np.ndarray) -> np.ndarray:
        """Return the unit doublets on the full mesh with shape (Nf, 6)."""
        if not self.mesh.half:
            return unit_mu
        left = unit_mu.copy()
        left[:, list(_ASYM_COLS)] *= -1.0
        return np.vstack([unit_mu, left])

    def _update_unit_gradients(self, cfg: _Configuration) -> None:
        """Compute the surface gradients of the six unit solutions on the full mesh."""
        grad = surface_gradient(self._grad_op, self._full_unit_mu(cfg.unit_mu))
        cfg.unit_grad = np.ascontiguousarray(np.transpose(grad, (0, 2, 1)))
        if self.backend == "gpu":
            import torch

            cfg.unit_grad_t = torch.as_tensor(
                cfg.unit_grad, dtype=self._gpu_dtype, device=self._gpu_device
            )

    # ------------------------------------------------------------------
    # Conditions
    # ------------------------------------------------------------------

    def _condition_velocity(
        self,
        condition: FlightCondition,
        points: np.ndarray,
    ) -> np.ndarray:
        """Return local onset flow velocity at points for the condition."""
        alpha = float(condition.alpha)
        beta = float(condition.beta)
        v_inf = float(condition.V_inf)
        d = freestream_direction(alpha, beta)
        v_trans = v_inf * d[None, :]

        w_rot = rotation_velocity(condition, points, self.ref_point)
        if w_rot is not None:
            return v_trans + w_rot
        return np.broadcast_to(v_trans, points.shape)

    def _condition_coeffs(self, condition: FlightCondition) -> np.ndarray:
        """Return the six unit-onset weights for a flight condition."""
        alpha = float(condition.alpha)
        beta = float(condition.beta)
        v_inf = float(condition.V_inf)
        d = freestream_direction(alpha, beta)
        u = v_inf * d[0]
        v = v_inf * d[1]
        w = v_inf * d[2]
        p = float(getattr(condition, "p", 0.0))
        q = float(getattr(condition, "q", 0.0))
        r = float(getattr(condition, "r", 0.0))
        return np.array([u, v, w, p, q, r], dtype=np.float64)

    def _reconstruct_full_mu(self, unit_mu: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        """Reconstruct the full mesh Morino doublets from half or full solve."""
        mu_body = unit_mu @ coeffs
        if not self.mesh.half:
            return np.array(mu_body, dtype=float, copy=True)
        mu_sym = unit_mu[:, list(_SYM_COLS)] @ coeffs[list(_SYM_COLS)]
        mu_asym = unit_mu[:, list(_ASYM_COLS)] @ coeffs[list(_ASYM_COLS)]
        mu_left = mu_sym - mu_asym
        return np.concatenate([mu_body, mu_left])

    def _trefftz(self, cfg: _Configuration, mu_full, condition, wake_gamma=None) -> float:
        """Trefftz-plane induced drag of a configuration (images in ground effect)."""
        return compute_trefftz_induced_drag(
            wake=cfg.full_wake,
            mu=mu_full,
            V_inf=float(condition.V_inf),
            rho=float(condition.rho),
            S_ref=self.S_ref,
            wake_dir=cfg.wake_dir,
            ground=cfg.ground,
            wake_gamma=wake_gamma,
        )

    def _trefftz_pair(self, cfg: _Configuration, mu_full, condition, coeffs, wake_gamma=None):
        """Return the Trefftz drag [-], yawing moment [-] and side force [-] of one condition.

        The yawing moment is in stability axes, about the reference point
        (:func:`ventorum.panel3d.post.compute_trefftz_yawing_moment`). The
        side force is in wind axes
        (:func:`ventorum.panel3d.post.compute_trefftz_side_force`). A
        symmetric flow on a half mesh (no asymmetric onset in *coeffs*)
        gives 0 exactly for both, as in the vortex lattice.

        In free air (body-axis wake, no ground) the configuration keeps the
        Trefftz factors, arms and segments of its wake for all conditions.
        These give the same floating-point operations as
        :func:`ventorum.panel3d.post._trefftz_drag_and_yaw` and
        :func:`ventorum.panel3d.post._trefftz_side_force`, and therefore
        the same bits, without the trace geometry of each condition. In
        ground effect the plane basis of the two paths rounds differently,
        so the configuration uses the functions of each condition.
        """
        wake = cfg.full_wake
        if cfg.wake_dir is None and cfg.ground is None and len(wake.wake_up):
            cdi, cn, cy = self._trefftz_pair_cached(cfg, mu_full, condition, wake_gamma)
        else:
            cdi, cn = _trefftz_drag_and_yaw(
                wake, mu_full, float(condition.V_inf), float(condition.rho), self.S_ref,
                wake_dir=cfg.wake_dir, ground=cfg.ground, wake_gamma=wake_gamma,
                yaw=(condition, self.b_ref, self.ref_point),
            )
            cy = _trefftz_side_force(
                wake, mu_full, condition, self.S_ref, wake_dir=cfg.wake_dir, wake_gamma=wake_gamma,
            )
        # A symmetric flow has no yaw moment only about a reference point on
        # the plane y = 0 (off it, the drag has the arm y_ref).
        if (self.mesh.half and not np.any(np.asarray(coeffs)[list(_ASYM_COLS)] != 0.0)
                and float(self.ref_point[1]) == 0.0):
            cn = 0.0
            cy = 0.0
        return cdi, cn, cy

    def _trefftz_geometry(self, cfg: _Configuration) -> None:
        """Compute the Trefftz factors, arms and segments of a configuration once.

        The arms depend on the reference point [m]. The configuration keeps
        a copy of the point that the arms belong to and computes the arms
        again when the point of the solver is not equal to that copy (an
        edit in place or a new array). The strips are those of
        :func:`ventorum.panel3d.wake._trace_strips`: the wake strips, with
        the root strips of a wing on a body cut at the body side.
        """
        wake, _ = _trace_strips(cfg.full_wake)
        if len(wake.wake_up) and cfg.trefftz_factors is None:
            cfg.trefftz_factors = _trefftz_factors(wake, cfg.wake_dir, cfg.ground)
        ref_point = np.asarray(self.ref_point, dtype=np.float64).reshape(3)
        if cfg.trefftz_arms is None or not np.array_equal(cfg.trefftz_ref, ref_point):
            cfg.trefftz_arms = _trefftz_arms(wake, cfg.wake_dir, ref_point)
            cfg.trefftz_ref = np.array(ref_point, copy=True)
        if cfg.trefftz_segments is None:
            cfg.trefftz_segments = _trefftz_segments(wake, cfg.wake_dir)

    def _trefftz_pair_cached(self, cfg: _Configuration, mu_full, condition, wake_gamma):
        """Return the free-air Trefftz drag, yawing moment and side force [-] from cached factors.

        The strip terms come from :func:`ventorum.panel3d.post._trefftz_batch`
        with one condition. The drag coefficient then uses the expressions
        of :func:`ventorum.panel3d.post._trefftz_drag_and_yaw` (speed in
        m/s, density in kg/m^3, S_ref in m^2).
        """
        wake, owner = _trace_strips(cfg.full_wake)
        self._trefftz_geometry(cfg)
        if wake_gamma is None:
            gamma = mu_full[wake.wake_up] - mu_full[wake.wake_lo]
        else:
            gamma = np.asarray(wake_gamma, dtype=float).reshape(len(cfg.full_wake.wake_up))
            gamma = gamma if owner is None else gamma[owner]
        v_inf, rho = float(condition.V_inf), float(condition.rho)
        _, speed, _, lift, drag = _condition_arrays([condition])
        if v_inf <= 1.0e-12 or self.S_ref <= 1.0e-12:
            cdi, cn = 0.0, 0.0
        else:
            _, strip = _trefftz_batch(
                gamma[None, :], speed, np.array([rho]), self.S_ref, cfg.trefftz_factors, False,
                return_strips=True,
            )
            d_ind = -0.5 * rho * float(np.sum(strip[0]))
            q_inf = 0.5 * rho * v_inf**2
            cdi = float(d_ind / (q_inf * self.S_ref))
            cn = float(_trefftz_yaw_batch(
                strip, np.array([v_inf]), np.array([rho]), lift, drag, self.S_ref, self.b_ref,
                cfg.trefftz_arms,
            )[0])
        cy = float(_trefftz_side_batch(gamma[None, :], speed, lift, drag, self.S_ref, cfg.trefftz_segments)[0])
        return cdi, cn, cy

    def _evaluate_result(self, cfg: _Configuration, condition: FlightCondition) -> PanelResult:
        """Evaluate coefficients and distributions of one condition (Morino Kutta)."""
        v_inf = float(condition.V_inf)
        coeffs = self._condition_coeffs(condition)
        unit_mu = cfg.unit_mu
        v_onset_full = self._condition_velocity(condition, self._full_geom.centroid)
        if self.backend == "gpu":
            from ventorum.panel3d import gpu as gpu_mod

            mu_body, sigma_body, _, v_surf_full, cp_full = gpu_mod.evaluate_condition_on_device(
                cfg.unit_mu_t,
                self._gpu_unit_sigma,
                cfg.unit_grad_t,
                coeffs,
                v_onset_full,
                self._full_geom.normal,
                v_inf,
                has_rates(condition),
            )
        else:
            mu_body = unit_mu @ coeffs
            sigma_body = self._unit_sigma @ coeffs
            grad_full = np.einsum("k,nkd->nd", coeffs, cfg.unit_grad)
            v_surf_full, cp_full = compute_surface_velocity_and_cp(
                v_onset_full, self._full_geom.normal, grad_full, v_inf, has_rates(condition)
            )

        forces = integrate_forces_and_moments(
            cp=cp_full,
            areas=self._full_geom.area,
            normals=self._full_geom.normal,
            centroids=self._moment_points,
            condition=condition,
            S_ref=self.S_ref,
            b_ref=self.b_ref,
            c_ref=self.c_ref,
            ref_point=self.ref_point,
        )

        if not self.mesh.half:
            mu_full = mu_body
        else:
            mu_sym = unit_mu[:, list(_SYM_COLS)] @ coeffs[list(_SYM_COLS)]
            mu_asym = unit_mu[:, list(_ASYM_COLS)] @ coeffs[list(_ASYM_COLS)]
            mu_left = mu_sym - mu_asym
            mu_full = np.concatenate([mu_body, mu_left])
        cdi_trefftz, cn_trefftz, cy_farfield = self._trefftz_pair(cfg, mu_full, condition, coeffs)

        n_panels = len(self.centroids)
        cp_out = cp_full[:n_panels]
        v_surf_out = v_surf_full[:n_panels]

        up_te = np.asarray(cfg.wake.wake_up, dtype=int)
        lo_te = np.asarray(cfg.wake.wake_lo, dtype=int)
        if up_te.size:
            te_resid = float(np.max(np.abs(cp_out[up_te] - cp_out[lo_te])))
            mu_wake = mu_body[up_te] - mu_body[lo_te]
        else:
            te_resid = 0.0
            mu_wake = np.zeros(0, dtype=float)

        return PanelResult(
            CL=forces["CL"],
            CD_pressure=forces["CD_pressure"],
            CDi_trefftz=cdi_trefftz,
            CY=forces["CY"],
            Cl=forces["Cl"],
            Cm=forces["Cm"],
            Cn=forces["Cn"],
            cp=cp_out,
            mu=mu_body,
            sigma=sigma_body,
            velocity=v_surf_out,
            condition=condition,
            kutta="morino",
            kutta_iters=0,
            kutta_residual=te_resid,
            kutta_converged=True,
            trust_note="",
            mu_w=mu_wake,
            Cn_trefftz=cn_trefftz,
            CY_farfield=cy_farfield,
        )

    def _condition_bytes(self) -> int:
        """Return a conservative temporary array size per condition [bytes].

        Count float64 host and device fields, pressure force work arrays,
        superposition work arrays and the endpoint circulation vectors.
        Returned result arrays are not temporary storage.
        """
        strips = len(self._full_wake.wake_up)
        return 8 * (48 * len(self._full_geom.area) + 16 * strips + 12 * strips**2 + 256)

    def _evaluate_results_batch(self, cfg, conditions, coeffs):
        """Evaluate one Morino chunk with onset weights in m/s and rad/s.

        Conditions have one wake and image configuration. Coeffs has
        shape (K, 6). Return PanelResult objects in condition order.
        """
        _, speed, rho, lift, drag = _condition_arrays(conditions)
        n = len(self.centroids)
        wake, _ = _trace_strips(cfg.full_wake)
        self._trefftz_geometry(cfg)
        if self.backend == "gpu":
            import torch

            from ventorum.panel3d.gpu import _evaluate_conditions_on_device

            def device_array(a, dtype=torch.float64):
                return torch.as_tensor(a, dtype=dtype, device=self._gpu_device)

            ref_point = np.asarray(self.ref_point, dtype=np.float64).reshape(3)
            if cfg.gpu_post is None or not np.array_equal(cfg.gpu_post_ref, ref_point):
                geometry = {
                    "normal": device_array(self._full_geom.normal),
                    "area": device_array(self._full_geom.area),
                    "arm": device_array(self._full_geom.centroid - ref_point),
                    "moment_arm": device_array(self._moment_points - ref_point),
                    "unit_mu": device_array(cfg.unit_mu),
                    "half": self.mesh.half,
                }
                trefftz = None
                if len(wake.wake_up):
                    trefftz = (
                        tuple(device_array(a) for a in cfg.trefftz_factors),
                        device_array(wake.wake_up, torch.int64),
                        device_array(wake.wake_lo, torch.int64), self.S_ref, cfg.ground is not None,
                    )
                cfg.gpu_post = geometry, trefftz
                # The arms belong to this point [m]. An edit of the point
                # (in place or a new array) rebuilds them, as the Trefftz arms.
                cfg.gpu_post_ref = np.array(ref_point, copy=True)
            else:
                # An antisymmetric solve can fill new unit columns on a
                # later call. Refresh only this small linear field.
                cfg.gpu_post[0]["unit_mu"] = device_array(cfg.unit_mu)
            mu, sigma, velocity, cp, force, moment, cdi, strip, gamma = _evaluate_conditions_on_device(
                cfg.unit_mu_t, self._gpu_unit_sigma, cfg.unit_grad_t,
                coeffs, speed, rho, *cfg.gpu_post,
            )
            forces = _force_coefficients_batch(
                force, moment, speed, rho, lift, drag, self.S_ref, self.b_ref, self.c_ref,
            )
        else:
            # Fixed contractions keep each result independent of chunk size.
            mu = np.einsum("nk,ck->cn", cfg.unit_mu, coeffs, order="C")
            sigma = np.einsum("nk,ck->cn", self._unit_sigma, coeffs, order="C")
            gradient = _gradient_superposition(coeffs, cfg.unit_grad)
            omega = coeffs[:, 3:] * np.array([-1.0, 1.0, -1.0])
            onset = coeffs[:, None, :3] - np.cross(
                omega[:, None, :], self._full_geom.centroid - self.ref_point,
            )
            rates = np.any(coeffs[:, 3:] != 0.0, axis=1)
            velocity, cp = _surface_velocity_batch(
                onset, self._full_geom.normal, gradient, speed, rates,
            )
            forces = _integrate_batch(
                cp, self._full_geom, speed, rho, lift, drag,
                self.S_ref, self.b_ref, self.c_ref, self.ref_point,
            )
            mu_full = mu
            if self.mesh.half:
                left = (np.einsum("nk,ck->cn", cfg.unit_mu[:, _SYM_COLS],
                                  coeffs[:, _SYM_COLS], order="C")
                        - np.einsum("nk,ck->cn", cfg.unit_mu[:, _ASYM_COLS],
                                    coeffs[:, _ASYM_COLS], order="C"))
                mu_full = np.concatenate([mu, left], axis=1)
            gamma = mu_full[:, wake.wake_up] - mu_full[:, wake.wake_lo]
            cdi, strip = _trefftz_batch(
                gamma, speed, rho, self.S_ref, cfg.trefftz_factors, cfg.ground is not None,
                return_strips=True,
            )
        # Trefftz yawing moment (stability axes); a symmetric flow on a half
        # mesh gives 0 exactly, as in the vortex lattice.
        cn = _trefftz_yaw_batch(strip, speed, rho, lift, drag, self.S_ref, self.b_ref, cfg.trefftz_arms)
        # Trefftz side force (wind axes), with the same symmetric-flow rule.
        cy = _trefftz_side_batch(gamma, speed, lift, drag, self.S_ref, cfg.trefftz_segments)
        if self.mesh.half:
            symmetric = ~np.any(coeffs[:, list(_ASYM_COLS)] != 0.0, axis=1)
            # The yaw moment of a symmetric flow is 0 only about a reference
            # point on the plane y = 0 (off it, the drag has the arm y_ref).
            if float(self.ref_point[1]) == 0.0:
                cn[symmetric] = 0.0
            cy[symmetric] = 0.0
        up, lo = cfg.wake.wake_up, cfg.wake.wake_lo
        mu_w = mu[:, up] - mu[:, lo]
        residual = (np.max(np.abs(cp[:, up] - cp[:, lo]), axis=1)
                    if len(up) else np.zeros(len(conditions)))
        return [PanelResult(
            **{name: float(values[i]) for name, values in forces.items()},
            CDi_trefftz=float(cdi[i]), cp=cp[i, :n], mu=mu[i], sigma=sigma[i],
            velocity=velocity[i, :n], condition=condition,
            kutta_residual=float(residual[i]), mu_w=mu_w[i], Cn_trefftz=float(cn[i]),
            CY_farfield=float(cy[i]),
        ) for i, condition in enumerate(conditions)]

    def _strip_system(self, cfg: _Configuration, parity: str) -> np.ndarray:
        """Return the strip influence matrix of one system (host float64)."""
        sign = -1.0 if parity == "asym" else 1.0
        d_mat = np.array(cfg.strips["self"], copy=True)
        if "m" in cfg.strips:
            d_mat = d_mat + sign * cfg.strips["m"]
        if "g" in cfg.strips:
            d_mat = d_mat + cfg.strips["g"]
        if "yg" in cfg.strips:
            d_mat = d_mat + sign * cfg.strips["yg"]
        return d_mat

    def _pressure_sensitivity(self, cfg: _Configuration, coeffs: np.ndarray):
        """Return (z_solve, z_full, wake_up, wake_lo, expand) of the pressure Kutta.

        *expand* maps the unknown corrections to the corrections of all
        strips of the full wake.
        """
        self._config_strips(cfg)
        n_strips = len(cfg.wake.wake_up)
        if not self.mesh.half:
            z = self._solve_host(cfg, "full", -self._strip_system(cfg, "full"))
            up = np.asarray(cfg.wake.wake_up, dtype=int)
            lo = np.asarray(cfg.wake.wake_lo, dtype=int)
            return z, z, up, lo, lambda d: d
        z_sym = self._solve_host(cfg, "sym", -self._strip_system(cfg, "sym"))
        if not np.any(coeffs[list(_ASYM_COLS)] != 0.0):
            # Symmetric flow: one correction per right strip and its mirror.
            up = np.asarray(cfg.wake.wake_up, dtype=int)
            lo = np.asarray(cfg.wake.wake_lo, dtype=int)
            return z_sym, np.vstack([z_sym, z_sym]), up, lo, lambda d: np.concatenate([d, d])
        # Asymmetric flow: one correction per strip of the full wake.
        z_asym = self._solve_host(cfg, "asym", -self._strip_system(cfg, "asym"))
        z_same = 0.5 * (z_sym + z_asym)
        z_other = 0.5 * (z_sym - z_asym)
        z_solve = np.hstack([z_same, z_other])
        z_full = np.block([[z_same, z_other], [z_other, z_same]])
        up = np.asarray(cfg.full_wake.wake_up, dtype=int)
        lo = np.asarray(cfg.full_wake.wake_lo, dtype=int)
        if up.shape[0] != 2 * n_strips:
            raise RuntimeError("The full wake of a half mesh must hold two strips per half strip.")
        return z_solve, z_full, up, lo, lambda d: d

    def _pressure_refusal(self, condition, iterations=0, residual=None, lstsq_steps=0):
        """Keep a failed condition in its slot without exposing unconverged loads."""
        if residual is None:
            residual = np.nan
            reason = "The panel pair needs a common edge and a transverse distance on each side."
        else:
            reason = f"Final max|delta Cp|={residual:.3e}."
        unit = "iteration" if iterations == 1 else "iterations"
        msg = (
            f"Pressure Kutta did not converge in {iterations} {unit}. {reason} "
            "No closed pressure solution was found on this mesh. Check the trailing-edge mesh and outflow."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        n = len(self.centroids)
        return PanelResult(
            CL=np.nan, CD_pressure=np.nan, CDi_trefftz=np.nan, CY=np.nan, Cl=np.nan, Cm=np.nan, Cn=np.nan,
            Cn_trefftz=np.nan, CY_farfield=np.nan,
            cp=np.full(n, np.nan), mu=np.full(n, np.nan), sigma=np.full(n, np.nan),
            velocity=np.full((n, 3), np.nan), mu_w=np.full(len(self.wake.wake_up), np.nan),
            condition=condition, kutta="pressure", kutta_converged=False, kutta_error=msg,
            kutta_iters=iterations, kutta_residual=residual, kutta_lstsq_steps=lstsq_steps, trust_note=msg,
        )

    def _evaluate_pressure_result(
        self, cfg: _Configuration, condition: FlightCondition
    ) -> PanelResult:
        """Evaluate one flight condition with the iterative pressure Kutta."""
        coeffs = self._condition_coeffs(condition)
        mu_solve0 = cfg.unit_mu @ coeffs
        sigma_body = self._unit_sigma @ coeffs
        mu_full0 = self._reconstruct_full_mu(cfg.unit_mu, coeffs)
        v_inf = float(condition.V_inf)
        v_onset_full = self._condition_velocity(condition, self._full_geom.centroid)

        if len(cfg.wake.wake_up) == 0:
            z_solve = np.zeros((len(mu_solve0), 0))
            z_full = np.zeros((len(mu_full0), 0))
            up = lo = np.zeros(0, dtype=int)

            def expand(d):
                return d
        else:
            # The wake response depends only on the configuration and on the
            # symmetry case of the flow. Compute it once and keep it.
            case = "asym" if self.mesh.half and np.any(coeffs[list(_ASYM_COLS)] != 0.0) else "sym"
            cached = cfg.pressure_wake.get(case)
            if cached is None:
                cached = self._pressure_sensitivity(cfg, coeffs)
                # The surface gradients of z_full below belong to this
                # array. A change in place must not make them old.
                cached[1].flags.writeable = False
                cfg.pressure_wake[case] = cached
                self._pressure_solve_count += 1
            z_solve, z_full, up, lo, expand = cached

        rates = has_rates(condition)
        pairs = None
        if len(up):
            velocity, _ = _surface_cp(
                self._grad_op, mu_full0, v_onset_full, self._full_geom.normal, v_inf, rates,
            )
            pairs = _edge_gradient(
                self._full_mesh, self._full_geom, cfg.full_wake, expand(np.arange(len(up))),
                velocity, v_onset_full, rates,
            )
            if pairs is None:
                return self._pressure_refusal(condition)
        edge = pairs if isinstance(pairs, _EdgeGradient) else None
        g_z = None
        if len(up):
            # The surface gradients of the wake response depend only on the
            # configuration and the symmetry case. Compute them once for
            # the conditions of a group (one sparse product with Nu columns).
            kept = cfg.pressure_grad.get(case)
            if kept is None or kept[0] is not z_full:
                g_z = surface_gradient(self._grad_op, z_full)
                g_z.flags.writeable = False
                cfg.pressure_grad[case] = (z_full, g_z)
            g_z = cfg.pressure_grad[case][1]
        kres = solve_pressure_kutta(
            mu_full0,
            z_full,
            self._grad_op,
            up,
            lo,
            self._full_geom.normal,
            v_onset_full,
            v_inf,
            rates=rates, edge=edge, g_z=g_z,
        )
        if not kres.converged:
            return self._pressure_refusal(condition, kres.n_iters, kres.residual, kres.lstsq_steps)

        mu_solve = mu_solve0 + z_solve @ kres.delta
        mu_full = kres.mu_full
        grad_full = surface_gradient(self._grad_op, mu_full)
        if edge is not None:
            _, panel_cp = compute_surface_velocity_and_cp(
                v_onset_full, self._full_geom.normal, grad_full, v_inf, rates,
            )
            edge.apply(grad_full, kres.delta)
        v_surf_full, cp_full = compute_surface_velocity_and_cp(
            v_onset_full, self._full_geom.normal, grad_full, v_inf, rates,
        )
        diagnostics = {}
        if pairs is not None:
            diagnostics = _pressure_diagnostics(pairs, cp_full if edge is None else panel_cp, v_surf_full)
        forces = integrate_forces_and_moments(
            cp=cp_full,
            areas=self._full_geom.area,
            normals=self._full_geom.normal,
            centroids=self._moment_points,
            condition=condition,
            S_ref=self.S_ref,
            b_ref=self.b_ref,
            c_ref=self.c_ref,
            ref_point=self.ref_point,
        )

        # Trefftz drag with the corrected wake strengths of all strips.
        up_f = np.asarray(cfg.full_wake.wake_up, dtype=int)
        lo_f = np.asarray(cfg.full_wake.wake_lo, dtype=int)
        if up_f.size:
            gamma_full = (mu_full[up_f] - mu_full[lo_f]) + expand(kres.delta)
        else:
            gamma_full = np.zeros(0, dtype=float)
        cdi_trefftz, cn_trefftz, cy_farfield = self._trefftz_pair(
            cfg, mu_full, condition, coeffs, wake_gamma=gamma_full,
        )

        n_panels = len(self.centroids)
        n_strips = len(cfg.wake.wake_up)
        return PanelResult(
            CL=forces["CL"],
            CD_pressure=forces["CD_pressure"],
            CDi_trefftz=cdi_trefftz,
            CY=forces["CY"],
            Cl=forces["Cl"],
            Cm=forces["Cm"],
            Cn=forces["Cn"],
            cp=cp_full[:n_panels],
            mu=np.array(mu_solve, dtype=float, copy=True),
            sigma=sigma_body,
            velocity=v_surf_full[:n_panels],
            condition=condition,
            kutta="pressure",
            kutta_iters=int(kres.n_iters),
            kutta_residual=float(kres.residual),
            kutta_converged=bool(kres.converged),
            kutta_lstsq_steps=int(kres.lstsq_steps),
            **diagnostics,
            mu_w=np.array(gamma_full[:n_strips], dtype=float, copy=True),
            Cn_trefftz=cn_trefftz,
            CY_farfield=cy_farfield,
        )

    def _full_mesh_solver(self) -> PanelSolver:
        """Return the full-mesh solver of a half mesh (built once, when needed)."""
        if self._full_solver is None:
            self._full_solver = PanelSolver(
                self._full_mesh,
                wake_length=self.wake_length,
                n_wake=self.n_wake,
                far_ratio=self.far_ratio,
                S_ref=self.S_ref,
                b_ref=self.b_ref,
                c_ref=self.c_ref,
                ref_point=self.ref_point,
                kutta=self.kutta,
                backend=self.backend,
                device=self._device_arg,
                dtype=self._dtype_arg,
                ground_solver=self.ground_solver,
                cpu_lu=self.cpu_lu,
                _reuse_full_from=self,
            )
            self._full_solver._keep_factors_adjoint = self._keep_factors_adjoint
        else:
            # Follow an edit of the reference point of this solver (its own
            # unit onsets and caches are reset by the next solve call).
            self._full_solver.ref_point = self.ref_point
        return self._full_solver

    def _to_half(self, res: PanelResult) -> PanelResult:
        """Return a full-mesh result with the distributions of the right half."""
        n_panels = len(self.centroids)
        n_strips = len(self.wake.wake_up)
        return dataclasses.replace(
            res,
            cp=np.array(res.cp[:n_panels], copy=True),
            mu=np.array(res.mu[:n_panels], copy=True),
            sigma=np.array(res.sigma[:n_panels], copy=True),
            velocity=np.array(res.velocity[:n_panels], copy=True),
            mu_w=None if res.mu_w is None else np.array(res.mu_w[:n_strips], copy=True),
        )

    def solve_relaxed(self, condition: FlightCondition, ground=None, *, tol: float = 1e-5, max_iter: int = 200):
        """Solve one condition with an experimental relaxed doublet wake.

        On the GPU backend, a short device memory or a GPU out-of-memory
        error warns once and solves the same case on the CPU: the owner
        decided that a case that needs more memory than is available is not
        refused. The result of that CPU solve has the note of
        :func:`ventorum.gpu.memory.device_memory_note` with the device
        reason in ``notes``.

        Parameters
        ----------
        condition : FlightCondition
            Flight condition to solve.
        ground : GroundPlane or tuple or None, optional
            Ground normal and offset [m]. None uses the condition height [m].
        tol : float, optional
            Limit on the undamped slope and path residuals [-].
        max_iter : int, optional
            Maximum number of wake updates [-].

        Returns
        -------
        ventorum.panel3d.relaxation.RelaxedWakeResult
            Last solved loads, full wake geometry [m], convergence data and
            notes.
        """
        from ventorum.panel3d.relaxation import solve_relaxed

        try:
            return solve_relaxed(self, condition, ground, tol, max_iter)
        except Exception as exc:  # noqa: BLE001 - only the memory errors are caught
            if self.backend != "gpu":
                raise
            from ventorum.gpu import memory
            from ventorum.gpu.pipeline import is_out_of_memory

            if isinstance(exc, memory.DeviceMemoryShort):
                reason = memory.warn_device_memory_fallback(exc, "The relaxed-wake 3D panel solve")
            elif is_out_of_memory(exc):
                reason = memory.warn_out_of_memory_fallback(exc, "The relaxed-wake 3D panel solve")
            else:
                raise
        state = solve_relaxed(self._cpu_solver(), condition, ground, tol, max_iter)
        # The result note gives the device reason of the fallback (owner decision).
        state.notes.append(memory.device_memory_note(reason))
        return state

    def _cpu_solver(self) -> PanelSolver:
        """Return a solver of the same mesh and options on the automatic CPU backend."""
        from ventorum.solvers.panel3d import _auto_cpu_backend

        solver = PanelSolver(
            self.mesh,
            wake_length=self.wake_length,
            n_wake=self.n_wake,
            far_ratio=self.far_ratio,
            S_ref=self.S_ref,
            b_ref=self.b_ref,
            c_ref=self.c_ref,
            ref_point=self.ref_point,
            kutta=self.kutta,
            backend=_auto_cpu_backend()[0],
            ground_solver=self.ground_solver,
            cpu_lu=self.cpu_lu,
        )
        solver._keep_factors_adjoint = self._keep_factors_adjoint
        return solver

    def solve(self, condition: FlightCondition, ground=None) -> PanelResult:
        """Solve potential flow for a given flight condition.

        Parameters
        ----------
        condition : FlightCondition
            Flight condition to evaluate.
        ground : GroundPlane or tuple or None, optional
            Explicit ground plane (an object with ``normal`` and ``offset``
            [m], or a tuple ``(normal, offset)``). None uses ``condition.h``.

        Returns
        -------
        PanelResult
            Forces, moments, pressure, doublet and source distributions.
        """
        return self.solve_conditions([condition], grounds=None if ground is None else [ground])[0]

    def solve_conditions(
        self,
        conditions: Sequence[FlightCondition],
        grounds: Sequence | None = None,
    ) -> list[PanelResult]:
        """Solve potential flow for multiple flight conditions.

        Conditions are grouped by configuration: all free-air conditions
        share one configuration; in ground effect each (attitude, height)
        group is one configuration. Each system of a configuration is
        factorized once with the direct option. The default auto option
        uses GMRES for eligible CPU Morino ground systems. It reuses one
        anchor per reference-point ground height [m], as the explicit
        Krylov option does. Other systems use direct solves.

        Parameters
        ----------
        conditions : sequence of FlightCondition
            Flight conditions to solve.
        grounds : sequence or None, optional
            Explicit ground plane of each condition (an object with
            ``normal`` and ``offset`` [m], a tuple ``(normal, offset)``, or
            None). None for all conditions uses ``condition.h``. An explicit
            plane replaces ``condition.h``.

        Returns
        -------
        list of PanelResult
            List of solution results corresponding to each condition.
            In a batch of two or more conditions a refused pressure
            solution has a kutta_error and NaN loads and distributions.

        Raises
        ------
        ValidityError
            If the only requested pressure solution cannot close.
        """
        with self._device_scope():
            results = self._solve_conditions(conditions, grounds)
        if len(results) == 1 and results[0].kutta_error:
            raise ValidityError(results[0].kutta_error)
        return results

    @contextlib.contextmanager
    def _device_scope(self):
        """Hold the float64 matrices and strip copies of one gpu solve call on the solver.

        The float32 Warp assembly keeps float64 blocks for the residual
        products in the store of the call (see
        :func:`ventorum.panel3d.kernels_warp._matrix_scope`). The solver
        holds the store while the call runs, so the panel cache counts it.
        At the end of the call it empties the store, drops the device
        geometry that the call used and the device strip copies: nothing
        of it stays on the device after the call. The full-mesh sub-solver
        of a half mesh runs inside this scope, so its device copies go
        too.
        """
        if self.backend != "gpu" or self._float64_store is not None:
            yield
            return
        from ventorum.panel3d.kernels_warp import _matrix_scope, _MatrixStore

        store = _MatrixStore()
        self._float64_store = store
        try:
            with _matrix_scope(store):
                yield
        finally:
            store.close()
            self._float64_store = None
            # Drop the device copies of the call also on the full-mesh
            # sub-solver: it runs inside this scope and does not open one.
            for solver in (self, self._full_solver):
                if solver is not None:
                    solver._gpu_strips.clear()
                    solver._gpu_wake_index = None

    def _solve_conditions(self, conditions, grounds):
        """Keep pressure refusals in place, even in a one-case full-mesh group."""
        self._sync_unit_onsets()
        conds = list(conditions)
        self._factors_dropped = 0
        self._configurations_evicted = 0
        self._bound_configurations()
        self._read_factor_budgets()
        if not conds:
            return []
        if grounds is None:
            ground_list = [None] * len(conds)
        else:
            ground_list = list(grounds)
            if len(ground_list) != len(conds):
                raise ValueError(
                    f"grounds holds {len(ground_list)} entries for {len(conds)} conditions."
                )

        # Group the conditions by configuration (checks the clearances).
        groups: dict[tuple, list[int]] = {}
        meta: dict[tuple, tuple] = {}
        for idx, (cond, gnd) in enumerate(zip(conds, ground_list)):
            key, wake_dir, gp = self._config_key(cond, gnd)
            if gp is not None and key not in groups:
                self._check_clearance(self._full_mesh.nodes, gp)
            groups.setdefault(key, []).append(idx)
            meta[key] = (wake_dir, gp)

        results: list[PanelResult | None] = [None] * len(conds)
        start_clock = self._factor_clock
        try:
            for key, indices in groups.items():
                wake_dir, gp = meta[key]
                full_indices = []
                if self.mesh.half:
                    if not self._symmetric_config(wake_dir, gp):
                        full_indices = indices
                    elif float(self.ref_point[1]) != 0.0:
                        # Offset roll and yaw onsets contain both parities.
                        # Use the existing full solve for these conditions only.
                        full_indices = [i for i in indices if conds[i].p != 0.0 or conds[i].r != 0.0]
                if full_indices:
                    sub = self._full_mesh_solver()
                    sub_res = sub._solve_conditions(
                        [conds[i] for i in full_indices], grounds=[gp] * len(full_indices)
                    )
                    self._factors_dropped += sub._factors_dropped
                    self._configurations_evicted += sub._configurations_evicted
                    for idx, res in zip(full_indices, sub_res):
                        results[idx] = self._to_half(res)
                    full_set = set(full_indices)
                    indices = [i for i in indices if i not in full_set]
                    if not indices:
                        continue
                cfg = self._configs.get(key)
                if cfg is None:
                    cfg = self._new_config(key, wake_dir, gp)
                    self._configs[key] = cfg
                self._configs.move_to_end(key)
                self._protected_factors = {key}
                self._touch_factors(cfg)
                group_conditions = [conds[i] for i in indices]
                coeff_rows = _condition_arrays(group_conditions)[0]
                self._ensure(cfg, self._parities_needed(coeff_rows))
                if self._viscous_evaluator is not None:
                    for idx in indices:
                        results[idx] = self._viscous_evaluator(self, cfg, conds[idx])
                    self._clear_strips(cfg)
                elif self.kutta == "morino":
                    size = max(1, _CONDITION_BATCH_BYTES // self._condition_bytes())
                    for start in range(0, len(indices), size):
                        chunk = indices[start:start + size]
                        evaluated = self._evaluate_results_batch(
                            cfg, group_conditions[start:start + size], coeff_rows[start:start + size],
                        )
                        for idx, res in zip(chunk, evaluated):
                            results[idx] = res
                else:
                    for idx in indices:
                        results[idx] = self._evaluate_pressure_result(cfg, conds[idx])
                    # Keep the strips and the wake response gradients for all
                    # conditions of the group, then drop them.
                    self._clear_strips(cfg)
                    cfg.pressure_grad.clear()

                self._protected_factors.clear()
                self._trim_factors()
        except BaseException:
            # A configuration that did not finish holds partial unit solutions,
            # factors and post-processing caches. Do not serve them to a later
            # call: drop every configuration touched by this call, so that a
            # retry gives the result of a fresh solver.
            for unfinished in [k for k, c in self._configs.items() if c.factor_use > start_clock]:
                del self._configs[unfinished]
            self._protected_factors.clear()
            raise

        missing = [i for i, r in enumerate(results) if r is None]
        if missing:
            raise RuntimeError(
                f"solve_conditions left no result at condition index {missing[0]} "
                f"(missing indices: {missing})."
            )
        return [r for r in results if r is not None]
