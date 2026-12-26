# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Solver kernels shared by the public solver classes.

* :func:`solve_vlm`: vortex-lattice method. Flow tangency at the control
  points: ``(V_inf + v) . n_bc = 0``.
* :func:`solve_llt_linear`: linear numerical lifting line after Phillips &
  Snyder (2000). The Kutta-Joukowski lift equals the section lift
  ``a0 (alpha - alpha_L0)`` at the local velocity in the section plane
  (:mod:`ventorum.aero.section_speed`). Swept surfaces use the
  three-quarter-chord point of Weissinger with the section correction of
  Cayon et al.
* :func:`solve_llt_nonlinear`: the lifting line with the section lift taken
  from the polar at the local speed and angle in the section plane
  (:mod:`ventorum.aero.section_speed`), solved by Newton's method with a line
  search (Phillips & Snyder 2000, Phillips 2004).

References
----------
W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic
lifting-line theory", Journal of Aircraft 37(4), 2000, pp. 662-670.
J. Weissinger, "The lift distribution of swept-back wings", NACA TM 1120, 1947.
O. Cayon, M. Gaunaa and R. Schmehl, Energies 16, 3061, 2023, section 2.2, eq. 3.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ventorum.aero.loads import group_strips_by_airfoil, stretched_wake_direction
from ventorum.aero.section_speed import (
    _GROUND_LINE_SLOPE_FLOOR,
    _onset_speed_relation,
    _onset_speed_strips,
    ground_polar_points,
    image_velocity,
    line_without_image,
    polar_ground_heights,
    residual_direction,
    section_axis,
    section_flow,
    section_residual,
    zero_lift_direction,
)
from ventorum.aero.system import (
    GroundPlane,
    UnknownMap,
    _core_group,
    build_sources,
    freestream_direction,
    is_symmetric_condition,
    lift_direction,
    make_unknown_map,
    panel_targets,
    rotation_velocity,
    side_direction,
)
from ventorum.aero.vortex import (
    HorseshoeSet,
    _induced_uniform_batch,
    induced_velocity,
    influence_matrix,
    new_kernel_cache,
    velocity_tensor_unknowns,
)
from ventorum.core.datatypes import FlightCondition, LinearAirfoil, TabulatedAirfoil
from ventorum.core.errors import ValidityError
from ventorum.core.trust import check_mach_scope, polar_limits
from ventorum.geometry.lattice import VortexLattice, section_cl, section_cl_slope
from ventorum.utils import memory


class _LastSolveStart(np.ndarray):
    """Hold a start circulation [m^2/s] of a state with the rule of the strips or of the last solve.

    :meth:`ventorum.solvers.nonlinear.NonlinearLLTSolver.solve_circulation`
    uses such a start only in the solves with the rule of the strips and in the
    last solve. In a sweep, a case without such strips takes the same first
    starts as after a case without convergence.
    """


@dataclass
class SolveInfo:
    """Hold the convergence information of a circulation solve.

    ``converged`` of the direct solves (vortex lattice and linear lifting
    line) is True when every circulation is a finite number and False when
    the solve gives a non-finite circulation (:func:`direct_solve_info`); it
    is not a check of the conditioning.
    ``condition_number`` is the LAPACK estimate of the 1-norm condition
    number of the system matrix (see :func:`lu_solve_with_condition`). Only
    the direct CPU solves of the vortex lattice and of the linear lifting
    line set it, and only when ``SolverSettings.report_condition`` is True;
    otherwise it is None.
    """

    converged: bool = True
    iterations: int = 1
    residual_history: list[float] = field(default_factory=list)
    symmetric: bool = False
    condition_number: float | None = None
    # Induced velocity [m/s] at the control point of every panel, shape
    # (n_panels, 3), when the solver has it (lifting line). The loads then
    # use it instead of a second kernel evaluation at the same points.
    v_control: np.ndarray | None = None
    # Speed |W| [m/s] at the section point of every panel, shape (n_panels,),
    # when the solver has it (lifting line). The profile drag then takes it and
    # needs no second kernel evaluation (ventorum.aero.drag_speed).
    section_speed: np.ndarray | None = None
    # Strips (indices of the lattice) that took the chordwise speed of their
    # onset in the nonlinear lifting line (see _llt_onset_speed_strips). An
    # empty array: the solution is from the last solve, and all strips have the
    # full section relation. None: all strips have the full relation, and the
    # solution is not from the last solve.
    onset_speed_strips: np.ndarray | None = None
    # Number of strip steps that the solve took (_own_circulation). Only the
    # last solve of the nonlinear lifting line has strip steps.
    strip_steps: int = 0
    # Distance of a repaired state of the nonlinear lifting line from the
    # linear lifting line (_llt_distance_from_linear), when it is above
    # _LINEAR_LIFT_LIMIT. The state is then no solution: converged is False.
    far_from_linear: float | None = None
    # True when strips of the onset-speed rule exist, but a strip without the
    # rule is past its stall in their state, so the result has the full
    # section relation on all strips.
    rule_given_up: bool = False
    # Local velocity [m/s] at the section point of every unknown at the last
    # state of the nonlinear lifting line, shape (n_unknowns, 3). The
    # onset-speed rule tests it without another kernel pass.
    velocity: np.ndarray | None = None


def _next_start(info: SolveInfo, gamma: np.ndarray) -> np.ndarray | None:
    """Return the start of the next case of a sweep from the solution *gamma* [m^2/s], or None.

    *info* is the information of the solve. A case without convergence gives
    no start. A solution with strips of the rule, or of the last solve, is a
    start of the solves with the rule and of the last solve only
    (:class:`_LastSolveStart`).
    """
    if not info.converged:
        return None
    return gamma if getattr(info, "onset_speed_strips", None) is None else np.asarray(gamma).view(_LastSolveStart)


_MIRROR_Y = np.array([1.0, -1.0, 1.0])


def direct_solve_info(g: np.ndarray | None, *, converged: bool | None = None, **kwargs) -> SolveInfo:
    """Return the :class:`SolveInfo` of a direct solve with the circulation *g* [m^2/s].

    A direct solve has no tolerance. ``converged`` is True when every value
    of *g* is finite. A non-finite input (for example a NaN lift-curve slope
    that the input checks did not stop) or a singular matrix gives a
    non-finite circulation; the result must then not report a converged
    solve. A batch can test all its cases at once and give the result of
    the test as *converged*; *g* is then not used (it can be None). The
    other fields come from *kwargs*.
    """
    if converged is None:
        converged = bool(np.all(np.isfinite(g)))
    return SolveInfo(converged=bool(converged), **kwargs)


def lu_solve_with_condition(A: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve ``A x = rhs`` by LU factorisation and estimate the 1-norm condition number of *A*.

    The LU factorisation with partial pivoting (``scipy.linalg.lu_factor``)
    solves the system (``scipy.linalg.lu_solve``). The LAPACK routine
    ``xGECON`` of the dtype of the factors then estimates the reciprocal
    condition number ``rcond`` of *A* in the 1-norm from the LU factors and
    ``||A||_1``. The estimate uses the method of Hager (1984) as refined by
    Higham (1988): it is a lower bound of the exact 1-norm condition number
    and is normally within a factor of 3 of it, but it is not exact.

    Cost: the estimate needs ``||A||_1`` (O(n^2)) and a few triangular
    solves with the factors (O(n^2) each), small against the factorisation
    (O(n^3)). The LU path of scipy can be slower than the solve of numpy
    that the default path uses, and its bits can differ from it in the
    last place.

    Parameters
    ----------
    A : numpy.ndarray
        System matrix, shape (n, n).
    rhs : numpy.ndarray
        Right-hand side, shape (n,) or (n, m).

    Returns
    -------
    x : numpy.ndarray
        Solution, with the shape of *rhs*.
    condition_number : float
        Estimate of the 1-norm condition number ``||A||_1 ||A^-1||_1`` [-],
        ``1 / rcond``. Infinity for a singular matrix (``rcond`` 0).

    References
    ----------
    W. W. Hager, "Condition estimates", SIAM Journal on Scientific and
    Statistical Computing 5(2), 1984, pp. 311-316.

    N. J. Higham, "FORTRAN codes for estimating the one-norm of a real or
    complex matrix, with applications to condition estimation", ACM
    Transactions on Mathematical Software 14(4), 1988, pp. 381-396.

    E. Anderson et al., LAPACK Users' Guide, 3rd ed., SIAM, 1999.
    """
    import scipy.linalg

    anorm = float(np.linalg.norm(A, 1))
    lu, piv = scipy.linalg.lu_factor(A)
    x = scipy.linalg.lu_solve((lu, piv), rhs)
    (gecon,) = scipy.linalg.lapack.get_lapack_funcs(("gecon",), (lu,))
    rcond, info = gecon(lu, anorm, norm="1")
    if info != 0:
        raise ValueError(f"LAPACK gecon failed with info = {info}.")
    rcond = float(rcond)
    return x, (float("inf") if rcond == 0.0 else 1.0 / rcond)


def _panel_velocity(lattice: VortexLattice, umap: UnknownMap, v_unknown: np.ndarray) -> np.ndarray:
    """Velocity at the control point of every panel from the values at the unknown panels.

    On a symmetric map the velocity of a left panel is the mirror image of the
    velocity of its mirror panel (the same rule as the symmetric fold of the loads).
    """
    v = np.empty((lattice.n_panels, 3))
    v[umap.unknown_panels] = v_unknown
    if umap.symmetric:
        left = lattice.geom_cache.get("left_panels")
        if left is None:
            left = np.setdiff1d(np.arange(lattice.n_panels), umap.unknown_panels)
            lattice.geom_cache["left_panels"] = left
        v[left] = v[lattice.panel_mirror[left]] * _MIRROR_Y
    return v


def _panel_velocity_batch(lattice: VortexLattice, umap: UnknownMap, v_unknown: np.ndarray) -> np.ndarray:
    """Return :func:`_panel_velocity` for K cases: *v_unknown* (K, n, 3) gives (K, n_panels, 3)."""
    K = v_unknown.shape[0]
    v = np.empty((K, lattice.n_panels, 3))
    v[:, umap.unknown_panels] = v_unknown
    if umap.symmetric:
        left = lattice.geom_cache.get("left_panels")
        if left is None:
            left = np.setdiff1d(np.arange(lattice.n_panels), umap.unknown_panels)
            lattice.geom_cache["left_panels"] = left
        v[:, left] = v[:, lattice.panel_mirror[left]] * _MIRROR_Y
    return v


def _unknown_map(lattice: VortexLattice, condition: FlightCondition,
                 ground: GroundPlane | None, use_symmetry: bool, *,
                 store: bool = True) -> UnknownMap:
    """Map panels to unknowns for one case; cache the map unless *store* is False.

    With ``store=False`` an existing cached map is read and a new map is
    computed without storing it. A memory estimate uses this: it must not add
    records to the stored history of the lattice.
    """
    sym = bool(use_symmetry) and is_symmetric_condition(condition, ground)
    model = lattice.geom_cache.get("body_model")
    if model is not None:
        if ground is not None or condition.h is not None:
            raise ValidityError("The lattice solvers support slender bodies only in free air.")
        sym = sym and model.symmetric
    # The map depends only on the lattice and the symmetry flag.
    key = ("unknown_map", sym)
    umap = lattice.geom_cache.get(key)
    if umap is None:
        umap = make_unknown_map(lattice, sym)
        umap.unknown_panels.setflags(write=False)
        umap.panel_column.setflags(write=False)
        if store:
            lattice.geom_cache[key] = umap
    return umap


def assemble_vlm(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None = None,
    use_symmetry: bool = True,
    wake_dir: np.ndarray | None = None,
    ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, UnknownMap]:
    """Matrix and right-hand side of the vortex-lattice system.

    With body rates in *condition*, the onset velocity at each control point
    includes the rotation about *ref_point* [m] (the origin if None):
    ``(V_inf d - Omega x (x - x_ref) + v) . n = 0``.

    With ``condition.mach > 0`` the solve uses the lattice stretched along
    the free stream (Goethert rule). The wake legs follow the stretched
    image of *wake_dir* (see :func:`ventorum.aero.loads.stretched_wake_direction`):
    the stretched free stream for a free-stream wake, the stretched body
    x-axis for a body-axis wake.
    """
    if lattice.collocation != "vlm":
        raise ValueError("assemble_vlm needs a lattice built with collocation='vlm'.")
    if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
        check_mach_scope(condition)
        if ground is not None:
            raise ValidityError("Compressibility correction (mach > 0) is not supported in ground effect.")
        import math
        M = float(condition.mach)
        beta = math.sqrt(1.0 - M * M)
        d = freestream_direction(condition.alpha, condition.beta)
        lift = lift_direction(condition.alpha)
        side = side_direction(condition.alpha, condition.beta)
        R = np.vstack([d, side, lift])
        rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)

        def to_s(pts: np.ndarray) -> np.ndarray:
            p_fs = (pts - rp) @ R.T
            p_s = p_fs.copy()
            p_s[:, 0] /= beta
            return p_s

        umap = _unknown_map(lattice, condition, ground, use_symmetry)
        a_s = to_s(lattice.a)
        b_s = to_s(lattice.b)
        a_te_s = to_s(lattice.a_te)
        b_te_s = to_s(lattice.b_te)
        w_fs = stretched_wake_direction(condition, wake_dir)
        group = _core_group(lattice)[lattice.panel_strip]
        src = HorseshoeSet(
            a=a_s, b=b_s, a_te=a_te_s, b_te=b_te_s,
            wake_dir=np.tile(w_fs, (lattice.n_panels, 1)),
            rc=lattice.rc,
            sign=np.ones(lattice.n_panels),
            column=umap.panel_column.copy(),
            group=group,
            a_kink=None if lattice.a_kink is None else to_s(lattice.a_kink),
            b_kink=None if lattice.b_kink is None else to_s(lattice.b_kink),
            leg_next=lattice.leg_next,
        )
        P = lattice.cp[umap.unknown_panels]
        P_s = to_s(P)
        tg = panel_targets(lattice, umap.unknown_panels)
        if lattice.fixed_control_points:
            from dataclasses import replace

            from ventorum.aero.section_slope import stretched_rows

            def eff(v: np.ndarray) -> np.ndarray:
                v_s = v @ R.T
                v_s[:, 0] /= beta
                return v_s

            # Calibrate the stretched section: its incompressible slope
            # target a0 gives the physical slope a0 / beta.
            rows = stretched_rows(lattice.a, lattice.b, lattice.cp, lattice.normal_bc, lattice.control_frac,
                                  lattice.chord, lattice.chord_dir, lattice.normal, lattice.a0, np,
                                  to_s, eff, np.array([beta * beta, 1.0, 1.0]))
            tg = replace(tg, section=(rows, umap.unknown_panels))
        n_bc = lattice.normal_bc[umap.unknown_panels]
        n_fs = n_bc @ R.T
        n_eff = n_fs.copy()
        n_eff[:, 0] /= beta
        A = influence_matrix(P_s, n_eff, src, umap.n, tg)
        return A, _vlm_rhs(lattice, umap, condition, ref_point), umap

    wd = freestream_direction(condition.alpha, condition.beta) if wake_dir is None else np.asarray(wake_dir, dtype=float)
    umap = _unknown_map(lattice, condition, ground, use_symmetry)
    src = build_sources(lattice, wd, umap, ground)
    P = lattice.cp[umap.unknown_panels]
    tg = panel_targets(lattice, umap.unknown_panels)
    n_bc = lattice.normal_bc[umap.unknown_panels]
    cache = lattice.kernel_cache
    margin: dict = {}
    A = influence_matrix(P, n_bc, src, umap.n, tg, cache=cache, cache_key=("vlm", umap.symmetric),
                         ground=ground is not None, margin=margin)
    if "margin" in margin:
        from ventorum.aero.section_slope import margin_key, record_margin

        record_margin(lattice, margin_key(ground.normal, ground.offset), margin["margin"])
    return A, _vlm_rhs(lattice, umap, condition, ref_point), umap


def _vlm_rhs(
    lattice: VortexLattice,
    umap: UnknownMap,
    condition: FlightCondition,
    ref_point: np.ndarray | None,
) -> np.ndarray:
    """Return the right-hand side of the vortex-lattice system [m/s], shape (umap.n,).

    Project the negative onset onto the panel normal. Include the rotation
    and the body wash at the tail (see :mod:`ventorum.bodies.lattice`).
    """
    d = freestream_direction(condition.alpha, condition.beta)
    P = lattice.cp[umap.unknown_panels]
    n_bc = lattice.normal_bc[umap.unknown_panels]
    rhs = -condition.V_inf * (n_bc @ d)
    w_rot = rotation_velocity(condition, P, ref_point)
    if w_rot is not None:
        rhs = rhs - np.sum(n_bc * w_rot, axis=1)
    model = lattice.geom_cache.get("body_model")
    if model is not None and model.tail.any():
        wash = model.wash(P, lattice.panel_strip[umap.unknown_panels], condition, ref_point)
        rhs -= np.sum(n_bc * wash, axis=1)
    return rhs


def _vlm_matrix_key(condition: FlightCondition, ground: GroundPlane | None, wake_dir: np.ndarray) -> tuple:
    """Return a key of the inputs that define the vortex-lattice matrix of one case.

    For one lattice and one unknown map, two cases with the same key have
    the same matrix (:func:`assemble_vlm`). Without compressibility the
    matrix depends only on the wake direction and the ground plane; the
    body rates, the speed and the flow angles change only the right-hand
    side. With a Mach number the stretched coordinates depend on alpha,
    beta and the Mach number, and the stretched wake also on the wake
    direction. The key compares the input values exactly (the bytes of
    the arrays), so it never joins two different matrices.
    """
    mach = getattr(condition, "mach", None)
    if mach is not None and mach > 0.0:
        return ("mach", float(condition.alpha), float(condition.beta), float(mach),
                np.asarray(wake_dir, dtype=float).tobytes())
    g = None if ground is None else (np.asarray(ground.normal, dtype=float).tobytes(), float(ground.offset))
    return ("wake", np.asarray(wake_dir, dtype=float).tobytes(), g)


# Largest stack of dense matrices of one chunk of solve_vlm_batch [bytes]:
# the shared default cap of ventorum.utils.memory, also used by the chunks of
# the ground-effect sweep and of the lifting-line batch. The cap of one chunk
# follows the available memory (ventorum.utils.memory).
_VLM_BATCH_BYTES = memory.DEFAULT_BATCH_BYTES


def solve_vlm(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None = None,
    use_symmetry: bool = True,
    wake_dir: np.ndarray | None = None,
    ref_point: np.ndarray | None = None,
    report_condition: bool = False,
) -> tuple[np.ndarray, SolveInfo]:
    """Solve the vortex lattice. Returns the circulation of every panel.

    *ref_point* [m] is the centre of the body rates (see :func:`assemble_vlm`).
    With *report_condition*, the solve uses :func:`lu_solve_with_condition`
    and ``SolveInfo.condition_number`` gets the 1-norm condition estimate;
    otherwise (default) the solve is ``numpy.linalg.solve``.
    """
    A, rhs, umap = assemble_vlm(lattice, condition, ground, use_symmetry, wake_dir, ref_point)
    if report_condition:
        g, cond = lu_solve_with_condition(A, rhs)
        return g[umap.panel_column], direct_solve_info(g, symmetric=umap.symmetric, condition_number=cond)
    g = np.linalg.solve(A, rhs)
    return g[umap.panel_column], direct_solve_info(g, symmetric=umap.symmetric)


def solve_vlm_batch(
    lattice: VortexLattice,
    conditions: list[FlightCondition],
    grounds: list[GroundPlane | None],
    use_symmetry: bool,
    wake_dirs: np.ndarray,
    ref_point: np.ndarray | None = None,
    report_condition: bool = False,
) -> list[tuple[np.ndarray, SolveInfo]] | None:
    """Solve the vortex lattice for K cases on the same lattice.

    The cases are put into groups by their unknown map: the symmetric map
    has about half the unknowns of the full map (for example a case with
    sideslip, or with a roll or yaw rate, has the full map). Each group is
    solved as below, and the results keep the order of the cases.

    Each system is assembled as in :func:`assemble_vlm` (with the kernel
    cache of the lattice). The cases whose matrices
    have the same inputs (:func:`_vlm_matrix_key`: the same wake direction
    and ground plane, for example the cases of the rate derivatives or a
    sweep with ``wake_alignment="body"``) share one matrix: it is assembled
    and factorised once and solved with the right-hand sides of all these
    cases. The other cases are solved in chunks: one call of the dense
    solver solves the stacked systems of one chunk, and the stack of one
    chunk is not larger than ``_VLM_BATCH_BYTES`` (256 MiB). A case with
    its own matrix gets the same result, to the last bit, as
    :func:`solve_vlm` for that case; a case that shares its matrix gets the
    same result to round-off. In ground effect the batch keeps the real
    fixed part of the matrix in a kernel cache of its own (one cache per
    call, freed at the end), so its cases agree with :func:`solve_vlm` to
    round-off.

    With *report_condition*, each matrix is factorised by
    :func:`lu_solve_with_condition` (one matrix at a time, no stack), and
    the ``SolveInfo`` of each case gets the 1-norm condition estimate of its
    matrix (cases that share a matrix share the estimate).

    Returns
    -------
    list of (gamma, SolveInfo) or None
        Circulation of every panel [m^2/s] and the information of each
        case, in the order of *conditions*. The function does not give
        None: the cases of different unknown maps are solved in groups. The
        type keeps None, so that the callers that test for it stay valid.
    """
    umaps = [_unknown_map(lattice, c, g, use_symmetry) for c, g in zip(conditions, grounds)]
    umap = umaps[0]
    if any(u is not umap for u in umaps):
        # One group per unknown map, in the order of the first case of each map.
        members: dict[int, list[int]] = {}
        for k, u in enumerate(umaps):
            members.setdefault(id(u), []).append(k)
        wake_dirs = np.asarray(wake_dirs, dtype=float)
        out: list = [None] * len(conditions)
        for ks in members.values():
            part = solve_vlm_batch(lattice, [conditions[k] for k in ks], [grounds[k] for k in ks], use_symmetry,
                                   wake_dirs[ks], ref_point, report_condition)
            for k, sol in zip(ks, part):
                out[k] = sol
        return out
    K, n = len(conditions), umap.n
    memory.check_case_fits(16 * n * n, n, "vortex-lattice batch")
    rhs = np.empty((K, n))
    groups: dict[tuple, list[int]] = {}
    for k, (cond, ground) in enumerate(zip(conditions, grounds)):
        group = groups.setdefault(_vlm_matrix_key(cond, ground, wake_dirs[k]), [])
        if group:
            rhs[k] = _vlm_rhs(lattice, umap, cond, ref_point)
        group.append(k)
    # The real fixed part of a ground case does not depend on the ground
    # plane, the wake direction or the flight speed. When the lattice has no
    # kernel cache (a pure ground batch), give this call one: the matrices of
    # its cases then share the assembled real fixed part (see assemble_vlm).
    # The cache dies with the call, so a later call never reads stale values.
    work = lattice
    if lattice.kernel_cache is None and len(groups) > 1 and any(g is not None for g in grounds):
        work = copy.copy(lattice)
        work.kernel_cache = new_kernel_cache()

    def matrix(k: int) -> np.ndarray:
        # Assembly gives the right-hand side of the first case of this group.
        A, rhs[k], _ = assemble_vlm(work, conditions[k], grounds[k], use_symmetry, wake_dirs[k], ref_point)
        return A

    g = np.empty((K, n))
    if report_condition:
        conds = [0.0] * K
        for ks in groups.values():
            gk, cond = lu_solve_with_condition(matrix(ks[0]), rhs[ks].T)
            g[ks] = gk.T
            for k in ks:
                conds[k] = cond
        return [(g[k][umap.panel_column],
                 direct_solve_info(g[k], symmetric=umap.symmetric, condition_number=conds[k]))
                for k in range(K)]
    single = [ks[0] for ks in groups.values() if len(ks) == 1]
    step = memory.chunk_size(8 * n * n, K, default=_VLM_BATCH_BYTES)
    for i0 in range(0, len(single), step):
        ks = single[i0:i0 + step]
        # A failed allocation gives the estimate and the memory, not a bare numpy error.
        with memory.allocation_guard("vortex-lattice batch", 16 * n * n * len(ks)):
            A = np.empty((len(ks), n, n))
            for j, k in enumerate(ks):
                A[j] = matrix(k)
            g[ks] = np.linalg.solve(A, rhs[ks][:, :, None])[:, :, 0]
    for ks in groups.values():
        if len(ks) > 1:
            # One LU factorisation for the right-hand sides of all cases of the group.
            with memory.allocation_guard("vortex-lattice batch", 16 * n * n):
                g[ks] = np.linalg.solve(matrix(ks[0]), rhs[ks].T).T
    return [(g[k][umap.panel_column], direct_solve_info(g[k], symmetric=umap.symmetric)) for k in range(K)]


def _llt_strip_data(lattice: VortexLattice, umap: UnknownMap) -> dict[str, np.ndarray]:
    if lattice.collocation != "llt":
        raise ValueError("Lifting-line solvers need a lattice built with collocation='llt'.")
    # Lattice-only data per unknown map: computed once per lattice.
    key = ("llt_strip_data", umap.symmetric)
    sd = lattice.geom_cache.get(key)
    if sd is None:
        from ventorum.core.trust import _llt_weissinger_mask

        s = lattice.panel_strip[umap.unknown_panels]
        sd = {
            "strip": s,
            "dl": lattice.dl[s],
            "area": lattice.area[s],
            "normal": lattice.normal[s],
            "chord_dir": lattice.chord_dir[s],
            "chord": lattice.chord[s],
            "a0": np.maximum(lattice.a0[s], 1e-6),
            "alpha_L0": lattice.alpha_L0[s],
        }
        # Section relation of the two solvers (ventorum.aero.section_speed).
        sd["axis"] = section_axis(sd["chord_dir"], sd["dl"])
        sd["zero_lift"] = zero_lift_direction(sd["normal"], sd["axis"], sd["alpha_L0"])
        swept = _llt_weissinger_mask(lattice)[s]
        if np.any(swept):
            # J. Weissinger (1947) and O. Cayon, M. Gaunaa and R. Schmehl
            # (2023), eq. 3. At half a chord behind a streamwise section's
            # vortex, its 2D velocity per unit circulation is -n/(pi c).
            # Remove it once, after the mirror and image sources are folded.
            chord = lattice.chord[s, None]
            sd["section"] = lattice.cp[umap.unknown_panels] + 0.5 * chord * sd["chord_dir"] * swept[:, None]
            sd["self"] = sd["normal"] / (np.pi * chord) * swept[:, None]
        for arr in sd.values():
            arr.setflags(write=False)
        lattice.geom_cache[key] = sd
    return sd


def _llt_ground_strip_data(lattice: VortexLattice, umap: UnknownMap) -> dict[str, np.ndarray]:
    """Return the strip data of the linear lifting line in ground effect.

    A section polar of a ground height holds the 2D ground effect, and the
    ground images of the wing hold it too. The slope and the zero-lift angle
    of such a polar are therefore those of the polar without its image
    (:func:`ventorum.aero.section_speed.line_without_image`). The image is at
    the height of the polar. The images of the wing give the 2D ground effect
    at the height of the strip. With the section point at the quarter chord,
    the image has no upwash there, so the upwash stays that of the height of
    the polar. A polar without circulation lift keeps its line. Without a
    strip to change, the result is :func:`_llt_strip_data`.
    """
    key = ("llt_ground_strip_data", umap.symmetric)
    data = lattice.geom_cache.get(key)
    if data is None:
        from ventorum.core.trust import _llt_weissinger_mask

        data = _llt_strip_data(lattice, umap)
        a0, alpha_L0 = data["a0"].copy(), data["alpha_L0"].copy()
        offset = 0.5 * _llt_weissinger_mask(lattice)[data["strip"]]
        changed = False
        for airfoil, idx in llt_strip_groups(lattice, umap):
            points = ground_polar_points(airfoil)
            if points is None:
                continue
            for value in np.unique(offset[idx]):
                own = idx[offset[idx] == value]
                a0[own], alpha_L0[own] = line_without_image(*points, airfoil.h_over_c, value, np)
                changed = True
        if changed:
            a0 = np.maximum(a0, _GROUND_LINE_SLOPE_FLOOR)
            data = {**data, "a0": a0, "alpha_L0": alpha_L0,
                    "zero_lift": zero_lift_direction(data["normal"], data["axis"], alpha_L0)}
            for arr in data.values():
                arr.setflags(write=False)
        lattice.geom_cache[key] = data
    return data


def polar_image_velocity(lattice: VortexLattice, umap: UnknownMap, ground: GroundPlane | None) -> np.ndarray | None:
    """Return the image velocity that the section polars of a case hold.

    A strip whose polar was made at a ground height has the velocity of the
    2D image of its bound vortex in the polar
    (:func:`ventorum.aero.section_speed.image_velocity`). The distance of this
    image is that of the polar, not that of the strip. The other strips have
    zero. The section relation of the nonlinear lifting line removes this
    velocity, so it counts the 2D ground effect once.

    Returns
    -------
    numpy.ndarray or None
        Velocity at the section points per unit circulation of the strip
        [1/m], shape (n_unknowns, 3). None in free air and without such a polar.
    """
    if ground is None:
        return None
    from ventorum.core.trust import _llt_weissinger_mask

    strips = _llt_strip_data(lattice, umap)["strip"]
    heights = polar_ground_heights([lattice.airfoils[s] for s in strips])
    if heights is None:
        return None
    on = np.isfinite(heights)
    s, chord = strips[on], lattice.chord[strips[on]]
    out = np.zeros((umap.n, 3))
    out[on] = image_velocity(lattice.chord_dir[s], lattice.normal[s], ground.normal,
                             0.5 * chord * _llt_weissinger_mask(lattice)[s], heights[on] * chord, np)
    return out


def remove_polar_images(
    tensors: list[np.ndarray], lattice: VortexLattice, umap: UnknownMap, grounds: list[GroundPlane | None],
) -> list[np.ndarray]:
    """Remove the image velocity of the section polars from the tensors of :func:`llt_velocity_tensors`.

    The change is in place, on the diagonal (:func:`polar_image_velocity`).
    Only the nonlinear lifting line uses such tensors.
    """
    for tensor, ground in zip(tensors, grounds):
        images = polar_image_velocity(lattice, umap, ground)
        if images is not None:
            i = np.arange(umap.n)
            tensor[i, i] -= images
    return tensors


def _llt_force_velocity(lattice, umap, wd, ground, g):
    """Induced velocity [m/s] at the physical bound vortices for circulation g [m^2/s]."""
    up = umap.unknown_panels
    src = build_sources(lattice, wd, umap, ground)
    v = induced_velocity(lattice.cp[up], src, g, panel_targets(lattice, up))
    return _panel_velocity(lattice, umap, v)


def _llt_force_velocity_batch(lattice, umap, wake_dirs, grounds, g):
    """Evaluate the force velocities [m/s] at the physical quarter chord."""
    if all(ground is None for ground in grounds):
        up = umap.unknown_panels
        src = build_sources(lattice, wake_dirs[0], umap)
        v = _induced_uniform_batch(lattice.cp[up], src, wake_dirs, g, panel_targets(lattice, up))
        if v is not None:
            return _panel_velocity_batch(lattice, umap, v)
    return [_llt_force_velocity(lattice, umap, wd, ground, gamma)
            for wd, ground, gamma in zip(wake_dirs, grounds, g)]


def assemble_llt_linear(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None = None,
    use_symmetry: bool = True,
    wake_dir: np.ndarray | None = None,
    ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, UnknownMap]:
    """Return the system ``M G = r`` of the linear lifting line, and its unknown map.

    ``[2 / (a0_i c_i)] G_i - sum_j (v_ij . z_i) G_j = U_i . z_i``, with the
    zero-lift direction ``z_i = n_i - alpha_L0_i a_s,i``
    (:func:`ventorum.aero.section_speed.zero_lift_direction`). ``U_i`` is the
    free stream. With body rates it is the local onset of the strip (see
    :func:`llt_onset`). The structure is that of Phillips and Snyder (2000);
    the section lift uses the local velocity on both sides. In ground effect,
    a section polar of a ground height gives ``a0_i`` and ``alpha_L0_i``
    without its image (:func:`_llt_ground_strip_data`).
    """
    M, rhs, umap, _ = _assemble_llt_linear(lattice, condition, ground, use_symmetry, wake_dir, ref_point,
                                           without_images=True)
    return M, rhs, umap


def llt_onset(
    lattice: VortexLattice,
    umap: UnknownMap,
    condition: FlightCondition,
    ref_point: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return the local lifting-line onset with body rates and tail wash [m/s].

    The onset of strip i is ``V_inf d - Omega x (x_i - x_ref)`` at the
    three-quarter-chord point ``x_i`` of the strip, at the span fraction of
    the control point (the point where the boundary condition of the strip
    applies). The loads (``ventorum.aero.loads``) take the geometric angle
    of the output at the three-quarter chord of the strip mid-point
    instead: that is a strip quantity for every lattice, also the vortex
    lattice, whose control points are not on the quarter-chord line. The
    two points differ only in the span position inside the strip.
    Thin-airfoil theory gives, for a normal velocity that
    changes linearly along the chord, the section lift of its value at the
    three-quarter chord. A pitch rate then gives the section lift of the
    equal change of the angle of attack (Katz and Plotkin 2001, the
    lumped-vortex element).

    Parameters
    ----------
    lattice : VortexLattice
        Lifting-line lattice.
    umap : UnknownMap
        Unknown map.
    condition : FlightCondition
        Flight condition with the body rates [rad/s].
    ref_point : numpy.ndarray or None, optional
        Centre of the rotation [m] (the moment reference point). None is the origin.

    Returns
    -------
    numpy.ndarray or None
        Onset velocity [m/s], shape (n_unknowns, 3), or None for uniform flow.
    """
    key = ("llt_three_quarter_points", umap.symmetric)
    pts = lattice.geom_cache.get(key)
    if pts is None:
        s = lattice.panel_strip[umap.unknown_panels]
        pts = lattice.cp[umap.unknown_panels] + 0.5 * lattice.chord[s][:, None] * lattice.chord_dir[s]
        pts.setflags(write=False)
        lattice.geom_cache[key] = pts
    w_rot = rotation_velocity(condition, pts, ref_point)
    model = lattice.geom_cache.get("body_model")
    if model is not None and model.tail.any():
        wash = model.wash(pts, lattice.panel_strip[umap.unknown_panels], condition, ref_point)
        w_rot = wash if w_rot is None else w_rot + wash
    if w_rot is None:
        return None
    return condition.V_inf * freestream_direction(condition.alpha, condition.beta)[None, :] + w_rot


def _linear_llt_terms(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap, ref_point: np.ndarray | None,
    ground: GroundPlane | None = None, onset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the terms of the linear section relation of a lifting line.

    ``2 G_i / (a0_i c_i) = W_i . (n_i - alpha_L0_i a_s,i)`` with ``W_i = U_i +
    sum_j v_ij G_j`` (:func:`ventorum.aero.section_speed.zero_lift_direction`).
    The linear lifting line solves this system. The nonlinear lifting line
    starts from its solution.

    With *ground*, the section polars of a ground height give their line
    without their image (:func:`_llt_ground_strip_data`). The start of the
    nonlinear lifting line and the viscous coupling do not give *ground*: they
    remove the image of a polar in another way.

    Returns
    -------
    direction : numpy.ndarray
        ``n_i - alpha_L0_i a_s,i`` [-], shape (n, 3).
    diagonal : numpy.ndarray
        ``2 / (a0_i c_i)`` [1/m], shape (n,).
    rhs : numpy.ndarray
        Onset ``U_i`` along the direction [m/s], shape (n,).
    """
    sd = _llt_strip_data(lattice, umap) if ground is None else _llt_ground_strip_data(lattice, umap)
    direction = sd["zero_lift"]
    rhs = _linear_llt_rhs(lattice, condition, umap, ref_point, direction, onset)
    return direction, 2.0 / (sd["a0"] * sd["chord"]), rhs


def _linear_llt_rhs(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap, ref_point: np.ndarray | None,
    direction: np.ndarray, onset: np.ndarray | None = None,
) -> np.ndarray:
    """Return the right-hand side of :func:`_linear_llt_terms` [m/s], the only term that depends on the case.

    *onset* is that of :func:`_llt_onset_rows`, when the caller has it.
    """
    if onset is None:
        onset = _llt_onset_rows(lattice, condition, umap, ref_point)
    return (onset * direction).sum(axis=1)


def _llt_onset_rows(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap, ref_point: np.ndarray | None,
) -> np.ndarray:
    """Return the onset [m/s] of :func:`llt_onset` as an array (n, 3), or (1, 3) for a uniform flow."""
    onset = llt_onset(lattice, umap, condition, ref_point)
    if onset is None:
        onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)[None, :]
    return onset


def _linear_section_speed(
    lattice: VortexLattice, umap: UnknownMap, ground: GroundPlane | None, g: np.ndarray,
    onset: np.ndarray, induced: np.ndarray,
) -> np.ndarray:
    """Return |W| [m/s] at the section point of every panel of a linear lifting-line solve.

    *induced* is the velocity (n, 3) [m/s] of the vortices at the section
    points of the unknowns, with the section self term, and *onset* that of
    :func:`_llt_onset_rows`. The image of a ground polar is removed here: the
    linear line holds it in its section line, not in the velocity tensor.
    """
    velocity = onset + induced
    images = polar_image_velocity(lattice, umap, ground)
    if images is not None:
        velocity = velocity - images * g[:, None]
    return np.linalg.norm(velocity, axis=1)[umap.panel_column]


def _speed_axes(direction: np.ndarray, dl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the length of the section-relation direction and an orthonormal basis (3 arrays (n, 3)).

    The first axis is along ``n - alpha_L0 a_s`` (*direction*), the second
    along the bound vortex *dl* [m] and the third normal to both.
    """
    length = np.linalg.norm(direction, axis=1)
    first = direction / length[:, None]
    span = dl - np.sum(dl * first, axis=1)[:, None] * first
    span = span / np.linalg.norm(span, axis=1)[:, None]
    return length, first, span, np.cross(first, span)


def _linear_system_in_place(Vt: np.ndarray, direction: np.ndarray, diagonal: np.ndarray,
                            dl: np.ndarray) -> np.ndarray:
    """Overwrite the section tensor *Vt* (n, n, 3) for the solve and the speed; return the matrix [1/m].

    ``Vt[:, :, 0]`` becomes the matrix of :func:`_linear_llt_matrix` (the
    returned view), ``Vt[:, :, 1]`` and ``Vt[:, :, 2]`` the velocity along
    the second and third axes of :func:`_speed_axes`. The rows are converted
    in blocks, and the dense solve copies the matrix, so no other array of
    n^2 values is alive at the peak of the solve.
    """
    _, _, span, third = _speed_axes(direction, dl)
    n = len(direction)
    step = max(1, int(_LLT_BLOCK_ROWS))
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        block = Vt[i0:i1]
        rows = (np.einsum("ijk,ik->ij", block, -direction[i0:i1]), np.einsum("ijk,ik->ij", block, span[i0:i1]),
                np.einsum("ijk,ik->ij", block, third[i0:i1]))
        for axis, values in enumerate(rows):
            block[:, :, axis] = values
    M = Vt[:, :, 0]
    i = np.arange(n)
    M[i, i] += diagonal
    return M


def _projected_section_speed(
    lattice: VortexLattice, umap: UnknownMap, ground: GroundPlane | None, g: np.ndarray, onset: np.ndarray,
    direction: np.ndarray, diagonal: np.ndarray, along_span: np.ndarray, along_third: np.ndarray,
) -> np.ndarray:
    """Return :func:`_linear_section_speed` from the velocity along the axes of :func:`_speed_axes`.

    The component of ``W`` along the direction of the section relation is
    that of the relation, ``W . (n - alpha_L0 a_s) = 2 G / (a0 c)``.
    *along_span* and *along_third* are the matrices (n, n) [1/m] of the
    velocity along the second and third axes.
    """
    length, first, span, third = _speed_axes(direction, _llt_strip_data(lattice, umap)["dl"])
    # One contiguous copy at a time (views of a tensor): the peak of the single solve does not grow, and a
    # single solve and a batch round in the same way.
    second, third_part = (np.einsum("ij,j->i", np.ascontiguousarray(matrix), g)
                          for matrix in (along_span, along_third))
    parts = [diagonal * g / length, np.sum(onset * span, axis=1) + second,
             np.sum(onset * third, axis=1) + third_part]
    images = polar_image_velocity(lattice, umap, ground)
    if images is not None:
        parts = [part - np.sum(images * axis, axis=1) * g for part, axis in zip(parts, (first, span, third))]
    return np.sqrt(parts[0] ** 2 + parts[1] ** 2 + parts[2] ** 2)[umap.panel_column]


def _linear_llt_matrix(Vt: np.ndarray, direction: np.ndarray, diagonal: np.ndarray) -> np.ndarray:
    """Return the matrix of the linear lifting line [1/m], shape (n, n), from the velocity tensor *Vt*.

    The other arguments are those of :func:`_linear_llt_terms`.
    """
    M = np.einsum("ijk,ik->ij", Vt, -direction)
    # The memory order of M follows that of Vt, so index the diagonal.
    i = np.arange(len(M))
    M[i, i] += diagonal
    return M


def linear_llt_system(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap, Vt: np.ndarray,
    ref_point: np.ndarray | None = None, ground: GroundPlane | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the matrix [1/m] and the right-hand side [m/s] of the linear lifting line.

    *Vt* is the velocity tensor per unknown of the case
    (:func:`llt_velocity_tensors`). *ref_point* [m] is the centre of the body
    rates (see :func:`llt_onset`), and *ground* the ground plane of the case
    (see :func:`_linear_llt_terms`).
    """
    direction, diagonal, rhs = _linear_llt_terms(lattice, condition, umap, ref_point, ground)
    return _linear_llt_matrix(Vt, direction, diagonal), rhs


def _assemble_llt_linear(lattice, condition, ground, use_symmetry, wake_dir, ref_point=None, *,
                         without_images=False, parts: dict | None = None):
    """Linear lifting-line system, and the velocity tensor per unknown when it was computed.

    Return a reusable force tensor only when the section points coincide
    with the bound vortices. In sweeps use the cached influence along the
    zero-lift direction.

    The linear solver sets *without_images*: in ground effect, a section polar
    of a ground height then gives its line without its image. The viscous
    coupling reads its polars in its own section relation, and this relation
    has the same line of the wing section as the system.

    With *parts* and a computed tensor, *parts* gets the onset of
    :func:`_llt_onset_rows`. A section tensor that is not the force tensor
    then gets the form of :func:`_linear_system_in_place`, and *parts* gets it
    as ``tensor``, with the ``direction`` and ``diagonal`` of the system.
    """
    wd = freestream_direction(condition.alpha, condition.beta) if wake_dir is None else np.asarray(wake_dir, dtype=float)
    umap = _unknown_map(lattice, condition, ground, use_symmetry)
    sd = _llt_strip_data(lattice, umap)
    i = np.arange(umap.n)
    src = build_sources(lattice, wd, umap, ground)
    P = sd["section"] if "section" in sd else lattice.cp[umap.unknown_panels]
    tg = panel_targets(lattice, umap.unknown_panels)
    cache = lattice.kernel_cache if ground is None else None
    if cache is None:
        Vt = velocity_tensor_unknowns(P, src, umap.n, tg)
        if "section" in sd:
            Vt[i, i] += sd["self"]
        onset = _llt_onset_rows(lattice, condition, umap, ref_point)
        direction, diagonal, rhs = _linear_llt_terms(lattice, condition, umap, ref_point,
                                                     ground if without_images else None, onset)
        if parts is not None:
            parts["onset"] = onset
            if "section" in sd:
                M = _linear_system_in_place(Vt, direction, diagonal, sd["dl"])
                parts.update(tensor=Vt, direction=direction, diagonal=diagonal)
                return M, rhs, umap, None
        M = _linear_llt_matrix(Vt, direction, diagonal)
        return M, rhs, umap, None if "section" in sd else Vt
    direction, diagonal, rhs = _linear_llt_terms(lattice, condition, umap, ref_point)
    M = -influence_matrix(P, direction, src, umap.n, tg, cache=cache, cache_key=("llt", umap.symmetric))
    if "section" in sd:
        M[i, i] -= np.sum(sd["self"] * direction, axis=1)
    M[i, i] += diagonal
    return M, rhs, umap, None


def solve_llt_linear(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None = None,
    use_symmetry: bool = True,
    wake_dir: np.ndarray | None = None,
    ref_point: np.ndarray | None = None,
    report_condition: bool = False,
) -> tuple[np.ndarray, SolveInfo]:
    """Solve the linear lifting line. Returns the circulation of every strip.

    *ref_point* [m] is the centre of the body rates (see :func:`llt_onset`).
    With *report_condition*, the solve uses :func:`lu_solve_with_condition`
    and ``SolveInfo.condition_number`` gets the 1-norm condition estimate;
    otherwise (default) the solve is ``numpy.linalg.solve``.
    """
    parts: dict = {}
    M, rhs, umap, Vt = _assemble_llt_linear(lattice, condition, ground, use_symmetry, wake_dir, ref_point,
                                            without_images=True, parts=parts)
    if report_condition:
        g, cond = lu_solve_with_condition(M, rhs)
        info = direct_solve_info(g, symmetric=umap.symmetric, condition_number=cond)
    else:
        g = np.linalg.solve(M, rhs)
        info = direct_solve_info(g, symmetric=umap.symmetric)
    if "tensor" in parts:
        del M   # a view of the tensor
        tensor = parts.pop("tensor")
        info.section_speed = _projected_section_speed(
            lattice, umap, ground, g, parts["onset"], parts["direction"], parts["diagonal"],
            tensor[:, :, 1], tensor[:, :, 2])
        del tensor
    if Vt is not None:
        induced = np.einsum("ijk,j->ik", Vt, g)
        info.v_control = _panel_velocity(lattice, umap, induced)
        if parts:
            info.section_speed = _linear_section_speed(lattice, umap, ground, g, parts["onset"], induced)
    elif "section" in _llt_strip_data(lattice, umap):
        wd = freestream_direction(condition.alpha, condition.beta) if wake_dir is None else np.asarray(wake_dir)
        info.v_control = _llt_force_velocity(lattice, umap, wd, ground, g)
    return g[umap.panel_column], info


# Largest velocity tensor of one kernel call in a batch [bytes]. The cases
# of a batch are split into groups below this size.
_BATCH_TENSOR_BYTES = 64 * 1024 ** 2


def llt_velocity_tensors(
    lattice: VortexLattice,
    umap: UnknownMap,
    wake_dirs: np.ndarray,
    grounds: list[GroundPlane | None],
) -> list[np.ndarray]:
    """Section velocity tensor per unknown of K lifting-line cases on the same lattice.

    The cases differ only in the wake direction and the ground plane (for
    example the angles of a sweep). Their source horseshoes are put into one
    set, and the unknowns of case ``k`` get the columns ``k * n + j``, so one
    kernel call gives all the tensors. Each column adds its own sources in the
    same order as a call for one case: the tensor of each case is the same,
    to the last bit, as a single evaluation at the same points. For a
    swept surface this includes the two-dimensional self correction at
    the three-quarter chord. Use the physical quarter chord for loads.

    Parameters
    ----------
    lattice : VortexLattice
        Lifting-line lattice.
    umap : UnknownMap
        Unknown map, the same for all cases.
    wake_dirs : (K, 3)
        Unit wake direction of each case.
    grounds : list of GroundPlane or None
        Ground plane of each case (K items, None for free air).

    Returns
    -------
    list of numpy.ndarray
        For each case, the velocity at the control points per unit
        circulation of each unknown [m/s per m^2/s], shape ``(n, n, 3)``
        with ``n = umap.n``. The arrays are views into the kernel output
        (each row is contiguous; the rows of one case are not adjacent).
    """
    sd = _llt_strip_data(lattice, umap)
    if "section" not in sd:
        return _llt_tensors_at(lattice, umap, wake_dirs, grounds, lattice.cp[umap.unknown_panels])
    tensors = _llt_tensors_at(lattice, umap, wake_dirs, grounds, sd["section"])
    i = np.arange(umap.n)
    for tensor in tensors:
        tensor[i, i] += sd["self"]
    return tensors


def _llt_tensors_at(lattice, umap, wake_dirs, grounds, P):
    """Evaluate the physical horseshoes of all cases at points P [m]."""
    wake_dirs = np.asarray(wake_dirs, dtype=float)
    K, n = wake_dirs.shape[0], umap.n
    tg = panel_targets(lattice, umap.unknown_panels)
    # Bytes per case: the tensor per source of the backends that fold after
    # the kernel (the fused kernels need less).
    n_src = lattice.n_panels * (2 if any(g is not None for g in grounds) else 1)
    per_case = max(1, n * n_src * 3 * 8)
    step = max(1, min(K, _BATCH_TENSOR_BYTES // per_case))
    out: list[np.ndarray] = []
    for k0 in range(0, K, step):
        k1 = min(K, k0 + step)
        src = _batch_sources(lattice, umap, wake_dirs[k0:k1], grounds[k0:k1])
        Vt = velocity_tensor_unknowns(P, src, (k1 - k0) * n, tg)   # (n, (k1 - k0) * n, 3)
        out.extend(Vt[:, j * n:(j + 1) * n] for j in range(k1 - k0))
    return out


# Number of target rows in one block of the blockwise lifting-line influence.
# One block of the velocity tensor has ``(rows, n, 3)`` float64 values, so
# ``24 * rows * n`` bytes: 2.9 MiB at 2,000 unknowns and 5.9 MiB at 4,000
# unknowns for 64 rows. This stays small against the Jacobian and its LU copy
# (16 bytes per unknown squared).
_LLT_BLOCK_ROWS = 64
# Number of trial vectors of the line search in one blockwise pass. A short
# batch stops near the accepted trial without a second kernel pass for every
# rejected damping factor.
_LLT_TRIAL_BATCH = 4


class _LLTInfluenceBlocks:
    """Velocity-tensor rows of one lifting-line case, evaluated block by block.

    The full ``(n, n, 3)`` tensor of :func:`llt_velocity_tensors` is not
    stored. Each block holds the rows ``i0:i1`` as an array
    ``(i1 - i0, n, 3)``. The sources, the targets, the kernel and the section
    self correction are the ones of the full tensor, so every row has the
    same bits.

    Parameters
    ----------
    lattice : VortexLattice
        Lifting-line lattice.
    umap : UnknownMap
        Unknown map of the case.
    wake_dir : numpy.ndarray
        Unit wake direction [-], shape (3,).
    ground : GroundPlane or None
        Ground plane of the case.
    P : numpy.ndarray
        Evaluation points [m], shape (n, 3) (the control points or the
        section points).
    self_correction : numpy.ndarray or None
        Section self correction [1/m], shape (n, 3), added to the diagonal
        of the tensor, or None.
    """

    __slots__ = ("lattice", "umap", "P", "self_correction", "n", "targets", "sources")

    def __init__(self, lattice, umap, wake_dir, ground, P, self_correction):
        self.lattice = lattice
        self.umap = umap
        self.P = P
        self.self_correction = self_correction
        self.n = umap.n
        self.targets = panel_targets(lattice, umap.unknown_panels)
        self.sources = build_sources(lattice, np.asarray(wake_dir, dtype=float), umap, ground)

    def for_each(self, action) -> None:
        """Call ``action(i0, i1, block)`` for each row block in order.

        The block array is freed before the next kernel call, so only one
        block is alive at a time.
        """
        n = self.n
        step = max(1, int(_LLT_BLOCK_ROWS))
        for i0 in range(0, n, step):
            i1 = min(n, i0 + step)
            block = velocity_tensor_unknowns(self.P[i0:i1], self.sources, n, self.targets.rows(i0, i1))
            if self.self_correction is not None:
                block[np.arange(i1 - i0), np.arange(i0, i1)] += self.self_correction[i0:i1]
            action(i0, i1, block)
            del block

    def own_velocity(self, i: int) -> np.ndarray:
        """Return the velocity at strip *i* per unit circulation of the same strip [1/m], shape (3,)."""
        row = velocity_tensor_unknowns(self.P[i:i + 1], self.sources, self.n, self.targets.rows(i, i + 1))
        own = row[0, i]
        return own if self.self_correction is None else own + self.self_correction[i]


def _llt_velocity_blocks(
    lattice: VortexLattice,
    umap: UnknownMap,
    wake_dir: np.ndarray,
    ground: GroundPlane | None,
) -> _LLTInfluenceBlocks:
    """Return the blockwise velocity-tensor influence of one case of the nonlinear lifting line.

    The diagonal has the section self correction and leaves out the image
    velocity of the section polars (:func:`polar_image_velocity`).

    Parameters
    ----------
    lattice : VortexLattice
        Lifting-line lattice.
    umap : UnknownMap
        Unknown map of the case.
    wake_dir : numpy.ndarray
        Unit wake direction [-], shape (3,).
    ground : GroundPlane or None
        Ground plane of the case.

    Returns
    -------
    _LLTInfluenceBlocks
        The influence object that yields blocks of the velocity tensor [1/m].
    """
    sd = _llt_strip_data(lattice, umap)
    own, images = sd.get("self"), polar_image_velocity(lattice, umap, ground)
    if images is not None:
        own = -images if own is None else own - images
    points = sd["section"] if "section" in sd else lattice.cp[umap.unknown_panels]
    return _LLTInfluenceBlocks(lattice, umap, wake_dir, ground, points, own)


# Smallest number of unknowns for which the contractions of a batch run on
# several threads (numpy releases the GIL in einsum; below this size the
# thread overhead is larger than the gain).
_THREADED_MIN_UNKNOWNS = 64
_case_pool: ThreadPoolExecutor | None = None
_case_pool_lock = threading.Lock()


def _map_cases(fn, n_cases: int, n_unknowns: int) -> list:
    """Return ``[fn(k) for k in range(n_cases)]``, on the kernel threads for large systems.

    Each case is computed by one thread with the same operations as in a
    serial loop, so the results do not depend on the thread count.
    """
    from ventorum.utils.parallel import cpu_cores, kernel_threads

    threads = min(kernel_threads(), n_cases)
    if threads <= 1 or n_unknowns < _THREADED_MIN_UNKNOWNS:
        return [fn(k) for k in range(n_cases)]
    global _case_pool
    if _case_pool is None:
        with _case_pool_lock:
            if _case_pool is None:
                _case_pool = ThreadPoolExecutor(max_workers=cpu_cores(), thread_name_prefix="ventorum-case")
    blocks = [range(i, n_cases, threads) for i in range(threads)]
    parts = list(_case_pool.map(lambda ks: [fn(k) for k in ks], blocks))
    out: list = [None] * n_cases
    for ks, res in zip(blocks, parts):
        for k, r in zip(ks, res):
            out[k] = r
    return out


def _batch_sources(
    lattice: VortexLattice,
    umap: UnknownMap,
    wake_dirs: np.ndarray,
    grounds: list[GroundPlane | None],
) -> HorseshoeSet:
    """Return the source horseshoes of K cases in one set; case k maps to the unknowns ``k * n + j``.

    The horseshoes of each case are those of :func:`build_sources`, in the
    same order.
    """
    K, n = len(grounds), umap.n
    if K == 1:
        return build_sources(lattice, wake_dirs[0], umap, grounds[0])
    if any(g is not None for g in grounds):
        sets = []
        for k in range(K):
            hs = build_sources(lattice, wake_dirs[k], umap, grounds[k])
            hs.column = hs.column + k * n
            sets.append(hs)
        return _stack_sources(sets)
    # Free air: the cases differ only in the wake direction.
    base = build_sources(lattice, wake_dirs[0], umap, None)
    n_p = base.n
    return HorseshoeSet(
        a=np.tile(base.a, (K, 1)),
        b=np.tile(base.b, (K, 1)),
        a_te=np.tile(base.a_te, (K, 1)),
        b_te=np.tile(base.b_te, (K, 1)),
        wake_dir=np.repeat(np.asarray(wake_dirs, dtype=float), n_p, axis=0),
        rc=np.tile(base.rc, K),
        sign=np.tile(base.sign, K),
        column=(base.column[None, :] + n * np.arange(K)[:, None]).ravel(),
        group=None if base.group is None else np.tile(base.group, K),
        a_kink=None if base.a_kink is None else np.tile(base.a_kink, (K, 1)),
        b_kink=None if base.b_kink is None else np.tile(base.b_kink, (K, 1)),
        leg_next=None if base.leg_next is None else np.tile(base.leg_next, K),
    )


def _stack_sources(sets: list[HorseshoeSet]) -> HorseshoeSet:
    """Return one source set with the horseshoes of *sets*, in order."""
    return HorseshoeSet(
        a=np.concatenate([s.a for s in sets]),
        b=np.concatenate([s.b for s in sets]),
        a_te=np.concatenate([s.a_te for s in sets]),
        b_te=np.concatenate([s.b_te for s in sets]),
        wake_dir=np.concatenate([s.wake_dir for s in sets]),
        rc=np.concatenate([s.rc for s in sets]),
        sign=np.concatenate([s.sign for s in sets]),
        column=np.concatenate([s.column for s in sets]),
        group=None if any(s.group is None for s in sets) else np.concatenate([s.group for s in sets]),
        a_kink=None if not any(s.has_kinks for s in sets) else np.concatenate([s.kinks()[0] for s in sets]),
        b_kink=None if not any(s.has_kinks for s in sets) else np.concatenate([s.kinks()[1] for s in sets]),
        leg_next=None if not any(s.has_chains for s in sets) else np.concatenate([s.chain_flags() for s in sets]),
    )


# Largest dense-matrix work of one chunk of the lifting-line batch [bytes]:
# the shared default cap of ventorum.utils.memory (see _llt_batch_case_bytes).
_LLT_BATCH_BYTES = memory.DEFAULT_BATCH_BYTES


def _llt_batch_case_bytes(n: int) -> int:
    """Return the bytes of one case of the lifting-line batch with *n* unknowns.

    One case holds its velocity tensor ``(n, n, 3)`` [24 bytes per unknown
    squared], its system matrix [8], the workspace of the dense solve of
    that matrix [8], and, at the peak, the temporary of the influence matrix
    and the temporaries of the einsum and of the solve. The measured peak of
    one case is about 56 bytes per unknown squared, so the estimate is 56.
    """
    return 56 * int(n) * int(n)


def llt_batch_chunk_size(n_unknowns: int, n_cases: int) -> int:
    """Return the number of cases of one chunk of a lifting-line batch [-].

    The velocity tensors and the dense matrices of one chunk stay under the
    cap of the lifting-line batch (``_LLT_BATCH_BYTES``, or a smaller share of
    the available memory; see :mod:`ventorum.utils.memory`). The linear batch
    and the nonlinear sweep use the same cap and the same per-case size, so
    the peak of either stays bounded by the cap plus the work of one case.

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of one case [-].
    n_cases : int
        Number of cases of the batch [-].

    Returns
    -------
    int
        Cases of one chunk, between 1 and *n_cases* (0 for no cases).
    """
    return memory.chunk_size(_llt_batch_case_bytes(n_unknowns), n_cases, default=_LLT_BATCH_BYTES)


def solve_llt_linear_batch(
    lattice: VortexLattice,
    conditions: list[FlightCondition],
    grounds: list[GroundPlane | None],
    use_symmetry: bool,
    wake_dirs: np.ndarray,
    ref_point: np.ndarray | None = None,
    report_condition: bool = False,
) -> list[tuple[np.ndarray, SolveInfo]] | None:
    """Solve the linear lifting line for K cases on the same lattice.

    One kernel call gives the velocity tensors of a chunk of cases
    (:func:`llt_velocity_tensors`) and one call of the dense solver solves
    the systems of the chunk. The chunk keeps the velocity tensors and the
    dense matrices below ``_LLT_BATCH_BYTES`` (see
    :func:`_llt_batch_case_bytes`). Each case gets the same result, to the
    last bit, as :func:`solve_llt_linear` (without a kernel cache) for that
    case, and as the unchunked batch.

    With *report_condition*, each system is solved by
    :func:`lu_solve_with_condition` (one matrix at a time) and the
    ``SolveInfo`` of each case gets the 1-norm condition estimate of its
    matrix.

    Returns
    -------
    list of (gamma, SolveInfo) or None
        Circulation of every panel [m^2/s] and the information of each
        case. None if the cases do not have the same unknown map (the
        caller then solves them one by one).
    """
    umaps = [_unknown_map(lattice, c, g, use_symmetry) for c, g in zip(conditions, grounds)]
    umap = umaps[0]
    if any(u is not umap for u in umaps):
        return None
    sd = _llt_strip_data(lattice, umap)
    K, n = len(conditions), umap.n
    memory.check_case_fits(_llt_batch_case_bytes(n), n, "lifting-line batch")

    rhs = np.empty((K, n))
    # The onset of each case, for the right-hand side and for the speed of the profile drag.
    onsets = [_llt_onset_rows(lattice, c, umap, ref_point) for c in conditions]
    # The direction and the diagonal do not depend on the case: one pair without a ground plane and one with it.
    lines: dict[bool, list[np.ndarray]] = {}
    for k, (c, ground) in enumerate(zip(conditions, grounds)):
        line = lines.get(ground is None)
        if line is None:
            *line, rhs[k] = _linear_llt_terms(lattice, c, umap, ref_point, ground, onsets[k])
            lines[ground is None] = line
        else:
            rhs[k] = _linear_llt_rhs(lattice, c, umap, ref_point, line[0], onsets[k])

    # The cases are solved in chunks: the velocity tensors and the dense
    # matrices of one chunk stay below _LLT_BATCH_BYTES. Each case does the
    # same operations in every chunk, so the results do not depend on it.
    step = llt_batch_chunk_size(n, K)
    conds: list[float | None] = [None] * K
    g = np.empty((K, n))
    v_panel = None if "section" in sd else np.empty((K, lattice.n_panels, 3))
    speeds: list = [None] * K
    for k0 in range(0, K, step):
        k1 = min(K, k0 + step)
        # A failed allocation gives the estimate and the memory, not a bare numpy error.
        with memory.allocation_guard("lifting-line batch", _llt_batch_case_bytes(n) * (k1 - k0)):
            Vts = llt_velocity_tensors(lattice, umap, wake_dirs[k0:k1], grounds[k0:k1])

            def system(j: int, Vts=Vts, k0=k0) -> np.ndarray:
                return np.einsum("ijk,ik->ij", Vts[j], -lines[grounds[k0 + j] is None][0])

            # The matrices of _linear_llt_matrix, with one addition of the diagonal for all cases.
            M = np.empty((k1 - k0, n, n))
            for j, Mj in enumerate(_map_cases(system, k1 - k0, n)):
                M[j] = Mj
            M.reshape(k1 - k0, n * n)[:, ::n + 1] += np.array([lines[plane is None][1] for plane in grounds[k0:k1]])
            if report_condition:
                for j in range(k1 - k0):
                    g[k0 + j], conds[k0 + j] = lu_solve_with_condition(M[j], rhs[k0 + j])
            else:
                g[k0:k1] = np.linalg.solve(M, rhs[k0:k1, :, None])[:, :, 0]
            if v_panel is not None:
                def contract(j: int, Vts=Vts, k0=k0) -> np.ndarray:
                    return np.einsum("ijk,j->ik", Vts[j], g[k0 + j])

                # Fill the panel velocity of each case now, so that the
                # contracted velocities of all cases are not alive at the peak.
                for j, v in enumerate(_map_cases(contract, k1 - k0, n)):
                    k = k0 + j
                    v_panel[k] = _panel_velocity(lattice, umap, v)
                    speeds[k] = _linear_section_speed(lattice, umap, grounds[k], g[k], onsets[k], v)
            else:
                # One case at a time, so that only one pair of extra matrices is alive.
                for j in range(k1 - k0):
                    k = k0 + j
                    direction, diagonal = lines[grounds[k] is None]
                    _, _, span, third = _speed_axes(direction, sd["dl"])
                    speeds[k] = _projected_section_speed(
                        lattice, umap, grounds[k], g[k], onsets[k], direction, diagonal,
                        np.einsum("ijk,ik->ij", Vts[j], span), np.einsum("ijk,ik->ij", Vts[j], third))
    if "section" in sd:
        v_panel = _llt_force_velocity_batch(lattice, umap, wake_dirs, grounds, g)
    out = []
    for k in range(K):
        info = direct_solve_info(g[k], symmetric=umap.symmetric, condition_number=conds[k])
        info.v_control = v_panel[k]
        info.section_speed = speeds[k]
        out.append((g[k][umap.panel_column], info))
    return out


def linear_llt_from_tensor(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap, Vt: np.ndarray,
    ref_point: np.ndarray | None = None,
) -> np.ndarray:
    """Return the linear start of the nonlinear lifting line from the velocity tensor *Vt*.

    The result is the circulation of the unknowns [m^2/s], shape (n,), for
    the linear form of the section relation (:func:`_linear_llt_terms`).
    *ref_point* [m] is the centre of the body rates (see :func:`llt_onset`).
    """
    return np.linalg.solve(*linear_llt_system(lattice, condition, umap, Vt, ref_point))


def _linear_llt_from_blocks(
    influence: _LLTInfluenceBlocks,
    lattice: VortexLattice,
    condition: FlightCondition,
    umap: UnknownMap,
    ref_point: np.ndarray | None = None,
) -> np.ndarray:
    """Return the linear start of the nonlinear lifting line from blockwise influence.

    The result is the same, to the last bit, as
    :func:`linear_llt_from_tensor` on the full velocity tensor. *ref_point* [m]
    is the centre of the body rates (see :func:`llt_onset`).

    Parameters
    ----------
    influence : _LLTInfluenceBlocks
        Blockwise velocity-tensor influence of the case.
    lattice : VortexLattice
        Lifting-line lattice.
    condition : FlightCondition
        Flight condition.
    umap : UnknownMap
        Unknown map of the case.
    ref_point : numpy.ndarray or None, optional
        Centre of the rotation [m] (the moment reference point). None is the
        origin.

    Returns
    -------
    numpy.ndarray
        Circulation of the unknowns [m^2/s], shape (n,).
    """
    return _solve_llt_blocks(influence, umap, *_linear_llt_terms(lattice, condition, umap, ref_point))


def _solve_llt_blocks(influence: _LLTInfluenceBlocks, umap: UnknownMap, direction: np.ndarray,
                      diagonal: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Return the circulation [m^2/s] of the system of :func:`_linear_llt_terms`, assembled block by block."""
    M = np.empty((umap.n, umap.n))

    def fill(i0: int, i1: int, block: np.ndarray) -> None:
        M[i0:i1] = np.einsum("ijk,ik->ij", block, -direction[i0:i1])

    influence.for_each(fill)
    M.reshape(-1)[::umap.n + 1] += diagonal
    return np.linalg.solve(M, rhs)


def _llt_rule_terms(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap, strips: np.ndarray,
    ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the terms of :func:`_linear_llt_terms` with the rule of the strips.

    A strip of *strips* (a mask of the unknowns) takes the chordwise speed of
    its onset in the relation: ``a_s' = 0`` and ``s' = U . a``
    (:func:`ventorum.aero.section_speed._onset_speed_relation`). The linear
    form is then ``2 G / (a0 c) = W . (n - alpha_L0 a_s') - alpha_L0 s'``.
    """
    _, diagonal, _ = _linear_llt_terms(lattice, condition, umap, ref_point)
    sd = _llt_strip_data(lattice, umap)
    onset = llt_onset(lattice, umap, condition, ref_point)
    if onset is None:
        onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)[None, :]
    axis, chord_onset = _onset_speed_relation(strips, onset, sd["chord_dir"], sd["axis"], np)
    direction = zero_lift_direction(sd["normal"], axis, sd["alpha_L0"])
    return direction, diagonal, (onset * direction).sum(axis=1) - sd["alpha_L0"] * chord_onset


def _llt_rule_start(
    lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap,
    Vt: np.ndarray | _LLTInfluenceBlocks, strips: np.ndarray, ref_point: np.ndarray | None = None,
) -> np.ndarray:
    """Return the linear start of the solves with the rule of *strips*, the circulation of the unknowns [m^2/s].

    It is the linear solution with the chordwise speed of the onset on the
    strips of the rule (:func:`_llt_rule_terms`). Without camber it is the
    linear solution. The start of the full relation can lie far from the
    solution of the rule, and Newton's method can then reach a state past the
    stall of the tip strips.
    """
    terms = _llt_rule_terms(lattice, condition, umap, strips, ref_point)
    if isinstance(Vt, _LLTInfluenceBlocks):
        return _solve_llt_blocks(Vt, umap, *terms)
    return np.linalg.solve(_linear_llt_matrix(Vt, terms[0], terms[1]), terms[2])


def llt_strip_groups(lattice: VortexLattice, umap: UnknownMap) -> list:
    """Return the strips of the unknowns grouped by airfoil (lattice-only, cached on the lattice)."""
    key = ("llt_strip_groups", umap.symmetric)
    groups = lattice.geom_cache.get(key)
    if groups is None:
        strips = _llt_strip_data(lattice, umap)["strip"]
        groups = group_strips_by_airfoil([lattice.airfoils[s] for s in strips])
        lattice.geom_cache[key] = groups
    return groups


def asymmetric_seed_sign(lattice: VortexLattice, umap: UnknownMap) -> np.ndarray:
    """Return the left-right sign of each unknown of *umap*: +1 at y >= 0, -1 at y < 0.

    The sign uses the y coordinate of the control point of each unknown
    panel (the quarter-chord midpoint of a lifting-line strip) [m]. It
    splits the unknown set at the plane y = 0, which is also the symmetry
    plane of a folded map. A point exactly at y = 0 gets +1.
    """
    return np.where(lattice.qc_mid[umap.unknown_panels, 1] >= 0.0, 1.0, -1.0)


def check_asymmetric_seed(asymmetric_seed: float) -> float:
    """Return *asymmetric_seed* as a float; raise ValueError if it is not finite and in [0, 1).

    Parameters
    ----------
    asymmetric_seed : float
        Relative size of the left-right part of a start state [-], or the
        absolute offset [deg] of the V1 start correction. Range [0, 1);
        0 means off.
    """
    try:
        seed = float(asymmetric_seed)
    except (TypeError, ValueError):
        raise ValueError(
            f"asymmetric_seed must be a finite number with 0 <= asymmetric_seed < 1, got {asymmetric_seed!r}."
        ) from None
    if not np.isfinite(seed) or seed < 0.0 or seed >= 1.0:
        raise ValueError(
            f"asymmetric_seed must be a finite number with 0 <= asymmetric_seed < 1, got {asymmetric_seed!r}."
        )
    return seed


# Largest part of the area of one surface that can take the onset speed in the
# nonlinear lifting line [-]. Above this limit no strip takes it: the change of
# the section relation is then too large. This limit is a code setting.
_ONSET_SPEED_AREA_LIMIT = 0.05
# Largest number of strip steps of the last solve (_own_circulation).
_STRIP_STEPS = 20
# Largest distance of a repaired state from the linear lifting line [-]
# (_llt_distance_from_linear). A state farther away is no solution. This limit
# is a code setting. Right states, also past the stall, reach at most about 1.05
# on the wings of the tests; states with a strip angle near 90 deg start at 1.9.
_LINEAR_LIFT_LIMIT = 1.5
# Smallest scale of that distance [-]: the lift coefficient of the largest
# chord at the free-stream speed. It keeps the distance finite near zero lift.
# This is a code setting.
_LINEAR_LIFT_SCALE_CL = 0.1


def _llt_distance_from_linear(lattice: VortexLattice, condition: FlightCondition, umap: UnknownMap,
                              g: np.ndarray, g_linear: np.ndarray) -> float:
    """Return the distance of the strip lift of *g* from that of the linear lifting line [-].

    The lift per unit span of a strip is about ``rho V G``, so the circulations
    *g* and *g_linear* [m^2/s] of the unknowns give the distance::

        max_i |G_i - G_lin,i| / max(max_i |G_lin,i|, V c_max Cl_0 / 2)

    with ``Cl_0`` the code setting ``_LINEAR_LIFT_SCALE_CL`` and ``c_max`` the
    largest chord. A state past the stall keeps a distance of about one or
    less: each strip has between no lift and about the lift of the linear line.
    """
    sd = _llt_strip_data(lattice, umap)
    scale = max(float(np.max(np.abs(g_linear))),
                0.5 * condition.V_inf * float(np.max(sd["chord"])) * _LINEAR_LIFT_SCALE_CL)
    return float(np.max(np.abs(g - g_linear))) / scale


def _llt_stalled_strips(lattice: VortexLattice, alpha: np.ndarray) -> np.ndarray:
    """Return the mask of the strips past the stall of their polar, shape (n_strips,), bool.

    *alpha* [rad] is the section angle of every strip. A strip is past its
    stall when its angle is beyond that of the largest or the smallest lift of
    its table (:func:`ventorum.core.trust.polar_limits`). A linear airfoil has
    no stall.
    """
    limits = polar_limits(lattice.airfoils)
    if limits is None:
        return np.zeros(lattice.n_strips, dtype=bool)
    # A strip without a stall has NaN limits: the comparisons are then False.
    return (alpha > limits["alpha_cl_max"]) | (alpha < limits["alpha_cl_min"])


def _llt_past_stall(lattice: VortexLattice, alpha: np.ndarray, strips: np.ndarray) -> bool:
    """Return True if a strip without the rule is past the stall of its polar (:func:`_llt_stalled_strips`).

    *alpha* [rad] is the section angle of every strip and *strips* are the
    strips of the rule (indices of the lattice).
    """
    past = _llt_stalled_strips(lattice, alpha)
    past[strips] = False
    return bool(past.any())


def _llt_tip_stall(lattice: VortexLattice, alpha: np.ndarray) -> bool:
    """Return True if some strips are past their stall and all of them are at the ends of their surface.

    *alpha* [rad] is the section angle of every strip. A strip is at an end
    when the strips between it and the nearer end of its surface have at most
    the area limit of the onset-speed rule (``_ONSET_SPEED_AREA_LIMIT``) of the
    area of the surface. The false states of tip strips are of this kind. A
    stall of the wing reaches farther from the ends.
    """
    past = _llt_stalled_strips(lattice, alpha)
    if not past.any():
        return False
    for surface in lattice.surfaces:
        # The strips of a surface are in order along its span.
        area = lattice.area[surface.strips]
        outboard = np.minimum(np.cumsum(area) - area, np.sum(area) - np.cumsum(area))
        if np.any(past[surface.strips] & (outboard > _ONSET_SPEED_AREA_LIMIT * np.sum(area))):
            return False
    return True


def _llt_onset_speed_strips(
    lattice: VortexLattice,
    condition: FlightCondition,
    umap: UnknownMap,
    Vt: np.ndarray | _LLTInfluenceBlocks,
    g: np.ndarray,
    ref_point: np.ndarray | None = None,
    known: np.ndarray | None = None,
    velocity: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return the strips that take the onset speed in the nonlinear lifting line.

    At a round wing tip, the outer trailing leg of the last strip leaves the
    wing upstream of the section point of this strip. The leg then passes
    over the section point at a distance of about one quarter of the strip
    width (cosine spacing). The sweep of the bound vortex turns its spanwise
    velocity into a negative chordwise speed, and the section relation has no
    solution
    (:func:`ventorum.aero.section_speed._onset_speed_strips`).

    *g* [m^2/s] is the circulation that gives the induced velocity of the test,
    shape (n_unknowns,). The first test takes the linear solution, so its strips
    depend on the case only, and not on the path of the iteration. The later
    tests take a state of a solve (``ventorum.solvers.nonlinear._rechecked``).
    *known* is the mask of an earlier test. The result holds its strips too.
    *velocity* [m/s], shape (n_unknowns, 3), is the local velocity (onset and
    induced velocity) of *g*, if the caller has it: *Vt* and *g* are then not
    used.

    Returns
    -------
    numpy.ndarray or None
        Mask of the unknowns, shape (n_unknowns,), bool. None when these
        strips have more than ``_ONSET_SPEED_AREA_LIMIT`` of the area of one
        surface.
    """
    sd = _llt_strip_data(lattice, umap)
    onset = llt_onset(lattice, umap, condition, ref_point)
    if onset is None:
        onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)[None, :]
    if velocity is None:
        if isinstance(Vt, _LLTInfluenceBlocks):
            induced = np.empty((umap.n, 3))

            def contract(i0: int, i1: int, block: np.ndarray) -> None:
                induced[i0:i1] = np.einsum("ijk,j->ik", block, g)

            Vt.for_each(contract)
        else:
            induced = np.einsum("ijk,j->ik", Vt, g)
        velocity = onset + induced
    mask = _onset_speed_strips(velocity, onset, sd["axis"])
    if known is not None:
        mask = mask | known
    return mask if _onset_speed_area_ok(lattice, umap, mask) else None


def _onset_speed_area_ok(lattice: VortexLattice, umap: UnknownMap, mask: np.ndarray) -> bool:
    """Return True when the strips of the mask *mask* of the unknowns are not more than the area limit.

    The limit ``_ONSET_SPEED_AREA_LIMIT`` applies to each surface of the lattice.
    """
    marked = np.zeros(lattice.n_strips, dtype=bool)
    marked[_unknown_strips(lattice, umap, mask)] = True
    for surface in lattice.surfaces:
        area = lattice.area[surface.strips]
        if np.sum(area[marked[surface.strips]]) > _ONSET_SPEED_AREA_LIMIT * np.sum(area):
            return False
    return True


def _unknown_strips(lattice: VortexLattice, umap: UnknownMap, mask: np.ndarray) -> np.ndarray:
    """Return the strips of the unknowns *mask*, with the mirror strips of a symmetric map, in ascending order."""
    strips = lattice.panel_strip[umap.unknown_panels][mask]
    return np.union1d(strips, lattice.strip_mirror[strips]) if umap.symmetric else np.sort(strips)


def _own_circulation(g: float, flow, own, chord: float, lift) -> float | None:
    """Return the solution of the equation of one strip that is nearest to *g*, or None [m^2/s].

    The circulation of the other strips does not change. The equation is
    ``2 x = c |W_s(x)| Cl(alpha_s(x))``. The normal speed and the chordwise
    speed are linear in the circulation *x* of the strip. *flow* holds them
    [m/s] at *g*, and *own* holds their derivatives [1/m]. *lift* gives the
    section lift coefficient for an array of angles [rad].

    The function samples the equation at section angles between -90 and 90 deg,
    and then divides the nearest interval with a change of the sign. A jump of
    the angle over 180 deg also changes the sign, but it is not a solution.

    To solve one equation for its own unknown is one step of the nonlinear
    Gauss-Seidel method (J. M. Ortega and W. C. Rheinboldt, "Monotone
    iterations for nonlinear equations with application to Gauss-Seidel
    methods", Technical Report TR-66-32, University of Maryland, 1966,
    section 7).
    """
    normal_speed, chord_speed = flow
    if own[0] == 0.0:
        return None

    def residual(x: np.ndarray) -> np.ndarray:
        n = normal_speed + own[0] * (x - g)
        s = chord_speed + own[1] * (x - g)
        return 2.0 * x - chord * np.hypot(n, s) * lift(np.arctan2(n, s))

    angles = np.radians(np.arange(-89.5, 90.0, 0.5))
    reach = max(abs(chord_speed), 1.0e-3 * abs(normal_speed))
    x = np.sort(g + (np.tan(angles) * reach - normal_speed) / own[0])
    r = residual(x)
    changes = np.flatnonzero((r[1:] > 0.0) != (r[:-1] > 0.0))
    for k in changes[np.argsort(np.minimum(np.abs(x[changes] - g), np.abs(x[changes + 1] - g)))]:
        ends, left = x[k:k + 2], r[k:k + 2]
        size = np.max(np.abs(left))
        for _ in range(5):
            part = np.linspace(ends[0], ends[1], 33)
            r_part = residual(part)
            inside = np.flatnonzero((r_part[1:] > 0.0) != (r_part[:-1] > 0.0))
            if inside.size == 0:
                break
            ends, left = part[inside[0]:inside[0] + 2], r_part[inside[0]:inside[0] + 2]
        # A continuous residual falls with the interval. A jump keeps its size.
        if np.max(np.abs(left)) <= 1.0e-3 * size:
            return 0.5 * float(ends[0] + ends[1])
    return None


def solve_llt_nonlinear(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None = None,
    use_symmetry: bool = True,
    max_iterations: int = 100,
    tolerance: float = 1.0e-8,
    gamma0: np.ndarray | None = None,
    wake_dir: np.ndarray | None = None,
    Vt: np.ndarray | _LLTInfluenceBlocks | None = None,
    ref_point: np.ndarray | None = None,
    asymmetric_seed: float = 0.0,
    low_memory: bool = False,
    _onset_strips: np.ndarray | None = None,
    _strip_steps: bool = True,
    _start_test: Callable[[np.ndarray], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, SolveInfo] | None:
    """Solve the nonlinear lifting line with section polars (Newton's method).

    The residual of strip i is (:mod:`ventorum.aero.section_speed`)::

        R_i = 2 G_i - c_i |W_s,i| Cl_i(alpha_i)

    with the local section velocity ``W_i = V_inf + sum_j v_ij G_j``, the
    angle ``alpha_i = atan2(W_i . n_i, W_i . a_s,i)`` and the speed
    ``|W_s,i|^2 = (W_i . n_i)^2 + (W_i . a_s,i)^2`` in the section plane. The
    axis ``a_s,i`` lies in the plane of the strip, normal to its bound vortex.
    The coupled system is that of Phillips and Snyder (2000). Their section
    lift uses the free-stream speed; here both sides of the Kutta-Joukowski
    law use the local speed.

    The convergence test uses ``max_i |R_i| / (V_inf c_i)``, the error in
    the section lift coefficient.

    *Vt* is the velocity tensor per unknown of this case, shape (n, n, 3),
    if the caller has it (from :func:`llt_velocity_tensors` and
    :func:`remove_polar_images`), or the
    blockwise influence of :func:`_llt_velocity_blocks`. If *Vt* is None,
    *low_memory* selects the influence: False (default) builds the full
    velocity tensor (the fast path); True builds the blockwise influence.
    The blockwise solve keeps no full velocity tensor: it evaluates the
    influence a block of target rows at a time.

    With body rates, ``V_inf`` becomes the local onset ``U_i`` of each strip
    (:func:`llt_onset`, rotation about *ref_point* [m]): ``W_i = U_i +
    sum_j v_ij G_j``, and the convergence test uses ``|U_i| c_i``.

    *asymmetric_seed* (dimensionless, default 0 = off) gives the start state
    a left-right difference: ``G_i <- G_i (1 + s sign(y_i))``, with ``s``
    the seed and ``sign(y_i)`` from :func:`asymmetric_seed_sign`. A
    non-zero seed turns the symmetry fold off (``use_symmetry`` is
    ignored), because a folded half system has no asymmetric state. The
    seed is not a physical asymmetry: it selects a branch when the
    equations have an asymmetric solution. The size of the seed is a code
    setting, not from a source.

    The private *_onset_strips* is the mask of :func:`_llt_onset_speed_strips`
    (None: all strips have the full relation). The strips of the mask take the
    chordwise speed of their onset
    (:func:`ventorum.aero.section_speed._onset_speed_relation`). With a mask,
    the private *_strip_steps* (default True) gives strip steps, which the last
    solve of a case uses: when no Newton step and no fixed-point step lowers
    the residual, the strip with the largest residual takes the solution of its
    own equation (:func:`_own_circulation`), and Newton's method goes on.
    Without this step, one strip at the maximum of its lift curve can stop the
    solve. When the private *_start_test* returns True for the local velocity
    [m/s] of the start state, shape (n_unknowns, 3), the solve does not iterate
    and returns None.

    Returns
    -------
    gamma_strip : numpy.ndarray
        Circulation of every strip [m^2/s], shape (n_strips,).
    alpha_eff : numpy.ndarray
        Section angle of attack ``alpha_i`` at the solution [rad], shape (n_strips,).
    info : SolveInfo
        Convergence information.
    """
    seed = check_asymmetric_seed(asymmetric_seed)
    if seed > 0.0:
        use_symmetry = False
    V = condition.V_inf
    d = freestream_direction(condition.alpha, condition.beta)
    wd = d if wake_dir is None else np.asarray(wake_dir, dtype=float)
    umap = _unknown_map(lattice, condition, ground, use_symmetry)
    sd = _llt_strip_data(lattice, umap)
    if Vt is None:
        if low_memory:
            Vt = _llt_velocity_blocks(lattice, umap, wd, ground)
        else:
            Vt, = remove_polar_images(llt_velocity_tensors(lattice, umap, wd[None, :], [ground]),
                                      lattice, umap, [ground])
    chord, n_vec, s_vec = sd["chord"], sd["normal"], sd["axis"]
    strips = sd["strip"]
    groups = llt_strip_groups(lattice, umap)

    # One airfoil on all strips (the usual case): no gather and scatter.
    single_af = groups[0][0] if len(groups) == 1 and groups[0][1].size == umap.n else None

    # Interpolation can give each strip a different linear airfoil.
    # Read the current coefficients once per solve. The lower bound on
    # the slope in the linear start does not apply to the Newton steps.
    slopes = None
    if single_af is None and all(type(af) is LinearAirfoil for af, _ in groups):
        slopes = np.empty(umap.n)
        zero_lift = np.empty(umap.n)
        for af, idx in groups:
            slopes[idx] = af.a0
            zero_lift[idx] = af.alpha_L0

    # The lifting line matches the strip circulation to the section lift.
    # A polar that also holds the circulation lift (Ventorum-2D) gives that
    # lift here, in free air and in ground effect, so that the circulation
    # is matched with circulation (as in the viscous coupling).
    def _circ(af) -> bool:
        return isinstance(af, TabulatedAirfoil) and af.has_circulation_lift

    def _cl(af, alpha):
        return np.asarray(af.Cl_circulation(alpha), dtype=float) if _circ(af) else section_cl(af, alpha)

    def _dcl(af, alpha):
        return (np.asarray(af.Cl_circulation_slope(alpha), dtype=float) if _circ(af)
                else section_cl_slope(af, alpha))

    def section_cl_all(alpha: np.ndarray) -> np.ndarray:
        if slopes is not None:
            return slopes * (alpha - zero_lift)
        if single_af is not None:
            return _cl(single_af, alpha)
        cl = np.empty_like(alpha)
        for af, idx in groups:
            cl[idx] = _cl(af, alpha[idx])
        return cl

    def cl_and_slope(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if slopes is not None:
            return section_cl_all(alpha), slopes
        if single_af is not None:
            return _cl(single_af, alpha), _dcl(single_af, alpha)
        cl = np.empty_like(alpha)
        dcl = np.empty_like(alpha)
        for af, idx in groups:
            cl[idx] = _cl(af, alpha[idx])
            dcl[idx] = _dcl(af, alpha[idx])
        return cl, dcl

    # The forces act on the quarter chord. The tensor of the section relation
    # gives their velocity only when both points and both velocities are equal.
    separate_force = "section" in sd or polar_image_velocity(lattice, umap, ground) is not None

    onset = llt_onset(lattice, umap, condition, ref_point)
    if onset is None:
        scale = V * chord
        Vinf_rows = V * d[None, :]
    else:
        Vinf_rows = onset
        scale = np.linalg.norm(onset, axis=1) * chord

    chord_onset = None
    if _onset_strips is not None and _onset_strips.any():
        s_vec, chord_onset = _onset_speed_relation(_onset_strips, Vinf_rows, sd["chord_dir"], s_vec, np)

    def strip_step(g: np.ndarray, R: np.ndarray, flow, own_velocity) -> np.ndarray | None:
        """Return *g* with the strip of the largest residual on the solution of its own equation, or None."""
        i = int(np.argmax(np.abs(R) / scale))
        own = own_velocity(i)
        airfoil = next(af for af, idx in groups if i in idx)
        x = _own_circulation(float(g[i]), (float(flow[0][i]), float(flow[1][i])),
                             (float(own @ n_vec[i]), float(own @ s_vec[i])), float(chord[i]),
                             lambda alpha: _cl(airfoil, alpha))
        if x is None:
            return None
        g = g.copy()
        g[i] = x
        return g

    strip_budget = 0 if _onset_strips is None or not _strip_steps else _STRIP_STEPS
    strip_steps = 0  # the steps that were taken

    if isinstance(Vt, _LLTInfluenceBlocks):
        influence = Vt
        n = umap.n
        uniform_vinf = Vinf_rows.shape[0] == 1

        def merit(r: np.ndarray) -> float:
            return 0.5 * float(np.sum((r / scale) ** 2))

        def dcl_all(alpha: np.ndarray) -> np.ndarray:
            if slopes is not None:
                return slopes
            if single_af is not None:
                return _dcl(single_af, alpha)
            dcl = np.empty_like(alpha)
            for af, idx in groups:
                dcl[idx] = _dcl(af, alpha[idx])
            return dcl

        def cl_and_slope_block(alpha_b: np.ndarray, i0: int, i1: int) -> tuple[np.ndarray, np.ndarray]:
            if slopes is not None:
                return slopes[i0:i1] * (alpha_b - zero_lift[i0:i1]), slopes[i0:i1]
            if single_af is not None:
                return _cl(single_af, alpha_b), _dcl(single_af, alpha_b)
            cl, dcl = np.empty_like(alpha_b), np.empty_like(alpha_b)
            for af, idx in groups:
                local = idx[(idx >= i0) & (idx < i1)] - i0
                if local.size:
                    cl[local], dcl[local] = _cl(af, alpha_b[local]), _dcl(af, alpha_b[local])
            return cl, dcl

        def jacobian_block(i0: int, i1: int, block: np.ndarray, flow_b, cl_b: np.ndarray,
                           dcl_b: np.ndarray) -> np.ndarray:
            # Jacobian dR_i/dG_j = 2 delta_ij - v_ij . t_i (see the full-tensor path).
            t = residual_direction(chord[i0:i1], flow_b, cl_b, dcl_b, n_vec[i0:i1], s_vec[i0:i1], np)
            J_b = np.einsum("ijk,ik->ij", block, -t)
            J_b[np.arange(i1 - i0), np.arange(i0, i1)] += 2.0
            return J_b

        def evaluate_blocks(g_list: list[np.ndarray], build_j_idx: int | None = None):
            states = []
            for _ in g_list:
                states.append([
                    None,                      # R [m^2/s], filled by complete_state
                    np.empty((n, 3)),          # W [m/s]
                    # W . n, W . a_s, |W_s| [m/s] and alpha_s [rad]
                    (np.empty(n), np.empty(n), np.empty(n), np.empty(n)),
                    None,                      # Cl, filled by complete_state
                    None,                      # dCl/dalpha [1/rad], computed when needed
                ])
            J = None if build_j_idx is None else np.empty((n, n))

            def action(i0: int, i1: int, block: np.ndarray) -> None:
                for t, g_vec in enumerate(g_list):
                    if uniform_vinf:
                        W_b = Vinf_rows + np.einsum("ijk,j->ik", block, g_vec)
                    else:
                        W_b = Vinf_rows[i0:i1] + np.einsum("ijk,j->ik", block, g_vec)
                    flow_b = section_flow(W_b, n_vec[i0:i1], s_vec[i0:i1], np,
                                          None if chord_onset is None else chord_onset[i0:i1])
                    state = states[t]
                    state[1][i0:i1] = W_b
                    for full, part in zip(state[2], flow_b):
                        full[i0:i1] = part
                    if t == build_j_idx:
                        J[i0:i1] = jacobian_block(i0, i1, block, flow_b, *cl_and_slope_block(flow_b[3], i0, i1))

            influence.for_each(action)
            return states, J

        def complete_state(state: list, g_vec: np.ndarray):
            # The section Cl is evaluated on the full vector, as in the
            # full-tensor path, so the interpolated polars get the same bits
            # and one call per state.
            flow = state[2]
            state[3] = section_cl_all(flow[3])
            state[0] = section_residual(g_vec, chord, flow[2], state[3])
            return state

        def select_trial(candidates: list, f0: float):
            # Evaluate the trial vectors in order, in short batches so that the
            # block kernel runs once per batch. Stop at the first accepted one.
            for c0 in range(0, len(candidates), _LLT_TRIAL_BATCH):
                part = candidates[c0:c0 + _LLT_TRIAL_BATCH]
                raw_states = evaluate_blocks([item[2] for item in part])[0]
                for (kind, factor, vec), out in zip(part, raw_states):
                    complete_state(out, vec)
                    if kind == "lambda":
                        accepted = merit(out[0]) <= (1.0 - 1.0e-4 * factor) * f0
                    else:
                        accepted = merit(out[0]) < f0
                    if accepted:
                        return out, vec
            return None, None

        if gamma0 is None:
            g = _linear_llt_from_blocks(influence, lattice, condition, umap, ref_point)
        else:
            g = np.asarray(gamma0, dtype=float)[umap.unknown_panels].copy()
        if seed > 0.0:
            g = g * (1.0 + seed * asymmetric_seed_sign(lattice, umap))

        history: list[float] = []
        states, J = evaluate_blocks([g], build_j_idx=0)
        complete_state(states[0], g)
        R, W, flow, cl, dcl = states[0]
        if _start_test is not None and _start_test(W):
            return None
        res = float(np.max(np.abs(R) / scale))
        history.append(res)
        converged = res < tolerance
        it = 0
        while not converged and it < max_iterations:
            it += 1
            f0 = merit(R)
            if it > 1:
                if dcl is None:
                    dcl = dcl_all(flow[3])
                J = np.empty((n, n))

                def build_j(i0: int, i1: int, block: np.ndarray, J=J, flow=flow, cl=cl, dcl=dcl) -> None:
                    J[i0:i1] = jacobian_block(i0, i1, block, tuple(x[i0:i1] for x in flow), cl[i0:i1], dcl[i0:i1])

                influence.for_each(build_j)
            try:
                step = -np.linalg.solve(J, R)
            except np.linalg.LinAlgError:
                step = None
            J = None
            accepted = False
            if step is not None:
                # Backtracking line search with a sufficient-decrease test.
                trial_g = g + 1.0 * step
                out = complete_state(evaluate_blocks([trial_g])[0][0], trial_g)
                if merit(out[0]) <= (1.0 - 1.0e-4 * 1.0) * f0:
                    g = trial_g
                    R, W, flow, cl, dcl = out
                    accepted = True
                else:
                    lambdas = []
                    lam = 0.5
                    while lam >= 1.0 / 1024.0:
                        lambdas.append(lam)
                        lam *= 0.5
                    delta_fp = 0.5 * chord * flow[2] * cl - g
                    omegas = (0.5, 0.25, 0.1, 0.05, 0.02)
                    candidates = ([("lambda", l, g + l * step) for l in lambdas]
                                  + [("omega", om, g + om * delta_fp) for om in omegas])
                    out, vec = select_trial(candidates, f0)
                    if out is not None:
                        g = vec
                        R, W, flow, cl, dcl = out
                        accepted = True
            else:
                delta_fp = 0.5 * chord * flow[2] * cl - g
                omegas = (0.5, 0.25, 0.1, 0.05, 0.02)
                candidates = [("omega", om, g + om * delta_fp) for om in omegas]
                out, vec = select_trial(candidates, f0)
                if out is not None:
                    g = vec
                    R, W, flow, cl, dcl = out
                    accepted = True
            if not accepted and strip_steps < strip_budget:
                vec = strip_step(g, R, flow, influence.own_velocity)
                if vec is not None:
                    g = vec
                    R, W, flow, cl, dcl = complete_state(evaluate_blocks([g])[0][0], g)
                    strip_steps += 1
                    accepted = True
            if not accepted:
                # No step lowers the residual. The state did not change, so a new
                # iteration repeats the same steps: stop (the caller can restart
                # from another first guess).
                break
            res = float(np.max(np.abs(R) / scale))
            history.append(res)
            converged = res < tolerance

        gamma_full = g[umap.panel_column]
        alpha_full = np.empty(lattice.n_strips)
        alpha_full[strips] = flow[3]
        if umap.symmetric:
            left = np.flatnonzero(~lattice.strip_is_right)
            alpha_full[left] = alpha_full[lattice.strip_mirror[left]]
        info = SolveInfo(converged=converged, iterations=it, residual_history=history, symmetric=umap.symmetric,
                         strip_steps=strip_steps, velocity=W)
        if _onset_strips is not None:
            info.onset_speed_strips = _unknown_strips(lattice, umap, _onset_strips)
        info.section_speed = np.linalg.norm(W, axis=1)[umap.panel_column]
        if separate_force:
            info.v_control = _llt_force_velocity(lattice, umap, wd, ground, g)
        else:
            info.v_control = _panel_velocity(lattice, umap, W - Vinf_rows)
        return gamma_full, alpha_full, info

    def evaluate(g: np.ndarray):
        W = Vinf_rows + np.einsum("ijk,j->ik", Vt, g)
        flow = section_flow(W, n_vec, s_vec, np, chord_onset)
        cl, dcl = cl_and_slope(flow[3])
        return section_residual(g, chord, flow[2], cl), W, flow, cl, dcl

    if gamma0 is None:
        # Linear start from the same velocity tensor (no second kernel pass).
        g = linear_llt_from_tensor(lattice, condition, umap, Vt, ref_point)
    else:
        g = np.asarray(gamma0, dtype=float)[umap.unknown_panels].copy()
    if seed > 0.0:
        # Relative left-right perturbation of the start state (see the docstring).
        g = g * (1.0 + seed * asymmetric_seed_sign(lattice, umap))

    history: list[float] = []
    R, W, flow, cl, dcl = evaluate(g)
    if _start_test is not None and _start_test(W):
        return None
    res = float(np.max(np.abs(R) / scale))
    history.append(res)
    converged = res < tolerance

    def merit(r: np.ndarray) -> float:
        return 0.5 * float(np.sum((r / scale) ** 2))

    it = 0
    while not converged and it < max_iterations:
        it += 1
        f0 = merit(R)
        # Jacobian dR_i/dG_j = 2 delta_ij - v_ij . t_i: the derivatives of the
        # local speed and of the local angle act on one vector per strip.
        J = np.einsum("ijk,ik->ij", Vt, -residual_direction(chord, flow, cl, dcl, n_vec, s_vec, np))
        J.reshape(-1)[::J.shape[0] + 1] += 2.0   # the diagonal (J is contiguous)
        try:
            step = -np.linalg.solve(J, R)
        except np.linalg.LinAlgError:
            step = None
        accepted = False
        if step is not None:
            # Backtracking line search with a sufficient-decrease test.
            lam = 1.0
            while lam >= 1.0 / 1024.0:
                out = evaluate(g + lam * step)
                if merit(out[0]) <= (1.0 - 1.0e-4 * lam) * f0:
                    g = g + lam * step
                    R, W, flow, cl, dcl = out
                    accepted = True
                    break
                lam *= 0.5
        if not accepted:
            # Past the maximum lift the Newton direction can fail (negative
            # section slope). Fall back to a damped fixed-point step towards
            # G = c |W_s| Cl / 2, with the largest damping that lowers the
            # residual.
            g_fp = 0.5 * chord * flow[2] * cl
            for omega in (0.5, 0.25, 0.1, 0.05, 0.02):
                out = evaluate(g + omega * (g_fp - g))
                if merit(out[0]) < f0:
                    g = g + omega * (g_fp - g)
                    R, W, flow, cl, dcl = out
                    accepted = True
                    break
        if not accepted and strip_steps < strip_budget:
            g_strip = strip_step(g, R, flow, lambda i: Vt[i, i])
            if g_strip is not None:
                g = g_strip
                R, W, flow, cl, dcl = evaluate(g)
                strip_steps += 1
                accepted = True
        if not accepted:
            # No step lowers the residual. The state did not change, so a new
            # iteration repeats the same steps: stop (the caller can restart
            # from another first guess).
            break
        res = float(np.max(np.abs(R) / scale))
        history.append(res)
        converged = res < tolerance

    gamma_full = g[umap.panel_column]
    alpha_full = np.empty(lattice.n_strips)
    alpha_full[strips] = flow[3]
    if umap.symmetric:
        left = np.flatnonzero(~lattice.strip_is_right)
        alpha_full[left] = alpha_full[lattice.strip_mirror[left]]
    info = SolveInfo(converged=converged, iterations=it, residual_history=history, symmetric=umap.symmetric,
                     strip_steps=strip_steps, velocity=W)
    if _onset_strips is not None:
        info.onset_speed_strips = _unknown_strips(lattice, umap, _onset_strips)
    info.section_speed = np.linalg.norm(W, axis=1)[umap.panel_column]
    if separate_force:
        info.v_control = _llt_force_velocity(lattice, umap, wd, ground, g)
    else:
        info.v_control = _panel_velocity(lattice, umap, W - Vinf_rows)
    return gamma_full, alpha_full, info
