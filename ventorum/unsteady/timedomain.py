# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Prescribed-wake time-domain vortex-ring lattice solver.

This module marches a :class:`ventorum.unsteady.rings.RingLattice` along a
prescribed six-axis rigid-body path with optional moving control surfaces in
incompressible flow, in free air or over a flat ground plane. The wake is
prescribed: at each time step a new row of vortex rings leaves the
instantaneous trailing-edge closure with the trailing-edge ring strength of
the previous step, and all shed rows move with the free stream without
induced-velocity deformation.

Formulation
-----------
1. **Frames and six-axis rigid-body motion.** Geometry axes are x aft, y right,
   z up. The mean flight path lies along ``V_0 = V_inf * d_0`` [m/s] (parallel
   to the ground when flat-ground effect is active). Translations
   ``(x, y, z)`` [m] displace ``ref_point`` along the mean-flight basis
   ``(e_x, e_y, e_z)``, where ``e_x = d_0`` is aft along the mean flight path,
   ``e_z`` is ``lift_direction(alpha)`` in free air or ``ground.normal`` in
   ground effect, and ``e_y = e_z x e_x`` points right. Rotations
   ``(roll, pitch, yaw)`` [rad] about ``ref_point`` follow the intrinsic 3-2-1
   sequence of flight mechanics (yaw, then pitch, then roll, each about the
   axis of the frame after the previous rotation) with AVL signs: ``roll > 0``
   right wing down, ``pitch > 0`` nose up, ``yaw > 0`` nose right. The body
   velocity of each point is ``v_trans + omega x (p - x_ref)``, with ``omega``
   computed from the Euler-angle rates of the same 3-2-1 sequence (Etkin and
   Reid 1996, chapter 4). The legacy ``z`` and ``theta`` keywords remain
   supported for heave and pitch.
2. **Moving control surfaces.** Optional time-varying control deflections
   ``controls`` [rad] rotate the nodes of the rings aft of the hinge line about
   each strip hinge axis by the deflection minus the built lattice deflection,
   using the hinge geometry and sealed join weights of
   :mod:`ventorum.geometry.lattice`. Bent side polylines that cross the hinge
   keep their hinge node. The surface velocity of flap points includes the
   hinge rotation rate ``omega_hinge x (p - H)``. The trailing-edge closure
   and the first shed wake row follow the moved flap trailing edge.
3. **Time step and wake shedding.** The default time step is
   ``dt = dx_TE / V_inf`` [s], where ``dx_TE`` [m] is the strip-width-weighted
   mean trailing-edge panel length (Katz and Plotkin 2001, chapter 13). A note
   is added when a user ``dt`` differs from ``dx_TE / V_inf`` by more than
   25 %. By default (``initial_wake="impulsive"``), the march starts
   impulsively from rest of the wake (zero wake rows at ``t = 0``; Katz and
   Plotkin 2001, section 13.11). With ``initial_wake="steady"``, ``N0 =
   ceil(L0 / dx_w)`` steady initial rows (default ``L0 = max(20 c_ref,
   5 b_ref)`` [m]) sit behind the mean pose (with the ``t = 0`` control
   deflections) at ``t = 0`` with the steady trailing-edge strengths of the
   combined bound-and-wake system. Each step ``n >= 1`` sheds one wake row
   behind every strip using the trailing-edge closure ``te_extension_fraction``
   and junction topology of :mod:`ventorum.unsteady.harmonic`. Its strength
   equals the trailing-edge bound ring strength of step ``n - 1`` (unsteady
   Kutta condition; Katz and Plotkin 2001, section 13.8).
4. **Linear system, moving controls and ground effect.** At each step, the
   impermeability condition at the moved collocation points determines the
   bound vortex-ring circulations.

   * Free air with rigid-body motion only (and stationary geometry in ground
     effect): the ``N x N`` bound influence matrix is invariant and
     LU-factorised once (``O(N^3)`` setup, ``O(N^2)`` back-substitution per
     step).
   * Moving control surfaces (free air or ground): only the ``M_c`` columns of
     the rings whose corners or side nodes move (flap rings and hinge-crossing
     rings) and the ``M_r`` rows of the moved flap collocation points are
     recomputed in the real bound influence matrix (``O(N (M_r + M_c))``
     kernel work per step where deflections change), followed by ``O(N^3)`` LU
     refactorisation.
   * Ground effect with wing or flap motion: the mirror images of the wing,
     deflected flap rings and wake follow the moved geometry, so the image
     bound influence matrix is recomputed (``O(N^2)`` kernel work) and the
     ``N x N`` system is refactorised (``O(N^3)``) at every step where pose or
     control deflections change.
5. **Unsteady loads.** At each step, aerodynamic loads combine:

   * Kutta-Joukowski loads on all bound spanwise segments and chordwise legs
     with the leg-force rules of :func:`ventorum.aero.loads.leg_force_rules`
     (rotated with the flap on flap legs) and the full local velocity (onset
     minus surface velocity plus induced velocity of bound rings, wake rings
     and ground images);
   * apparent-mass loads ``rho * (dGamma / dt) * area_vec`` over the physical
     surface area of each bound ring at the current step, using a second-order
     backward difference for ``dGamma / dt`` at steps ``n >= 2`` and a
     first-order backward difference at step ``n = 1`` (zero at ``n = 0``);
   * the trailing-edge boundary load correction of
     :mod:`ventorum.unsteady.harmonic`, ``Delta gamma_TE,s = f_TE,s *
     (Gamma_w1,s - Gamma_TE,s)`` with ``f_TE,s = dx_TE,s / (2 * (dx_TE,s +
     dx_w))`` applied at the moved physical trailing edge for ``n >= 1``;
   * the polar section moment on strips without geometric camber, using
     ``Cm0`` or ``Cm(alpha_eff)`` and the relative onset dynamic pressure
     at the quarter chord, as in the steady section loads.
   * With ``profile_drag=True``, the profile force along the relative
     onset and its moment about the moving reference point (Düssler
     and Palacios 2024, Li et al. 2022).

   Force coefficients ``(CL, CD, CY)`` are projected onto the mean wind axes
   and moment coefficients ``(Cl, Cm, Cn)`` are reported in the body axes of
   the mean state about the instantaneous reference point.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001, chapter 13 (unsteady vortex-ring lattice, wake
  shedding, impulsive start, unsteady Bernoulli loads and method of images).
* B. Etkin and L. D. Reid, "Dynamics of Flight: Stability and Control", 3rd
  ed., Wiley, 1996, chapter 4 (3-2-1 Euler rotation sequence and kinematic
  angular-velocity relation).
* S. Düssler and R. Palacios, AIAA Journal, 2024, doi:10.2514/1.J063174
  (section forces and moments in the unsteady vortex-lattice method).
* A. Li, M. Gaunaa, G. R. Pirrung, A. Meyer Forsting and S. González
  Horcas, Wind Energy Science, 2022, doi:10.5194/wes-7-1341-2022
  (quarter-chord direction of drag).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import linalg as sl

from ventorum.aero import vortex_ring_numba as _ring_nb
from ventorum.aero.loads import group_strips_by_airfoil, leg_force_rules, leg_segments, leg_strength
from ventorum.aero.section_couple import couple_axis_parts, couple_geometry, section_plane_couple
from ventorum.aero.system import (
    GroundPlane,
    freestream_direction,
    lift_direction,
    side_direction,
)
from ventorum.aero.vortex import chain_ends, chain_position
from ventorum.aero.vortex_ring import (
    _PreparedRingCore,
    _ring_backend,
    _ring_velocity_sum,
    ring_normal_influence,
    ring_velocity,
)
from ventorum.core.datatypes import Aircraft, FlightCondition, LinearAirfoil
from ventorum.core.errors import InputError
from ventorum.core.trust import isa_speed_of_sound, _slit_error
from ventorum.geometry.controls import MAX_CONTROL_DEFLECTION_DEG
from ventorum.geometry.lattice import (
    CLAF_MAX,
    CLAF_MIN,
    _OpenSlit,
    VortexLattice,
    _chordwise_fractions,
    _joint_slits,
    section_cd,
    section_cm,
)
from ventorum.unsteady.harmonic import (
    NOTE_BODY_WAKE_LIMIT,
    NOTE_GPU_OUT_OF_MEMORY,
    _eval_pair_cores,
    _note_gpu_unavailable,
    _physical_ring_areas,
    _rings_to_horseshoe,
    _rot_y,
    _slice_rc_rows,
)
from ventorum.unsteady.rings import (
    RingLattice,
    _ring_pair_cores,
    _ring_slope_rows,
    _ring_system,
    _seal_core_paths,
    build_ring_lattice,
    ring_joint_legs,
    wake_start_points,
)
from ventorum.utils.vec import cross3

# Chunk sizes for bounded temporary memory in wake and load kernel calls.
_WAKE_ROW_CHUNK = 32
_LOAD_POINT_CHUNK = 256
#: Leading-edge pressure lag in semichord times for NACA 0012.
#: J. G. Leishman and T. S. Beddoes (1989), J. American Helicopter Society 34(3).
_PRESSURE_LAG_TP = 1.7
# Logical core-array budget [B] for the wake rows of one fused GPU sum.
# Keep the launch partitions fixed when the kernels read compact strip cores.
_FUSED_RC_BYTES = 64 * 1024 * 1024
# Memory cap [B] for caching reusable velocity influence tensors.
_MAX_CACHE_BYTES = 64 * 1024 * 1024
# Memory cap [B] for the persistent wake buffers on one device.
_MAX_WAKE_BYTES = 1024 * 1024 * 1024
# Allowed rigid-body motion axes in the ``motion`` mapping.
_MOTION_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
# Allowed start modes of the initial wake.
_INITIAL_WAKE_OPTIONS = ("impulsive", "steady")


def _validate_profile_drag(profile_drag: bool) -> None:
    """Require a boolean before the steady solve or the ring march."""
    if not isinstance(profile_drag, (bool, np.bool_)):
        raise InputError(f"profile_drag must be a boolean, got {profile_drag!r}.")


def _validate_initial_wake_args(
    initial_wake: Any,
    initial_wake_length: Any,
) -> tuple[str, float | None]:
    """Validate *initial_wake* and *initial_wake_length* [m] without requiring mesh lengths."""
    if not isinstance(initial_wake, str) or initial_wake not in _INITIAL_WAKE_OPTIONS:
        raise InputError(
            f"initial_wake must be one of {_INITIAL_WAKE_OPTIONS}, got {initial_wake!r}."
        )
    if initial_wake == "impulsive":
        if initial_wake_length is not None:
            raise InputError(
                "initial_wake_length is allowed only with initial_wake='steady'."
            )
        return "impulsive", None
    if initial_wake_length is None:
        return "steady", None
    if isinstance(initial_wake_length, (bool, str, bytes)) or not isinstance(
        initial_wake_length, (int, float, np.integer, np.floating)
    ):
        raise InputError(
            f"initial_wake_length must be a positive finite number [m], got {initial_wake_length!r}."
        )
    length_val = float(initial_wake_length)
    if not math.isfinite(length_val) or length_val <= 0.0:
        raise InputError(
            f"initial_wake_length must be finite and > 0 [m], got {initial_wake_length!r}."
        )
    return "steady", length_val


def _resolve_initial_wake(
    initial_wake: Any,
    initial_wake_length: Any,
    *,
    c_ref: float,
    b_ref: float,
    dx_w: float,
) -> tuple[str, int, float | None]:
    """Return ``(mode, n_initial_wake, L0)`` for *initial_wake* and *initial_wake_length* [m]."""
    mode, length_val = _validate_initial_wake_args(initial_wake, initial_wake_length)
    if mode == "impulsive":
        return "impulsive", 0, None
    L0 = max(20.0 * float(c_ref), 5.0 * float(b_ref)) if length_val is None else length_val
    ratio = L0 / float(dx_w)
    if math.isfinite(ratio):
        n0 = max(1, int(math.ceil(ratio)))
    else:
        # Keep an integer row count for the memory refusal even when the
        # positive length ratio exceeds the floating-point range.
        length_num, length_den = float(L0).as_integer_ratio()
        dx_num, dx_den = float(dx_w).as_integer_ratio()
        numerator, denominator = length_num * dx_den, length_den * dx_num
        n0 = (numerator + denominator - 1) // denominator
    return "steady", n0, L0


def _check_wake_memory(n_rows: int, n_strips: int, dt: float, has_gust: bool) -> None:
    """Refuse persistent wake buffers above ``_MAX_WAKE_BYTES`` (1 GiB).

    Count both corner buffers, strengths and, with a gust, both node buffers.
    Use float64 bytes also for a float32 GPU run so a CPU fallback fits the
    same limit. *dt* is the time step [s]; row and strip counts are unitless.
    Influence caches have a separate limit.
    """
    count = n_rows * n_strips * (2 * 4 * 3 + 1)
    if has_gust:
        count += 2 * (n_rows + 1) * n_strips * 3
    size = count * 8
    if size > _MAX_WAKE_BYTES:
        raise InputError(
            f"dt = {dt:.6g} s requires {n_rows} wake rows and {size} bytes of wake buffers; "
            f"the memory limit is {_MAX_WAKE_BYTES} bytes (1 GiB). "
            "Increase dt or reduce initial_wake_length or the step count."
        )


#: Smallest bound ring count for which the automatic device runs a time march
#: on the GPU [-]. A GPU step has a fixed cost of about 15 to 20 ms (kernel
#: launches and host synchronisations), so a smaller lattice is faster on the
#: CPU at any step count. Measured on the 2026-11-26 gate machine; a tuned
#: entry of the machine profile may replace it later.
GPU_MIN_BOUND_RINGS = 256


def _select_time_device(
    n_steps: int,
    n_bound: int,
    n_strips: int,
    has_ground: bool,
) -> tuple[str, str, list[str]]:
    """Return ``(device, precision, fallback_notes)`` for the time-domain ring solver.

    With ``ventorum.gpu.set_device("auto")`` the march runs on the GPU (with the
    GPU precision of ``ventorum.gpu``) when it has at least
    :data:`GPU_MIN_BOUND_RINGS` bound rings, and on the CPU in float64 below.
    The step count, the strip count and the ground do not change the choice.
    """
    from ventorum import gpu
    from ventorum.utils.parallel import _local as _par_local

    setting = gpu.get_device()
    if setting == "cpu":
        return "cpu", "float64", []
    if setting == "auto" and getattr(_par_local, "worker_threads", None) is not None:
        return "cpu", "float64", []
    if setting == "gpu":
        if gpu.available() and gpu.has_kernels("ring"):
            return "gpu", gpu.get_precision(), []
        reason = gpu.unavailable_reason() or gpu.kernels_reason("ring") or "no CUDA GPU is available."
        return "cpu", "float64", [_note_gpu_unavailable(reason)]
    # setting == "auto"
    if not gpu.available() or not gpu.has_kernels("ring"):
        return "cpu", "float64", []
    if n_bound >= GPU_MIN_BOUND_RINGS:
        return "gpu", gpu.get_precision(), []
    return "cpu", "float64", []


def _gpu_step_scoped(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run a stepper method that reads or writes the GPU state as one step.

    A release of the GPU data from another thread then waits until the
    method ends, so it never copies a half-written state.
    """
    import functools

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        state = getattr(self, "_gpu_state", None)
        if state is None:
            return method(self, *args, **kwargs)
        with state.step_scope():
            return method(self, *args, **kwargs)

    return wrapper


class _TimeDomainGPUState:
    """Registered container for CUDA arrays held by one :class:`_TimeDomainStepper`.

    The arrays hold the marching state (wake buffers, previous circulation),
    which exists only on the device. A release of all GPU data
    (``ventorum.gpu.release``, or the out-of-memory path of another solve)
    while the march runs must not lose that state. So a release copies the
    storages to the host and frees the device arrays; the next access to
    :attr:`tensors` uploads them again, with the same views, so the march
    continues with the same values. A release during a step (from a gust or
    control callable, or from another thread) waits until the step ends.
    The stepper frees the arrays at its end with ``release_gpu(force=True)``.
    """

    def __init__(self, precision: str) -> None:
        import threading

        from ventorum.gpu import ring_kernels as RK

        self.precision = precision
        self._tensors: dict[str, Any] = {}
        self._host: dict[str, Any] | None = None
        self._host_storages: dict[int, Any] = {}
        self._lock = threading.RLock()
        self._depth = 0
        self._pending = False
        RK.register_device_holder(self)

    @property
    def tensors(self) -> dict[str, Any]:
        """Return the device arrays; upload them again after a release."""
        with self._lock:
            if self._host is not None:
                self._upload_from_host()
            return self._tensors

    def device_bytes(self) -> int:
        """Return total CUDA storage bytes held by this state [B]."""
        from ventorum.gpu import memory as gpu_memory

        return gpu_memory._tensor_bytes(self._tensors, set())

    def step_scope(self):
        """Return a context manager that marks one march step as running."""
        import contextlib

        @contextlib.contextmanager
        def _scope():
            with self._lock:
                self._depth += 1
            try:
                yield
            finally:
                with self._lock:
                    self._depth -= 1
                    if self._depth == 0 and self._pending:
                        self._pending = False
                        self._move_to_host()

        return _scope()

    def _move_to_host(self) -> int:
        """Copy the storages to the host, drop the device arrays and return freed bytes [B]."""
        import torch

        from ventorum.gpu import ring_kernels as RK

        freed = self.device_bytes()
        storages: dict[int, Any] = {}

        def to_host(val: Any) -> Any:
            if isinstance(val, torch.Tensor) and val.is_cuda:
                st = val.untyped_storage()
                ptr = int(st.data_ptr())
                if ptr not in storages:
                    storages[ptr] = st.cpu()
                return ("tensor", ptr, val.dtype, int(val.storage_offset()), tuple(val.shape), tuple(val.stride()))
            if isinstance(val, (list, tuple)):
                return ("list" if isinstance(val, list) else "tuple", [to_host(v) for v in val])
            return ("value", val)

        self._host = {key: to_host(val) for key, val in self._tensors.items()}
        self._host_storages = storages
        self._tensors = {}
        # No device data are left: a byte count must not upload them again.
        RK.unregister_device_holder(self)
        return freed

    def _upload_from_host(self) -> None:
        """Upload the host copies again and register the holder again."""
        import torch

        from ventorum.gpu import engine
        from ventorum.gpu import ring_kernels as RK

        dev = engine._dev()
        dev_storages = {ptr: st.to(device=dev) for ptr, st in self._host_storages.items()}

        def from_host(meta: Any) -> Any:
            kind = meta[0]
            if kind == "tensor":
                _, ptr, dtype, offset, shape, stride = meta
                return torch.empty((0,), dtype=dtype, device=dev).set_(dev_storages[ptr], offset, shape, stride)
            if kind == "list":
                return [from_host(m) for m in meta[1]]
            if kind == "tuple":
                return tuple(from_host(m) for m in meta[1])
            return meta[1]

        assert self._host is not None
        self._tensors = {key: from_host(meta) for key, meta in self._host.items()}
        self._host = None
        self._host_storages = {}
        RK.register_device_holder(self)

    def release_gpu(self, *, force: bool = False) -> int:
        """Free the CUDA arrays and return the freed bytes [B].

        With *force* (the end of the march) the arrays and their host copies
        are dropped. Without it (a release of all GPU data from outside the
        march) the state moves to the host and comes back on the next use;
        during a step the move waits until the step ends and this returns 0.
        """
        with self._lock:
            if force:
                freed = self.device_bytes()
                self._tensors.clear()
                self._host = None
                self._host_storages = {}
                return freed
            if self._host is not None:
                return 0
            if self._depth > 0:
                from ventorum.gpu import ring_kernels as RK

                self._pending = True
                RK.register_device_holder(self)
                return 0
            return self._move_to_host()


def _to_gpu_rc(rc: np.ndarray | float) -> Any:
    """Upload array core radius *rc* [m] to CUDA float64; keep scalars as float."""
    if np.ndim(rc) == 0:
        return float(rc)
    from ventorum.gpu import engine

    return engine._f64(rc)


def _slice_rc_rows_gpu(rc_g: Any, i0: int, i1: int) -> Any:
    """Slice 2-D CUDA core-radius tensor *rc_g* [m] along the row axis."""
    if not isinstance(rc_g, float) and getattr(rc_g, "ndim", 0) == 2:
        return rc_g[i0:i1]
    return rc_g


def _tile_wake_rc_gpu(rc_g: Any, n_chunk: int) -> Any:
    """Keep CUDA wake radii [m] by strip for repeated complete wake rows."""
    if isinstance(rc_g, float):
        return rc_g
    from ventorum.gpu.ring_kernels import _StripCore

    return _StripCore(rc_g)


def _slice_rc_sub_gpu(rc_g: Any, rows_g: Any | None, cols_g: Any | None) -> Any:
    """Slice CUDA core-radius tensor *rc_g* [m] to *rows_g* and *cols_g*."""
    if isinstance(rc_g, float):
        return rc_g
    if rc_g.ndim == 1:
        return rc_g if cols_g is None else rc_g[cols_g]
    if rows_g is None and cols_g is None:
        return rc_g
    if rows_g is None:
        return rc_g[:, cols_g]
    if cols_g is None:
        return rc_g[rows_g, :]
    return rc_g[rows_g[:, None], cols_g[None, :]]


def _rotate_vecs_gpu(vec_g: Any, R_g: Any | None) -> Any:
    """Apply CUDA body-to-reference rotation matrix *R_g* to *vec_g*."""
    if R_g is None:
        return vec_g
    return vec_g @ R_g.T


def _move_wing_geometry_gpu(
    cp_b_g: Any,
    normal_bc_b_g: Any,
    corners_b_g: Any,
    te_left_b_g: Any,
    te_right_b_g: Any,
    side_nodes_b_g: Any | None,
    rp_g: Any,
    x_ref_g: Any,
    R_g: Any | None,
) -> tuple[Any, Any, Any, Any, Any, Any | None]:
    """Return moved CUDA tensors ``(cp, normal_bc, corners, te_left, te_right, side_nodes)``."""
    if R_g is None:
        shift = x_ref_g - rp_g
        cp_g = cp_b_g + shift[None, :]
        normal_bc_g = normal_bc_b_g
        corners_g = corners_b_g + shift[None, None, :]
        te_left_g = te_left_b_g + shift[None, :]
        te_right_g = te_right_b_g + shift[None, :]
        side_nodes_g = None if side_nodes_b_g is None else side_nodes_b_g + shift[None, None, None, :]
        return cp_g, normal_bc_g, corners_g, te_left_g, te_right_g, side_nodes_g

    rt = R_g.T
    cp_g = x_ref_g[None, :] + (cp_b_g - rp_g[None, :]) @ rt
    normal_bc_g = normal_bc_b_g @ rt
    corners_g = x_ref_g[None, None, :] + (corners_b_g - rp_g[None, None, :]) @ rt
    te_left_g = x_ref_g[None, :] + (te_left_b_g - rp_g[None, :]) @ rt
    te_right_g = x_ref_g[None, :] + (te_right_b_g - rp_g[None, :]) @ rt
    side_nodes_g = (
        None
        if side_nodes_b_g is None
        else x_ref_g[None, None, None, :] + (side_nodes_b_g - rp_g[None, None, None, :]) @ rt
    )
    return cp_g, normal_bc_g, corners_g, te_left_g, te_right_g, side_nodes_g


def _strip_gather_index(strip_of: np.ndarray, n_strips: int) -> np.ndarray:
    """Return a padded gather index that sums values per strip in a fixed order.

    Parameters
    ----------
    strip_of : numpy.ndarray
        Strip index of each value, shape ``(n,)``.
    n_strips : int
        Number of strips.

    Returns
    -------
    numpy.ndarray
        Index array of shape ``(n_strips, max_count)``. Row ``s`` holds the
        positions of the values of strip ``s`` in ascending order. The
        padding entries point to position ``n``, which holds a zero (see
        :func:`_strip_sum_gpu`).
    """
    strip_of = np.asarray(strip_of, dtype=np.int64)
    n = strip_of.shape[0]
    counts = np.bincount(strip_of, minlength=n_strips)
    width = max(int(counts.max()) if counts.size else 0, 1)
    out = np.full((n_strips, width), n, dtype=np.int64)
    order = np.argsort(strip_of, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    col = np.arange(n) - np.repeat(starts, counts)
    out[strip_of[order], col] = order
    return out


def _strip_sum_gpu(values_g: Any, gather_g: Any) -> Any:
    """Sum CUDA values per strip in a fixed order (same result on every run).

    ``index_add_`` on a CUDA tensor adds with atomic operations, whose order
    changes from run to run, so the last bits of a strip sum change. A gather
    into a padded table and a row sum add in the same order every time.

    Parameters
    ----------
    values_g : torch.Tensor
        Values to sum, shape ``(n,)`` (for example strip lift [N]).
    gather_g : torch.Tensor
        Padded gather index from :func:`_strip_gather_index` on the same device.

    Returns
    -------
    torch.Tensor
        Sum per strip, shape ``(n_strips,)``, in the unit of *values_g*.
    """
    import torch

    padded = torch.cat([values_g, values_g.new_zeros(1)])
    return padded[gather_g].sum(dim=1)


def _rings_to_horseshoe_gpu(gamma_rings_g: Any, n_chord: int) -> Any:
    """Convert CUDA ring circulations [m^2/s] to horseshoe circulations [m^2/s]."""
    import torch

    g = gamma_rings_g.reshape(-1, int(n_chord))
    if n_chord <= 1:
        return gamma_rings_g.clone()
    out = torch.empty_like(g)
    out[:, 0] = g[:, 0]
    out[:, 1:] = g[:, 1:] - g[:, :-1]
    return out.reshape(-1)


def _update_bound_influence_blocks_gpu(
    A_bb_real_g: Any,
    c_m_g: Any,
    r_m_g: Any,
    c_f_g: Any,
    cp_b_g: Any,
    normal_bc_b_g: Any,
    corners_b_g: Any,
    side_nodes_b_g: Any | None,
    side_counts_g: Any | None,
    rc_ring_g: Any,
    *,
    precision: str,
) -> None:
    """Update only the moving rows and columns of CUDA *A_bb_real_g* [1/m] in place."""
    import torch

    from ventorum.gpu import ring_kernels as RK

    sn_cm = None if side_nodes_b_g is None else side_nodes_b_g[c_m_g]
    sc_cm = None if side_counts_g is None else side_counts_g[c_m_g]
    A_bb_real_g[:, c_m_g] = RK.ring_normal_influence_gpu(
        cp_b_g,
        normal_bc_b_g,
        corners_b_g[c_m_g],
        _slice_rc_sub_gpu(rc_ring_g, None, c_m_g),
        side_nodes=sn_cm,
        side_counts=sc_cm,
        ground=None,
        precision=precision,
        out_tensor=True,
    ).to(torch.float64)
    if int(r_m_g.numel()) > 0 and int(c_f_g.numel()) > 0:
        sn_cf = None if side_nodes_b_g is None else side_nodes_b_g[c_f_g]
        sc_cf = None if side_counts_g is None else side_counts_g[c_f_g]
        A_bb_real_g[r_m_g[:, None], c_f_g[None, :]] = RK.ring_normal_influence_gpu(
            cp_b_g[r_m_g],
            normal_bc_b_g[r_m_g],
            corners_b_g[c_f_g],
            _slice_rc_sub_gpu(rc_ring_g, r_m_g, c_f_g),
            side_nodes=sn_cf,
            side_counts=sc_cf,
            ground=None,
            precision=precision,
            out_tensor=True,
        ).to(torch.float64)


def _bound_velocity_at_gpu(
    P_g: Any,
    corners_g: Any,
    side_nodes_g: Any | None,
    side_counts_g: Any | None,
    gamma_g: Any,
    rc_ring_g: Any,
    *,
    ground: GroundPlane | None,
    precision: str,
    image_only: bool = False,
) -> Any:
    """Return CUDA induced velocity [m/s] at *P_g* from bound rings (and optional ground images).

    One fused kernel launch sums the strength-weighted ring velocities at
    all points; the ``(M, N, 3)`` influence tensor is not made.
    """
    from ventorum.gpu import ring_kernels as RK

    img_mode = 2 if image_only else (1 if ground is not None else 0)
    return RK.ring_velocity_sum_gpu(
        P_g,
        corners_g,
        rc_ring_g,
        gamma_g,
        side_nodes=side_nodes_g,
        side_counts=side_counts_g,
        ground=ground,
        img_mode=img_mode,
        precision=precision,
    )


def _wake_normal_rhs_gpu(
    cp_g: Any,
    normal_bc_g: Any,
    wake_corners_g: Any,
    wake_gamma_g: Any,
    n_active: int,
    rc_wake_g: Any,
    *,
    ground: GroundPlane | None,
    precision: str,
) -> Any:
    """Return CUDA wake normal velocity [m/s] at *cp_g* from the first *n_active* wake rows.

    The normal velocity is the dot product of the normals with the fused
    strength-weighted wake velocity sum (:func:`_wake_velocity_at_gpu`). The
    ``(M, N)`` normal influence matrix of the wake is not made.
    """
    import torch

    v_g = _wake_velocity_at_gpu(
        cp_g, wake_corners_g, wake_gamma_g, n_active, rc_wake_g, ground=ground, precision=precision,
    )
    return torch.einsum("mi,mi->m", v_g, normal_bc_g.to(torch.float64))


def _wake_velocity_at_gpu(
    P_g: Any,
    wake_corners_g: Any,
    wake_gamma_g: Any,
    n_active: int,
    rc_wake_g: Any,
    *,
    ground: GroundPlane | None,
    precision: str,
) -> Any:
    """Return CUDA wake induced velocity [m/s] at *P_g* from the first *n_active* wake rows.

    A fused kernel sums the strength-weighted ring velocities at all points
    and does not make the ``(M, N, 3)`` influence tensor. One launch covers
    all active wake rows, except when the logical per-point core array would
    exceed :data:`_FUSED_RC_BYTES`. Keep these launch partitions with compact
    cores so that the order of the strength sums does not change.
    """
    import torch

    from ventorum.gpu import ring_kernels as RK

    m = int(P_g.shape[0])
    if n_active <= 0 or m == 0:
        return torch.zeros((m, 3), dtype=torch.float64, device=P_g.device)
    n_s = int(wake_corners_g.shape[1])
    rows = n_active
    if not isinstance(rc_wake_g, float) and getattr(rc_wake_g, "ndim", 0) == 2:
        rows = max(1, min(n_active, _FUSED_RC_BYTES // max(1, 8 * m * n_s)))
    v_out_g = None
    for r0 in range(0, n_active, rows):
        r1 = min(n_active, r0 + rows)
        # The wake buffers are contiguous: these row slices are views, not copies.
        wc = wake_corners_g[r0:r1].reshape(-1, 4, 3)
        wg = wake_gamma_g[r0:r1].reshape(-1)
        rc_c = _tile_wake_rc_gpu(rc_wake_g, r1 - r0)
        v = RK.ring_velocity_sum_gpu(P_g, wc, rc_c, wg, ground=ground, precision=precision)
        v_out_g = v if v_out_g is None else v_out_g + v
    return v_out_g


def _pack_wake_nodes_gpu(corners: Any, left: Any, right: Any, rows: int) -> None:
    """Pack all active CUDA wake corners [m] in ring order."""
    import torch

    torch.stack((left[1:rows + 1], right[1:rows + 1], right[:rows], left[:rows]), dim=2, out=corners[:rows])


def _advect_wake_nodes_rk4_gpu(
    wake_l_g: Any,
    wake_r_g: Any,
    n_lines: int,
    v_base_g: Any,
    gust_fn: Callable[[np.ndarray, float], np.ndarray],
    t0: float,
    dt: float,
    g_norm_g: Any | None,
) -> None:
    """Advect the first *n_lines* CUDA wake node lines from *t0* to ``t0 + dt`` [s] by RK4 in place.

    Evaluates the Python *gust_fn* on the host at each RK4 stage, copies the
    velocities to the device, and updates the device wake node buffers in place.
    """
    import torch

    from ventorum.gpu import engine

    n_s = int(v_base_g.shape[0])
    half = n_lines * n_s
    pts_g = torch.cat(
        [wake_l_g[:n_lines].reshape(half, 3), wake_r_g[:n_lines].reshape(half, 3)],
        dim=0,
    )

    def _vel(p_g: torch.Tensor, ts: float) -> torch.Tensor:
        vg_host = _eval_gust(gust_fn, p_g.cpu().numpy(), ts)
        vg_g = engine._f64(vg_host)
        if g_norm_g is not None:
            vg_g = vg_g - (vg_g @ g_norm_g)[:, None] * g_norm_g[None, :]
        return (v_base_g + vg_g.view(-1, n_s, 3)).view(-1, 3)

    half_dt = 0.5 * dt
    k1 = _vel(pts_g, t0)
    k2 = _vel(pts_g + half_dt * k1, t0 + half_dt)
    k3 = _vel(pts_g + half_dt * k2, t0 + half_dt)
    k4 = _vel(pts_g + dt * k3, t0 + dt)
    pts_new_g = pts_g + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    wake_l_g[:n_lines] = pts_new_g[:half].reshape(n_lines, n_s, 3)
    wake_r_g[:n_lines] = pts_new_g[half:].reshape(n_lines, n_s, 3)


@dataclass(slots=True)
class _TimeDomainResponse:
    """Internal result record of the prescribed-wake time-domain ring solver.

    Force coefficients ``(CL, CD, CY)`` are along the mean wind axes (lift,
    free stream, side). Moment coefficients ``(Cl, Cm, Cn)`` are in body axes
    of the mean state (``Cl > 0`` right wing down, ``Cm > 0`` nose up,
    ``Cn > 0`` nose right).

    Attributes
    ----------
    time : numpy.ndarray
        Time instants ``t[n] = n * dt`` [s], shape ``(n_steps + 1,)``.
    z : numpy.ndarray
        Prescribed heave displacement of ``ref_point`` along ``e_z`` [m],
        shape ``(n_steps + 1,)``.
    theta : numpy.ndarray
        Prescribed pitch angle about ``ref_point`` [rad] (positive nose up),
        shape ``(n_steps + 1,)``. Matches ``pitch``.
    z_dot : numpy.ndarray
        Heave velocity [m/s] at each time instant, shape ``(n_steps + 1,)``.
    theta_dot : numpy.ndarray
        Pitch angular rate [rad/s] at each time instant, shape
        ``(n_steps + 1,)``. Matches ``pitch_dot``.
    CL : numpy.ndarray
        Lift coefficient per step [-], shape ``(n_steps + 1,)``.
    CD : numpy.ndarray
        Near-field drag coefficient per step [-], shape ``(n_steps + 1,)``.
    CY : numpy.ndarray
        Side-force coefficient per step [-], shape ``(n_steps + 1,)``.
    Cl : numpy.ndarray
        Rolling-moment coefficient per step [-], shape ``(n_steps + 1,)``.
    Cm : numpy.ndarray
        Pitching-moment coefficient per step [-], shape ``(n_steps + 1,)``.
    Cn : numpy.ndarray
        Yawing-moment coefficient per step [-], shape ``(n_steps + 1,)``.
    strip_cl : numpy.ndarray
        Per-strip section lift coefficient per step [-], shape
        ``(n_steps + 1, n_strips)``.
    local_cl : numpy.ndarray
        Lagged potential normal-force coefficient [-] per strip and step.
    gamma_bound : numpy.ndarray
        Bound vortex-ring circulations at the last step [m^2/s], shape
        ``(n_panels,)``.
    gamma_wake : numpy.ndarray
        Wake vortex-ring circulations at the last step [m^2/s], shape
        ``(n_steps, n_strips)``. Row ``0`` is the newest wake row behind the
        trailing edge and row ``n_steps - 1`` is the oldest wake row.
    wake_corners : numpy.ndarray
        Wake vortex-ring corners at the last step in the mean-flight frame [m],
        shape ``(n_steps, n_strips, 4, 3)``, ordered matching ``gamma_wake``.
    dt : float
        Time step [s].
    dt_default : float
        Default convective time step ``dx_te_mean / V_inf`` [s].
    dx_w : float
        Wake row convective length ``V_inf * dt`` [m].
    dx_te_mean : float
        Strip-width-weighted mean trailing-edge panel length [m].
    n_steps : int
        Number of time steps marched (total samples is ``n_steps + 1``).
    n_panels : int
        Number of bound vortex rings.
    n_strips : int
        Number of spanwise strips.
    n_chord : int
        Number of chordwise panels per strip.
    te_correction : bool
        True when the trailing-edge boundary load correction is included.
    c_ref : float
        Reference chord [m].
    b_ref : float
        Reference span [m].
    S_ref : float
        Reference area [m^2].
    x : numpy.ndarray
        Prescribed streamwise displacement of ``ref_point`` along ``e_x`` [m],
        shape ``(n_steps + 1,)``.
    y : numpy.ndarray
        Prescribed lateral displacement of ``ref_point`` along ``e_y`` [m],
        shape ``(n_steps + 1,)``.
    roll : numpy.ndarray
        Prescribed roll angle about ``ref_point`` [rad] (positive right wing
        down), shape ``(n_steps + 1,)``.
    pitch : numpy.ndarray
        Prescribed pitch angle about ``ref_point`` [rad] (positive nose up),
        shape ``(n_steps + 1,)``.
    yaw : numpy.ndarray
        Prescribed yaw angle about ``ref_point`` [rad] (positive nose right),
        shape ``(n_steps + 1,)``.
    x_dot : numpy.ndarray
        Streamwise velocity along ``e_x`` [m/s], shape ``(n_steps + 1,)``.
    y_dot : numpy.ndarray
        Lateral velocity along ``e_y`` [m/s], shape ``(n_steps + 1,)``.
    roll_dot : numpy.ndarray
        Roll Euler-angle rate [rad/s], shape ``(n_steps + 1,)``.
    pitch_dot : numpy.ndarray
        Pitch Euler-angle rate [rad/s], shape ``(n_steps + 1,)``.
    yaw_dot : numpy.ndarray
        Yaw Euler-angle rate [rad/s], shape ``(n_steps + 1,)``.
    controls : dict of str to numpy.ndarray
        Prescribed control-surface deflection histories [rad], each of shape
        ``(n_steps + 1,)``.
    controls_dot : dict of str to numpy.ndarray
        Time derivatives of prescribed control-surface deflections [rad/s],
        each of shape ``(n_steps + 1,)``.
    gust_velocity : numpy.ndarray
        Gust air velocity evaluated at the instantaneous reference point in
        geometry axes [m/s], shape ``(n_steps + 1, 3)``. Zero when no gust is
        given.
    notes : list of str
        Diagnostic notes (for example when ``dt`` differs from ``dx_TE / V_inf``
        by more than 25 %, or gust, device fallback and ground-effect notes).
    device : str
        Execution device: ``"cpu"`` or ``"gpu"``.
    precision : str
        Kernel arithmetic precision: ``"float64"`` or ``"float32"``.
    initial_wake : str
        Start type of the wake: ``"impulsive"`` or ``"steady"``.
    n_initial_wake : int
        Number of steady initial wake rows present at ``t = 0`` [-] (0 for
        ``"impulsive"``).
    initial_wake_length : float or None
        Length ``L0`` [m] used to size the steady initial wake, or None for
        ``"impulsive"``.
    peak_local_mach : float
        Peak onset Mach number [-] at the bound-ring control points. Excludes
        induced velocity and includes gust and surface motion.
    peak_local_mach_time : float
        First time [s] at which the peak onset Mach number occurs.
    joint_slits : list of _OpenSlit
        Slits at the joints of two surfaces in their worst state of the march
        (:func:`ventorum.geometry.lattice._joint_slits`). Empty without a motion
        of the controls.
    viscous_notes : list of str
        Warnings from the optional strip solve.
    viscous_alpha : numpy.ndarray or None
        Polar angles [rad] of the accepted steps.
    viscous_airfoils : list or None
        Resolved strip polars of the first step.
    viscous_height : numpy.ndarray or None
        True for each strip whose polar of the first step is at the height of
        the strip above the ground.
    """

    time: np.ndarray
    z: np.ndarray
    theta: np.ndarray
    z_dot: np.ndarray
    theta_dot: np.ndarray
    CL: np.ndarray
    CD: np.ndarray
    CY: np.ndarray
    Cl: np.ndarray
    Cm: np.ndarray
    Cn: np.ndarray
    strip_cl: np.ndarray
    local_cl: np.ndarray
    gamma_bound: np.ndarray
    gamma_wake: np.ndarray
    wake_corners: np.ndarray
    dt: float
    dt_default: float
    dx_w: float
    dx_te_mean: float
    n_steps: int
    n_panels: int
    n_strips: int
    n_chord: int
    te_correction: bool
    c_ref: float
    b_ref: float
    S_ref: float
    x: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    y: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    roll: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    pitch: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    yaw: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    x_dot: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    y_dot: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    roll_dot: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    pitch_dot: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    yaw_dot: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    controls: dict[str, np.ndarray] = field(default_factory=dict)
    controls_dot: dict[str, np.ndarray] = field(default_factory=dict)
    gust_velocity: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    notes: list[str] = field(default_factory=list)
    device: str = "cpu"
    precision: str = "float64"
    initial_wake: str = "impulsive"
    n_initial_wake: int = 0
    initial_wake_length: float | None = None
    peak_local_mach: float = 0.0
    peak_local_mach_time: float = 0.0
    joint_slits: list[_OpenSlit] = field(default_factory=list)
    viscous_notes: list[str] = field(default_factory=list)
    viscous_alpha: np.ndarray | None = None
    viscous_airfoils: list[Any] | None = None
    viscous_height: np.ndarray | None = None


def _eval_gust(
    gust_fn: Callable[[np.ndarray, float], np.ndarray],
    points: np.ndarray,
    t: float,
) -> np.ndarray:
    """Evaluate *gust_fn* at *points* [m] and time *t* [s], validating shape and finiteness."""
    try:
        raw = gust_fn(points, float(t))
        arr = np.asarray(raw, dtype=np.float64)
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"gust callable failed at t = {float(t):.6g} s: {exc}") from exc
    if arr.shape != points.shape:
        raise InputError(
            f"gust callable must return an array of shape {points.shape}, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise InputError(f"gust callable returned non-finite values at t = {float(t):.6g} s.")
    return arr


def _advect_wake_nodes_rk4(
    wake_l: np.ndarray,
    wake_r: np.ndarray,
    n_lines: int,
    v_base: np.ndarray,
    gust_fn: Callable[[np.ndarray, float], np.ndarray],
    t0: float,
    dt: float,
    ground: GroundPlane | None,
) -> None:
    """Advect the first *n_lines* wake node lines from *t0* to ``t0 + dt`` [s] by RK4 in place.

    In ground effect, only the gust component parallel to *ground* convects
    wake nodes so that wake nodes do not cross the ground plane.
    """
    n_s = v_base.shape[0]
    half = n_lines * n_s
    pts = np.vstack([wake_l[:n_lines].reshape(half, 3), wake_r[:n_lines].reshape(half, 3)])
    v_base_tile = np.tile(v_base, (2 * n_lines, 1))
    g_norm = None if ground is None else np.asarray(ground.normal, dtype=np.float64)

    def _vel(p: np.ndarray, ts: float) -> np.ndarray:
        vg = _eval_gust(gust_fn, p, ts)
        if g_norm is not None:
            vg = vg - (vg @ g_norm)[:, None] * g_norm[None, :]
        return v_base_tile + vg

    half_dt = 0.5 * dt
    k1 = _vel(pts, t0)
    k2 = _vel(pts + half_dt * k1, t0 + half_dt)
    k3 = _vel(pts + half_dt * k2, t0 + half_dt)
    k4 = _vel(pts + dt * k3, t0 + dt)
    pts_new = pts + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    wake_l[:n_lines] = pts_new[:half].reshape(n_lines, n_s, 3)
    wake_r[:n_lines] = pts_new[half:].reshape(n_lines, n_s, 3)


def _tile_wake_rc(rc_wake: np.ndarray | float, n_chunk: int) -> np.ndarray | float:
    """Repeat per-strip wake core radii *rc_wake* [m] across *n_chunk* wake rows."""
    if np.ndim(rc_wake) == 0:
        return rc_wake
    arr = np.asarray(rc_wake, dtype=np.float64)
    if arr.ndim == 1:
        return np.tile(arr, n_chunk)
    return np.tile(arr, (1, n_chunk))


def _prepared_core_bytes(block: _PreparedRingCore) -> int:
    """Return the bytes of the arrays of one prepared core block."""
    packed_bytes = 0 if block.packed is None else int(block.packed[0].nbytes)
    return int(getattr(block.rc, "nbytes", 0)) + packed_bytes


class _WakeCoreCache:
    """Cache fixed wake radii [m] and packed squares [m^2] for one march.

    Sources belong to the stepper and do not change during the march. Numba
    reuses one strip block at all wake row counts. NumPy also keys on the
    wake row count and retains only the current partial width. Both use
    source identity and target row bounds. Ground images use the same
    entries. The stepper clears them at march cleanup.
    """

    def __init__(self, n_strips: int, backend: str | None) -> None:
        self.n_strips = n_strips
        self.backend = backend
        self._blocks: dict[tuple[int, int, int, int], _PreparedRingCore] = {}
        self._bytes = 0
        self._partial_width = 0

    def get(self, rc: np.ndarray | float, n_chunk: int, i0: int, i1: int) -> _PreparedRingCore:
        """Return prepared cores for fixed source *rc* [m] and one block."""
        compact = _ring_backend(self.backend) in ("numba", "tenuon")
        row0, row1 = (i0, i1) if np.ndim(rc) == 2 else (0, 0)
        key = (id(rc), 0 if compact else n_chunk, row0, row1)
        block = self._blocks.get(key)
        if block is not None:
            return block
        radii = _slice_rc_rows(rc, i0, i1)
        width = self.n_strips
        if compact:
            # Own one strip row. Do not retain a target slice of the source.
            radii = _tile_wake_rc(radii, 1)
        else:
            radii = _tile_wake_rc(radii, n_chunk)
            width *= n_chunk
        block = _PreparedRingCore(radii, i1 - i0, width, backend=self.backend)
        # Full wake chunks repeat over all steps. The last partial chunk
        # repeats over the coupling iterations of one step and changes width
        # at the next step: keep only the partial width of the current step.
        # The byte cap bounds the memory of 2-D (per target row) radii.
        if not compact and n_chunk != _WAKE_ROW_CHUNK and n_chunk != self._partial_width:
            for old_key in [k for k in self._blocks if k[1] == self._partial_width]:
                self._bytes -= _prepared_core_bytes(self._blocks.pop(old_key))
            self._partial_width = n_chunk
        size = _prepared_core_bytes(block)
        if self._bytes + size <= _MAX_CACHE_BYTES:
            self._blocks[key] = block
            self._bytes += size
        return block

    def reuse(self, old: np.ndarray | float, new: np.ndarray | float) -> np.ndarray | float:
        """Reuse equal rebuilt load radii [m]; discard blocks when target rows change."""
        if np.ndim(old) == 2:
            if np.array_equal(old, new):
                return old
            self._blocks = {key: value for key, value in self._blocks.items() if key[0] != id(old)}
            self._bytes = sum(_prepared_core_bytes(value) for value in self._blocks.values())
        return new


def _sample_motion(
    motion: Sequence[float] | np.ndarray | Callable[[float], float],
    time: np.ndarray,
    dt: float,
    name: str,
    notes: list[str] | None = None,
    *,
    exact_hold: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample motion *motion* and its time derivative at *time* [s].

    A panel control uses *exact_hold* to keep zero rates [rad/s] exact.
    Otherwise round-off at an endpoint can release a steady wake.

    Callable motions are differentiated with tiny finite differences on the
    continuous function (one-sided second-order at both ends, central at
    interior samples). Array motions of length ``n_steps + 1`` are differentiated with
    second-order finite differences on the time grid (first-order when
    ``n_steps == 1``).

    A callable with a jump has no finite rate at the jump. The tiny difference
    then gives a rate of about ``jump / (2e-7 dt)`` when the jump is at a sample
    time, and no rate at all when the jump is between two sample times. To
    find such intervals, the function compares the change of the sampled value
    over each interval with the sampled rates (see :func:`_jump_points`). At
    the samples next to a jump, the rate is the grid rate of the array rule,
    so near a jump a callable gives the same rates as the array of its
    samples, and the rate integrates to the jump. A note gives the times when
    *notes* is given. A smooth callable that the time step resolves, or a
    continuous callable with a kink, passes the tests, and its rates do not
    change.
    """
    n_pts = int(time.size)
    if callable(motion):
        def sample(t: float) -> float:
            try:
                return float(motion(t))
            except Exception as exc:
                raise InputError(f"Motion {name} failed at t = {t:.16g} s: {exc}") from exc

        vals = np.empty(n_pts, dtype=np.float64)
        dots = np.empty(n_pts, dtype=np.float64)
        eps_base = 1.0e-7 * dt
        for i, ti in enumerate(time):
            tf = float(ti)
            v = sample(tf)
            vals[i] = v
            if i == 0:
                h = eps_base
                v1 = sample(tf + h)
                v2 = sample(tf + 2.0 * h)
                dots[i] = (0.0 if exact_hold and v == v1 == v2
                           else (-3.0 * v + 4.0 * v1 - v2) / (2.0 * h))
            elif i == n_pts - 1:
                h = min(eps_base, 0.25 * (tf - float(time[0])))
                v1 = sample(tf - h)
                v2 = sample(tf - 2.0 * h)
                dots[i] = (3.0 * (v - v1) - (v1 - v2)) / (2.0 * h)
            else:
                h = min(eps_base, 0.25 * tf)
                vp = sample(tf + h)
                vm = sample(tf - h)
                dots[i] = (vp - vm) / (2.0 * h)
        if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(dots)):
            raise InputError(f"Motion {name} returned non-finite values.")
        picked = _jump_points(vals, dots, dt)
        if picked.size:
            dots[picked] = _grid_rates(vals, dt, exact_hold=exact_hold)[picked]
            if notes is not None:
                notes.append(
                    f"Motion {name}: the callable has a jump (or a change that the time step does not "
                    f"resolve) between t = {float(time[picked[0]]):.6g} s and t = {float(time[picked[-1]]):.6g} s. "
                    f"The rate at the {picked.size} samples there is the grid rate of the sampled values, "
                    "as for an array input."
                )
        return vals, dots

    arr = _check_motion_array(motion, name, n_pts)
    return arr.copy(), _grid_rates(arr, dt, exact_hold=exact_hold)


def _check_motion_array(motion: Any, name: str, n_pts: int) -> np.ndarray:
    """Return a motion or control history as an array after its checks.

    Parameters
    ----------
    motion : array_like
        History values at the ``n_steps + 1`` sample times [m or rad].
    name : str
        Name of the history in the error message.
    n_pts : int
        Number of sample times, ``n_steps + 1`` [-].

    Returns
    -------
    numpy.ndarray
        The history as a float64 array. It is not a copy when the input is
        a float64 array.

    Raises
    ------
    InputError
        If the history is not a finite 1-D array of length *n_pts*.
    """
    try:
        arr = np.asarray(motion, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Motion {name} must be a 1-D array of length {n_pts} or a callable.") from exc
    if arr.ndim != 1 or arr.shape[0] != n_pts:
        raise InputError(
            f"Motion array {name} must have length n_steps + 1 = {n_pts}, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise InputError(f"Motion array {name} must contain only finite numbers.")
    return arr


def _check_prescribed_inputs(
    lattice: VortexLattice,
    *,
    motion: Any,
    controls: Any,
    gust: Any,
    n_pts: int,
    z: Any = None,
    theta: Any = None,
) -> None:
    """Check the prescribed motion, controls and gust without a call to a callable.

    The prescribed march calls this function before it samples the
    histories. A work estimate calls it in place of the march. Thus both
    refuse the same inputs.

    Parameters
    ----------
    lattice : VortexLattice
        Lattice of the march. It gives the known control names.
    motion : Mapping or None
        Axis name to history: an array of *n_pts* values [m or rad] or a
        callable of the time [s].
    controls : Mapping or None
        Control name to deflection history: an array of *n_pts* values
        [rad] or a callable of the time [s].
    gust : callable or None
        Gust velocity function ``gust(points, t)`` [m/s].
    n_pts : int
        Number of sample times, ``n_steps + 1`` [-].
    z, theta : array_like, callable or None, optional
        Heave [m] and pitch [rad] histories given outside *motion*.

    Raises
    ------
    InputError
        If *gust* is not callable, if *motion* or *controls* is not a
        mapping, if an axis or a control name is unknown, if an axis is set
        two times, or if an array history has the wrong length or a value
        that is not finite.
    """
    if gust is not None and not callable(gust):
        raise InputError(
            f"gust must be a callable gust(points, t) -> velocities or None, got {type(gust).__name__}."
        )
    if motion is not None and not isinstance(motion, Mapping):
        raise InputError(f"motion must be a mapping from axis name to history, got {type(motion).__name__}.")
    m_map: Mapping[str, Any] = {} if motion is None else motion
    for key in m_map:
        if key not in _MOTION_AXES:
            raise InputError(f"Unknown motion axis {key!r}; allowed axes are {_MOTION_AXES}.")
    if z is not None and "z" in m_map:
        raise InputError("Motion axis 'z' cannot be set in both z and motion.")
    if theta is not None and "pitch" in m_map:
        raise InputError("Motion axis 'pitch' cannot be set in both theta and motion.")
    for axis in _MOTION_AXES:
        if axis == "z" and z is not None:
            spec, name = z, "z"
        elif axis == "pitch" and theta is not None:
            spec, name = theta, "theta"
        elif axis in m_map:
            spec, name = m_map[axis], axis
        else:
            continue
        if not callable(spec):
            _check_motion_array(spec, name, n_pts)

    if controls is None:
        return
    if not isinstance(controls, Mapping):
        raise InputError(
            f"controls must be a mapping from control name to deflection history, got {type(controls).__name__}."
        )
    if len(controls) == 0:
        return
    _check_control_names(lattice, list(controls.keys()))
    for raw_name, spec in controls.items():
        if not callable(spec):
            _check_motion_array(spec, f"controls[{raw_name!r}]", n_pts)


def _grid_rates(arr: np.ndarray, dt: float, *, exact_hold: bool = False) -> np.ndarray:
    """Return the time derivative of the samples *arr* on a uniform grid of step *dt* [s].

    Second-order finite differences: one-sided at the two ends, central
    inside; first-order when *arr* has two samples.
    """
    n_pts = int(arr.shape[0])
    dots = np.empty(n_pts, dtype=np.float64)
    if n_pts == 2:
        slope = (arr[1] - arr[0]) / dt
        dots[0] = slope
        dots[1] = slope
    else:
        dots[0] = (-3.0 * arr[0] + 4.0 * arr[1] - arr[2]) / (2.0 * dt)
        dots[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
        dots[-1] = (3.0 * arr[-1] - 4.0 * arr[-2] + arr[-3]) / (2.0 * dt)
        if exact_hold and arr[0] == arr[1] == arr[2]:
            dots[0] = 0.0
        if exact_hold and arr[-1] == arr[-2] == arr[-3]:
            dots[-1] = 0.0
    return dots


# Thresholds of the jump test of a sampled callable [-]. A sample rate is too
# large when ``|dot_i| dt`` exceeds _JUMP_RATE_FACTOR times the larger value
# change of its two intervals (a smooth or kinked input gives a ratio of
# about 1; a jump at a sample time gives about 5e6). An interval change is
# too large when ``|dv|`` exceeds _JUMP_CHANGE_FACTOR times ``dt`` times the
# larger end rate (a resolved smooth input gives about 1 + (omega dt)^2 / 8,
# a kink at most 1; a jump between sample times gives a very large ratio).
_JUMP_RATE_FACTOR = 100.0
_JUMP_CHANGE_FACTOR = 2.0


def _jump_points(vals: np.ndarray, dots: np.ndarray, dt: float) -> np.ndarray:
    """Return the sample indices whose rate must come from the grid because of a jump.

    Two tests find a jump in a sampled callable, each above a round-off floor
    of ``1e-9 max|vals|``:

    1. A jump at the sample time ``t_i`` gives a rate ``dot_i`` that the value
       changes of the two intervals at ``t_i`` cannot explain. The samples
       ``i - 1``, ``i`` and ``i + 1`` are returned.
    2. A jump inside the interval ``[t_(i-1), t_i]`` gives a value change that
       the end rates cannot explain. The samples ``i - 1`` and ``i`` are
       returned.

    A continuous input with a kink (for example a ramp) passes both tests.
    """
    n_pts = int(vals.size)
    if n_pts < 2:
        return np.zeros(0, dtype=np.int64)
    dv = np.abs(np.diff(vals))
    floor = 1.0e-9 * float(np.max(np.abs(vals)))
    dv_left = np.concatenate([[0.0], dv])
    dv_right = np.concatenate([dv, [0.0]])
    rate_bad = np.abs(dots) * dt > _JUMP_RATE_FACTOR * np.maximum(dv_left, dv_right) + floor
    end_rate = np.maximum(np.abs(dots[:-1]), np.abs(dots[1:]))
    change_bad = dv > _JUMP_CHANGE_FACTOR * dt * end_rate + floor
    picked = np.zeros(n_pts, dtype=bool)
    for i in np.flatnonzero(rate_bad):
        picked[max(i - 1, 0):min(i + 2, n_pts)] = True
    for i in np.flatnonzero(change_bad):
        picked[i:i + 2] = True
    return np.flatnonzero(picked).astype(np.int64)


def _rotation_matrix_321(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return the intrinsic 3-2-1 (yaw, pitch, roll) body-to-reference rotation matrix [-].

    Geometry axes are x aft, y right, z up. Signs follow AVL: ``roll > 0``
    right wing down, ``pitch > 0`` nose up, ``yaw > 0`` nose right. Rotations
    are composed in the flight-mechanics 3-2-1 sequence: yaw about ``-z``,
    then pitch about the rotated ``+y``, then roll about the rotated ``-x``
    (Etkin and Reid 1996, chapter 4).
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, -cy * sp * sr + sy * cr, cy * sp * cr + sy * sr],
            [-sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [-sp, -cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _angular_velocity_321(
    pitch: float,
    yaw: float,
    roll_dot: float,
    pitch_dot: float,
    yaw_dot: float,
) -> np.ndarray:
    """Return the body angular velocity [rad/s] in mean-flight geometry axes.

    Computed from the 3-2-1 (yaw, pitch, roll) Euler-angle rates of Etkin and
    Reid (1996, chapter 4), mapped to geometry axes (x aft, y right, z up) so
    that the rigid-body velocity of a point is ``v_trans + omega x (p - x_ref)``.
    """
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            -roll_dot * cy * cp + pitch_dot * sy,
            roll_dot * sy * cp + pitch_dot * cy,
            roll_dot * sp - yaw_dot,
        ],
        dtype=np.float64,
    )


def _rotate_vecs(
    vec: np.ndarray,
    R: np.ndarray | None,
    pitch_only: float | None = None,
) -> np.ndarray:
    """Apply body-to-reference rotation *R* (or pure pitch *pitch_only* [rad]) to *vec*."""
    if R is None:
        return vec
    if pitch_only is not None:
        return _rot_y(vec, pitch_only)
    return vec @ R.T


def _move_wing_geometry(
    cp_b: np.ndarray,
    normal_bc_b: np.ndarray,
    corners_b: np.ndarray,
    te_left_b: np.ndarray,
    te_right_b: np.ndarray,
    side_nodes_b: np.ndarray | None,
    ref_point: np.ndarray,
    x_ref: np.ndarray,
    R: np.ndarray | None,
    pitch_only: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return moved ``(cp, normal_bc, corners, te_left, te_right, side_nodes)`` in mean-flight axes."""
    if R is None:
        shift = x_ref - ref_point
        cp = cp_b + shift[None, :]
        normal_bc = normal_bc_b
        corners = corners_b + shift[None, None, :]
        te_left = te_left_b + shift[None, :]
        te_right = te_right_b + shift[None, :]
        side_nodes = None if side_nodes_b is None else side_nodes_b + shift[None, None, None, :]
        return cp, normal_bc, corners, te_left, te_right, side_nodes

    cp = x_ref[None, :] + _rotate_vecs(cp_b - ref_point[None, :], R, pitch_only)
    normal_bc = _rotate_vecs(normal_bc_b, R, pitch_only)
    corners = x_ref[None, None, :] + _rotate_vecs(corners_b - ref_point[None, None, :], R, pitch_only)
    te_left = x_ref[None, :] + _rotate_vecs(te_left_b - ref_point[None, :], R, pitch_only)
    te_right = x_ref[None, :] + _rotate_vecs(te_right_b - ref_point[None, :], R, pitch_only)
    side_nodes = (
        None
        if side_nodes_b is None
        else x_ref[None, None, None, :] + _rotate_vecs(side_nodes_b - ref_point[None, None, None, :], R, pitch_only)
    )
    return cp, normal_bc, corners, te_left, te_right, side_nodes


def _unit_vec(v: np.ndarray) -> np.ndarray:
    """Return unit vector along *v*, falling back to ``(0, 1, 0)`` if degenerate."""
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-300 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _rodrigues_dirs(vecs: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate 3-D vector(s) *vecs* by *angle* [rad] about unit *axis* (Rodrigues formula)."""
    c = math.cos(angle)
    s = math.sin(angle)
    if vecs.ndim == 1:
        k_dot_v = float(axis[0] * vecs[0] + axis[1] * vecs[1] + axis[2] * vecs[2])
        cx = axis[1] * vecs[2] - axis[2] * vecs[1]
        cy = axis[2] * vecs[0] - axis[0] * vecs[2]
        cz = axis[0] * vecs[1] - axis[1] * vecs[0]
        return np.array(
            [
                vecs[0] * c + cx * s + axis[0] * k_dot_v * (1.0 - c),
                vecs[1] * c + cy * s + axis[1] * k_dot_v * (1.0 - c),
                vecs[2] * c + cz * s + axis[2] * k_dot_v * (1.0 - c),
            ],
            dtype=np.float64,
        )
    k_dot_v = np.sum(vecs * axis[None, :], axis=1, keepdims=True)
    return vecs * c + cross3(axis[None, :], vecs) * s + axis[None, :] * k_dot_v * (1.0 - c)


def _rodrigues_pts(pts: np.ndarray, hinge: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate point(s) *pts* [m] about the line through *hinge* [m] along unit *axis* by *angle* [rad]."""
    return hinge + _rodrigues_dirs(pts - hinge, axis, angle)


def _slice_rc_sub(
    rc: np.ndarray | float,
    rows: np.ndarray | None,
    cols: np.ndarray | None,
) -> np.ndarray | float:
    """Slice core radius *rc* [m] (scalar, 1-D or 2-D) to *rows* and *cols*."""
    nd = np.ndim(rc)
    if nd == 0:
        return rc
    arr = np.asarray(rc, dtype=np.float64)
    if nd == 1:
        return arr if cols is None else arr[cols]
    if rows is None and cols is None:
        return arr
    if rows is None:
        return arr[:, cols]
    if cols is None:
        return arr[rows, :]
    return arr[np.ix_(rows, cols)]


def _physical_ring_areas_from_arrays(
    corners: np.ndarray,
    te_left_phys: np.ndarray,
    te_right_phys: np.ndarray,
    te_mask: np.ndarray,
    side_nodes: np.ndarray | None,
    side_counts: np.ndarray | None,
    ref_point: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return physical surface area vectors [m^2], centroids [m] and optional moment vectors [m^3].

    Matches :func:`ventorum.unsteady.harmonic._physical_ring_areas` directly
    from moved ring and physical trailing-edge arrays.
    """
    q0 = corners[:, 0, :]
    q1 = corners[:, 1, :]
    q2 = corners[:, 2, :].copy()
    q3 = corners[:, 3, :].copy()
    te_idx = np.flatnonzero(te_mask)
    q2[te_idx] = te_right_phys
    q3[te_idx] = te_left_phys

    a1 = 0.5 * cross3(q2 - q0, q1 - q0)
    a2 = 0.5 * cross3(q3 - q0, q2 - q0)
    c1 = (q0 + q1 + q2) / 3.0
    c2 = (q0 + q2 + q3) / 3.0
    area_vec = a1 + a2
    m1 = np.linalg.norm(a1, axis=1)
    m2 = np.linalg.norm(a2, axis=1)
    centroid = (m1[:, None] * c1 + m2[:, None] * c2) / np.maximum((m1 + m2)[:, None], 1e-300)

    has_poly = (
        side_nodes is not None
        and side_counts is not None
        and bool(np.any(side_counts > 0))
    )
    if not has_poly:
        return area_vec, centroid, None

    area_moment = cross3(centroid - ref_point[None, :], area_vec)
    n_p = corners.shape[0]
    for p in range(n_p):
        cr = int(side_counts[p, 0])
        cl = int(side_counts[p, 1])
        if cr == 0 and cl == 0:
            continue
        r_pts = [side_nodes[p, 0, k] for k in range(cr)]
        l_pts = [side_nodes[p, 1, k] for k in range(cl)]
        if te_mask[p]:
            if r_pts and np.allclose(r_pts[-1], q2[p], atol=1e-13, rtol=1e-13):
                r_pts.pop()
            if l_pts and np.allclose(l_pts[0], q3[p], atol=1e-13, rtol=1e-13):
                l_pts.pop(0)
        if not r_pts and not l_pts:
            continue

        L = [q0[p], *l_pts[::-1], q3[p]]
        R = [q1[p], *r_pts, q2[p]]
        a_sum = np.zeros(3, dtype=np.float64)
        m_sum = np.zeros(3, dtype=np.float64)
        c_num = np.zeros(3, dtype=np.float64)
        w_sum = 0.0
        il, ir = 0, 0
        nl, nr = len(L) - 1, len(R) - 1
        while il < nl or ir < nr:
            if il < nl and ir < nr:
                tris = ((L[il], R[ir + 1], R[ir]), (L[il], L[il + 1], R[ir + 1]))
                il += 1
                ir += 1
            elif ir < nr:
                tris = ((L[il], R[ir + 1], R[ir]),)
                ir += 1
            else:
                tris = ((L[il], L[il + 1], R[ir]),)
                il += 1
            for t0, t1, t2 in tris:
                at = 0.5 * cross3(t1 - t0, t2 - t0)
                ct = (t0 + t1 + t2) / 3.0
                mt = float(np.linalg.norm(at))
                a_sum += at
                m_sum += cross3(ct - ref_point, at)
                c_num += mt * ct
                w_sum += mt
        area_vec[p] = a_sum
        centroid[p] = c_num / max(w_sum, 1e-300)
        area_moment[p] = m_sum

    return area_vec, centroid, area_moment


@dataclass(slots=True)
class _ControlStripMap:
    """Hinge geometry and moving-node indices for one active flap strip."""

    strip: int
    f_cp: float
    is_chain: bool
    H_l: np.ndarray
    H_r: np.ndarray
    H_f: np.ndarray
    ax_l: np.ndarray
    ax_r: np.ndarray
    ax_f: np.ndarray
    a_rot_panels: np.ndarray
    b_rot_panels: np.ndarray
    cp_rot_panels: np.ndarray
    akink_rot_panels: np.ndarray
    bkink_rot_panels: np.ndarray
    sn_right_rot: tuple[tuple[int, int], ...]
    sn_left_rot: tuple[tuple[int, int], ...]
    leg_norm_left_rot: np.ndarray
    leg_norm_right_rot: np.ndarray


@dataclass(slots=True)
class _ControlRig:
    """Hinge map, deflection histories and moving-block indices for controls.

    The last axis of each angle [rad] and rate [rad/s] array gives the
    left edge, the right edge, the flow condition of the strip and its
    control point. The first two turn the nodes. The third turns the boundary
    normal and gives the velocity of the surface. The fourth turns the
    control point. It is smaller than the third next to a held edge (see
    :class:`ventorum.geometry.controls.ControlJoinField`).
    """

    strips: list[_ControlStripMap]
    dd_edges: np.ndarray
    rate_edges: np.ndarray
    moving_row_panels: np.ndarray
    moving_col_panels: np.ndarray
    fixed_col_panels: np.ndarray
    deflections_vary: bool
    hinge_points: np.ndarray
    a0: np.ndarray
    b0: np.ndarray
    cp0: np.ndarray
    normal_bc0: np.ndarray
    corners0: np.ndarray
    te_left0: np.ndarray
    te_right0: np.ndarray
    te_l_phys0: np.ndarray
    te_r_phys0: np.ndarray
    side_nodes0: np.ndarray | None
    a_kink0: np.ndarray
    b_kink0: np.ndarray
    leg_normal0: np.ndarray
    ctrl_strip_coefs: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def edges_for_values(
        self,
        ctrl_vals: Mapping[str, float],
        ctrl_rates: Mapping[str, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the four increments [rad] and rates [rad/s] per strip."""
        dd_step = np.zeros(self.dd_edges.shape[1:], dtype=np.float64)
        rate_step = np.zeros_like(dd_step)
        for cname, (gain, built) in self.ctrl_strip_coefs.items():
            if cname not in ctrl_vals:
                continue
            val = float(ctrl_vals[cname])
            rate = float(ctrl_rates.get(cname, 0.0))
            dd_step += gain * val - built
            rate_step += gain * rate
        return dd_step, rate_step


def _assemble_control_rig(
    lattice: VortexLattice,
    rings: RingLattice,
    leg_normal0: np.ndarray,
    active_strip_ids: list[int],
    dd_edges: np.ndarray,
    rate_edges: np.ndarray,
    *,
    deflections_vary: bool,
    ctrl_strip_coefs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> _ControlRig:
    """Assemble a :class:`_ControlRig` for *active_strip_ids*."""
    flap_field = lattice.geom_cache["flap_field"]
    flap_hinges = lattice.geom_cache["flap_hinges"]
    n_c = rings.n_chord
    n_p = rings.n_panels
    hinge_of = np.asarray(flap_field["hinge"], dtype=np.float64)
    edge_hinge = np.asarray(flap_field.get("edge_hinge", np.repeat(hinge_of[:, None], 2, axis=1)))
    far_hinge = np.asarray(flap_field.get("far_hinge", np.repeat(hinge_of[:, None], 2, axis=1)))
    far = np.asarray(flap_field["far"], dtype=np.int64)
    hinge_off = flap_field.get("hinge_off")
    leg_mid_frac = lattice.geom_cache.get("leg_mid_frac")

    def _far_hinge_pt(q: int, side_q: int, h_val: float) -> np.ndarray | None:
        if q < 0:
            return None
        if np.isfinite(edge_hinge[q, side_q]) and edge_hinge[q, side_q] == h_val and q in flap_hinges:
            return np.asarray(flap_hinges[q][side_q], dtype=np.float64)
        sf = lattice.surfaces[int(lattice.strip_surface[q])]
        edge_idx = q - sf.strips.start + side_q
        return np.asarray(sf.edge_le[edge_idx] + h_val * (sf.edge_te[edge_idx] - sf.edge_le[edge_idx]), dtype=np.float64)

    strip_xi = flap_field.get("strip_xi")
    if strip_xi is None:
        base_xi = _chordwise_fractions(n_c, flap_field["chord_spacing"])
        strip_xi = np.broadcast_to(base_xi, (rings.n_strips, n_c + 1))
    a0_arr = np.asarray(lattice.a0, dtype=np.float64)
    cp_frac = np.asarray(lattice.control_frac, dtype=np.float64)
    leg_next = None if lattice.leg_next is None else np.asarray(lattice.leg_next, dtype=bool)
    sc = rings.side_counts

    strip_maps: list[_ControlStripMap] = []
    row_set: set[int] = set()
    col_set: set[int] = set()
    hinge_pts_list: list[np.ndarray] = []

    for s in active_strip_ids:
        h = float(hinge_of[s])
        # Use the exact grid that determined the steady panel turns.
        xi_s = strip_xi[s]
        dx_s = np.diff(xi_s)
        xb_s = xi_s[:-1] + 0.25 * dx_s
        h_l, h_r = edge_hinge[s]

        H_l = np.asarray(flap_hinges[s][0], dtype=np.float64)
        H_r = np.asarray(flap_hinges[s][1], dtype=np.float64)
        hinge_pts_list.append(H_l)
        hinge_pts_list.append(H_r)

        fl, fr = far[s, 0], far[s, 1]
        p_fl = _far_hinge_pt(int(fl[0]), int(fl[1]), float(far_hinge[s, 0]))
        p_fr = _far_hinge_pt(int(fr[0]), int(fr[1]), float(far_hinge[s, 1]))
        ax_l = _unit_vec(H_r - (p_fl if p_fl is not None else H_l))
        ax_r = _unit_vec((p_fr if p_fr is not None else H_r) - H_l)
        f_cp = float(cp_frac[s])
        h_f = h_l + f_cp * (h_r - h_l)
        H_f = H_l + f_cp * (H_r - H_l)
        ax_f = _unit_vec(ax_l + f_cp * (ax_r - ax_l))
        claf_s = 1.0 if lattice.fixed_control_points else float(np.clip(a0_arr[s] / (2.0 * np.pi), CLAF_MIN, CLAF_MAX))

        p0 = s * n_c
        is_chain = (leg_next is not None) and bool(np.any(leg_next[p0 : p0 + n_c]))
        panels = p0 + np.arange(n_c)
        xc_s = xb_s + 0.5 * dx_s * claf_s
        cp_rot = panels[xc_s > h_f]
        row_set.update(cp_rot)

        # A side starts at this bound point and ends at the next one
        # or at the trailing edge. The two sides can cross different hinges.
        start_aft = xb_s[:, None] > edge_hinge[s]
        end_aft = np.vstack((start_aft[1:], [True, True]))
        col_set.update(panels[np.any(end_aft, axis=1)])
        # Match the two segment rows per side in the steady leg-force rules.
        # A straight leg starts aft or bends at the hinge. A chain can
        # have both segments aft of the hinge.
        aft_segment = end_aft if is_chain else ~start_aft
        leg_rows = [
            np.concatenate((side * n_p + panels[start_aft[:, side]],
                            (side + 2) * n_p + panels[aft_segment[:, side]]))
            for side in (0, 1)
        ]
        if is_chain:
            xm = np.empty(n_c)
            xm[:-1] = 0.5 * (xb_s[:-1] + xi_s[1:-1] + 0.25 * dx_s[1:])
            xm[-1] = xb_s[-1] + 0.5 * dx_s[-1]
            mid = xm[:, None]
            if leg_mid_frac is not None:
                common = leg_mid_frac[panels]
                mid = np.where(np.isfinite(common), common, mid)
            # The hinge replaces a mean-line node only on the crossing
            # segment. A shared chain can keep its common node instead.
            hinge_node = ~start_aft & end_aft
            if hinge_off is not None:
                hinge_node &= ~hinge_off[s]
            kink_rot = (mid > edge_hinge[s]) & ~hinge_node
            col_set.update(panels[np.any(kink_rot, axis=1)])
        else:
            # A straight leg uses the physical trailing edge as its bend
            # only when the bound point is aft of the local hinge.
            kink_rot = start_aft

        sn_r_rot: list[tuple[int, int]] = []
        sn_l_rot: list[tuple[int, int]] = []
        if sc is not None:
            for k, p in enumerate(panels):
                # The left side runs from aft to forward. The right side
                # runs from forward to aft. See _build_side_polylines.
                for side, slots in ((0, sn_l_rot), (1, sn_r_rot)):
                    count = int(sc[p, 1 - side])
                    if not count:
                        continue
                    if is_chain and kink_rot[k, side]:
                        slots.append((p, 0 if side else count - 1))
                    # At the closure a second node is the physical trailing
                    # edge. On a sealed straight side the return path uses
                    # that edge when the next bound point is aft.
                    if k == n_c - 1:
                        has_te = count == 2
                    else:
                        has_te = not is_chain and edge_hinge[s, side] != h and end_aft[k, side]
                    if has_te:
                        slots.append((p, count - 1 if side else 0))

        strip_maps.append(
            _ControlStripMap(
                strip=s,
                f_cp=f_cp,
                is_chain=is_chain,
                H_l=H_l,
                H_r=H_r,
                H_f=H_f,
                ax_l=ax_l,
                ax_r=ax_r,
                ax_f=ax_f,
                a_rot_panels=panels[start_aft[:, 0]],
                b_rot_panels=panels[start_aft[:, 1]],
                cp_rot_panels=cp_rot,
                akink_rot_panels=panels[kink_rot[:, 0]],
                bkink_rot_panels=panels[kink_rot[:, 1]],
                sn_right_rot=tuple(sn_r_rot),
                sn_left_rot=tuple(sn_l_rot),
                leg_norm_left_rot=leg_rows[0],
                leg_norm_right_rot=leg_rows[1],
            )
        )

    # Each corrected column depends on the return path to the closure.
    # Refresh the entire column before adding its new core difference.
    if rings._seal is not None:
        col_set.update(rings._seal.columns)
    moving_row_panels = np.array(sorted(row_set), dtype=np.int64)
    moving_col_panels = np.array(sorted(col_set), dtype=np.int64)
    col_mask = np.ones(n_p, dtype=bool)
    col_mask[moving_col_panels] = False
    fixed_col_panels = np.flatnonzero(col_mask)

    return _ControlRig(
        strips=strip_maps,
        dd_edges=dd_edges,
        rate_edges=rate_edges,
        moving_row_panels=moving_row_panels,
        moving_col_panels=moving_col_panels,
        fixed_col_panels=fixed_col_panels,
        deflections_vary=deflections_vary,
        hinge_points=np.vstack(hinge_pts_list),
        a0=np.asarray(lattice.a, dtype=np.float64).copy(),
        b0=np.asarray(lattice.b, dtype=np.float64).copy(),
        cp0=rings.cp.copy(),
        normal_bc0=rings.normal_bc.copy(),
        corners0=rings.corners.copy(),
        te_left0=rings.te_left.copy(),
        te_right0=rings.te_right.copy(),
        te_l_phys0=np.asarray(lattice.te_left, dtype=np.float64).copy(),
        te_r_phys0=np.asarray(lattice.te_right, dtype=np.float64).copy(),
        side_nodes0=None if rings.side_nodes is None else rings.side_nodes.copy(),
        a_kink0=np.asarray(lattice.a_kink, dtype=np.float64).copy(),
        b_kink0=np.asarray(lattice.b_kink, dtype=np.float64).copy(),
        leg_normal0=leg_normal0.copy(),
        ctrl_strip_coefs={} if ctrl_strip_coefs is None else ctrl_strip_coefs,
    )


def _check_control_names(lattice: VortexLattice, control_names: Sequence[str]) -> None:
    """Refuse control names that the lattice cannot move.

    Parameters
    ----------
    lattice : VortexLattice
        Lattice of the march.
    control_names : sequence of str
        Names of the moving control surfaces.

    Raises
    ------
    InputError
        If a name is unknown, if a control uses section mode, or if the
        lattice has no chordwise flap hinge geometry.
    """
    info_list = list(getattr(lattice, "control_info", []))
    known_names = {str(entry["name"]) for entry in info_list}
    mode_by_name: dict[str, set[str]] = {}
    for entry in info_list:
        mode_by_name.setdefault(str(entry["name"]), set()).add(str(entry["mode"]))

    for raw_name in control_names:
        if not isinstance(raw_name, str) or raw_name not in known_names:
            raise InputError(
                f"Unknown control surface {raw_name!r}; available controls: {sorted(known_names)}."
            )
        if mode_by_name.get(raw_name) != {"chordwise"}:
            raise InputError(
                f"Control surface {raw_name!r} uses section mode; moving control surfaces "
                "require a chordwise lattice (n_chord >= 2)."
            )

    flap_field = lattice.geom_cache.get("flap_field")
    flap_hinges = lattice.geom_cache.get("flap_hinges")
    if flap_field is None or not flap_hinges or lattice.a_kink is None or lattice.b_kink is None:
        raise InputError(
            "Lattice does not hold chordwise flap hinge geometry; build with n_chord >= 2."
        )


def _validate_control_names_and_extract_coefs(
    lattice: VortexLattice,
    rings: RingLattice,
    control_names: Sequence[str],
    *,
    increments: bool = False,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Validate *control_names* against *lattice* and return ``(hinge_of, ctrl_strip_coefs, delta0_by_name)``.

    With *increments* the base deflection of every strip is 0, so a control
    value is an increment over the built deflection of each surface (not an
    absolute deflection).
    """
    _check_control_names(lattice, control_names)
    flap_field = lattice.geom_cache["flap_field"]
    delta0_by_name = {str(e["name"]): float(e["deflection_rad"]) for e in lattice.control_info}
    n_s = rings.n_strips
    hinge_of = np.asarray(flap_field["hinge"], dtype=np.float64)
    # The reference chord and join are fixed. The mean of a sum of
    # commands is the sum of their means. Its time derivative therefore
    # uses the same weights as the angle (see lattice._strip_join_terms).
    ctrl_strip_coefs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    point = flap_field.get("point", {"coef": flap_field["strip_coef"], "built": flap_field.get("strip_built", {})})
    for cname in control_names:
        gain = np.empty((n_s, 4), dtype=np.float64)
        gain[:, :2] = flap_field["coef"].get(cname, 0.0)
        gain[:, 2] = flap_field["strip_coef"].get(cname, 0.0)
        gain[:, 3] = point["coef"].get(cname, 0.0)
        built = np.zeros_like(gain)
        if not increments:
            # Subtract the weighted built angle directly. Opposite signs
            # can give zero gain and a nonzero baseline at the same node.
            if cname in flap_field.get("strip_built", {}):
                built[:, :2] = flap_field["built"].get(cname, 0.0)
                built[:, 2] = flap_field["strip_built"][cname]
                built[:, 3] = point["built"][cname]
            else:
                built[:] = gain * delta0_by_name[cname]
        ctrl_strip_coefs[cname] = (gain, built)

    return hinge_of, ctrl_strip_coefs, delta0_by_name


def _build_dynamic_control_rig(
    lattice: VortexLattice,
    rings: RingLattice,
    leg_normal0: np.ndarray,
    control_names: Sequence[str],
    n_pts: int,
) -> tuple[_ControlRig | None, dict[str, float]]:
    """Build a :class:`_ControlRig` for step-by-step control evaluation over *n_pts* time points."""
    if not control_names:
        return None, {}
    hinge_of, ctrl_strip_coefs, delta0_by_name = _validate_control_names_and_extract_coefs(
        lattice, rings, control_names,
    )
    n_s = rings.n_strips
    active_strip_ids = [
        s
        for s in range(n_s)
        if np.isfinite(hinge_of[s])
        and any(np.any(gain[s]) or np.any(built[s]) for gain, built in ctrl_strip_coefs.values())
    ]
    if not active_strip_ids:
        return None, delta0_by_name
    dd_edges = np.zeros((n_pts, n_s, 4), dtype=np.float64)
    rate_edges = np.zeros_like(dd_edges)
    rig = _assemble_control_rig(
        lattice,
        rings,
        leg_normal0,
        active_strip_ids,
        dd_edges,
        rate_edges,
        deflections_vary=True,
        ctrl_strip_coefs=ctrl_strip_coefs,
    )
    return rig, delta0_by_name


def _check_control_command_limit(
    lattice: VortexLattice,
    name: str,
    values: Sequence[float] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    *,
    increments: bool = False,
) -> None:
    """Refuse a commanded deflection above the control limit with :class:`InputError`.

    The limit is ``MAX_CONTROL_DEFLECTION_DEG`` [deg], the limit of a built
    deflection (:func:`ventorum.geometry.controls.validate_controls`). Each
    physical control with the name *name* is checked. With *increments* the
    checked deflection [rad] is the built deflection of that control plus
    the value; else it is the value.

    Parameters
    ----------
    lattice : VortexLattice
        Lattice with the ``control_info`` of the physical controls.
    name : str
        Control name.
    values : array_like
        Commanded values [rad], one per time.
    time : array_like
        Times [s] of *values*.
    increments : bool, optional
        True when the values are increments over the built deflections.
    """
    limit = math.radians(MAX_CONTROL_DEFLECTION_DEG) + 1.0e-12
    vals = np.atleast_1d(np.asarray(values, dtype=np.float64))
    times = np.atleast_1d(np.asarray(time, dtype=np.float64))
    for entry in getattr(lattice, "control_info", []):
        if str(entry["name"]) != name:
            continue
        total = vals + float(entry["deflection_rad"]) if increments else vals
        over = np.flatnonzero(np.abs(total) > limit)
        if over.size:
            k = int(over[0])
            raise InputError(
                f"Surface {entry['surface']!r}, control {name!r}: commanded deflection magnitude must be "
                f"<= {MAX_CONTROL_DEFLECTION_DEG:g} deg, got {math.degrees(float(total[k])):.2f} deg "
                f"at t = {float(times[k]):.6g} s."
            )


def _build_control_rig(
    lattice: VortexLattice,
    rings: RingLattice,
    leg_normal0: np.ndarray,
    controls: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None,
    time: np.ndarray,
    dt_val: float,
    notes: list[str] | None = None,
    *,
    increments: bool = False,
) -> tuple[_ControlRig | None, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Validate and sample *controls*, returning ``(rig, ctrl_arrs, ctrl_dots)``.

    With *increments* the values are increments over the built deflection of
    each surface (see :func:`_validate_control_names_and_extract_coefs`).
    """
    if controls is None:
        return None, {}, {}
    if not isinstance(controls, Mapping):
        raise InputError(f"controls must be a mapping from control name to deflection history, got {type(controls).__name__}.")
    if len(controls) == 0:
        return None, {}, {}

    control_names = list(controls.keys())
    hinge_of, ctrl_strip_coefs, _ = _validate_control_names_and_extract_coefs(
        lattice, rings, control_names, increments=increments,
    )

    ctrl_arrs: dict[str, np.ndarray] = {}
    ctrl_dots: dict[str, np.ndarray] = {}
    for raw_name, spec in controls.items():
        arr, dot = _sample_motion(spec, time, dt_val, f"controls[{raw_name!r}]", notes)
        ctrl_arrs[raw_name] = arr
        ctrl_dots[raw_name] = dot

    n_pts = int(time.size)
    n_s = rings.n_strips
    dd_edges = np.zeros((n_pts, n_s, 4), dtype=np.float64)
    rate_edges = np.zeros_like(dd_edges)
    for s in range(n_s):
        if not np.isfinite(hinge_of[s]):
            continue
        for cname, arr in ctrl_arrs.items():
            gain, built = ctrl_strip_coefs[cname]
            if not np.any(gain[s]) and not np.any(built[s]):
                continue
            dd_edges[:, s] += arr[:, None] * gain[s] - built[s]
            rate_edges[:, s] += ctrl_dots[cname][:, None] * gain[s]

    active_strip_ids = [
        s
        for s in range(n_s)
        if np.isfinite(hinge_of[s])
        and (bool(np.any(dd_edges[:, s, :] != 0.0)) or bool(np.any(rate_edges[:, s, :] != 0.0)))
    ]
    if not active_strip_ids:
        return None, ctrl_arrs, ctrl_dots

    deflections_vary = any(
        not np.all(dd_edges[:, s, :] == dd_edges[0, s, :]) for s in active_strip_ids
    )
    rig = _assemble_control_rig(
        lattice,
        rings,
        leg_normal0,
        active_strip_ids,
        dd_edges,
        rate_edges,
        deflections_vary=deflections_vary,
        ctrl_strip_coefs=ctrl_strip_coefs,
    )
    return rig, ctrl_arrs, ctrl_dots


def _deform_body_geometry(
    rig: _ControlRig,
    lattice: VortexLattice,
    rings: RingLattice,
    dd_step: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return deformed body-frame geometry arrays for incremental deflections *dd_step* [rad]."""
    n_c = rings.n_chord
    a_b = rig.a0.copy()
    b_b = rig.b0.copy()
    cp_b = rig.cp0.copy()
    normal_bc_b = rig.normal_bc0.copy()
    corners_b = rig.corners0.copy()
    te_left_b = rig.te_left0.copy()
    te_right_b = rig.te_right0.copy()
    te_l_phys_b = rig.te_l_phys0.copy()
    te_r_phys_b = rig.te_r_phys0.copy()
    side_nodes_b = None if rig.side_nodes0 is None else rig.side_nodes0.copy()
    a_kink_b = rig.a_kink0.copy()
    b_kink_b = rig.b_kink0.copy()
    leg_normal_b = rig.leg_normal0.copy()

    for st in rig.strips:
        s = st.strip
        dd_l = float(dd_step[s, 0])
        dd_r = float(dd_step[s, 1])
        dd_f = float(dd_step[s, 2])
        dd_p = float(dd_step[s, 3])
        if dd_l == 0.0 and dd_r == 0.0 and dd_f == 0.0 and dd_p == 0.0:
            continue

        p0 = s * n_c
        p_te = p0 + n_c - 1
        # The last bound point can stay ahead of one edge hinge. Extend
        # the line from that point to the moved trailing edge as in rings.
        scale = rings.te_extension_fraction / 0.75

        if dd_l != 0.0:
            a_b[st.a_rot_panels] = _rodrigues_pts(a_b[st.a_rot_panels], st.H_l, st.ax_l, dd_l)
            te_l_phys_b[s] = _rodrigues_pts(te_l_phys_b[s], st.H_l, st.ax_l, dd_l)
            te_left_b[s] = te_l_phys_b[s] + scale * (te_l_phys_b[s] - a_b[p_te])
        if dd_r != 0.0:
            b_b[st.b_rot_panels] = _rodrigues_pts(b_b[st.b_rot_panels], st.H_r, st.ax_r, dd_r)
            te_r_phys_b[s] = _rodrigues_pts(te_r_phys_b[s], st.H_r, st.ax_r, dd_r)
            te_right_b[s] = te_r_phys_b[s] + scale * (te_r_phys_b[s] - b_b[p_te])

        corners_b[p0:p0 + n_c, 0] = a_b[p0:p0 + n_c]
        corners_b[p0:p0 + n_c, 1] = b_b[p0:p0 + n_c]
        for k in range(n_c - 1):
            p = p0 + k
            corners_b[p, 2] = b_b[p + 1]
            corners_b[p, 3] = a_b[p + 1]
        corners_b[p_te, 2] = te_right_b[s]
        corners_b[p_te, 3] = te_left_b[s]

        rows = st.cp_rot_panels
        if dd_p != 0.0:
            cp_b[rows] = _rodrigues_pts(cp_b[rows], st.H_f, st.ax_f, dd_p)
        if dd_f != 0.0:
            normal_bc_b[rows] = _rodrigues_dirs(normal_bc_b[rows], st.ax_f, dd_f)

        if not st.is_chain:
            # An edge without a turn keeps its nodes, also those of a joint of different chords.
            if dd_l != 0.0:
                a_kink_b[st.akink_rot_panels] = te_l_phys_b[s]
            if dd_r != 0.0:
                b_kink_b[st.bkink_rot_panels] = te_r_phys_b[s]
        else:
            if dd_l != 0.0:
                for p in st.akink_rot_panels:
                    a_kink_b[p] = _rodrigues_pts(a_kink_b[p], st.H_l, st.ax_l, dd_l)
            if dd_r != 0.0:
                for p in st.bkink_rot_panels:
                    b_kink_b[p] = _rodrigues_pts(b_kink_b[p], st.H_r, st.ax_r, dd_r)
        if side_nodes_b is not None:
            if dd_r != 0.0:
                for p, slot in st.sn_right_rot:
                    side_nodes_b[p, 0, slot] = _rodrigues_pts(side_nodes_b[p, 0, slot], st.H_r, st.ax_r, dd_r)
            if dd_l != 0.0:
                for p, slot in st.sn_left_rot:
                    side_nodes_b[p, 1, slot] = _rodrigues_pts(side_nodes_b[p, 1, slot], st.H_l, st.ax_l, dd_l)

        if dd_l != 0.0:
            rows = st.leg_norm_left_rot
            leg_normal_b[rows] = _rodrigues_dirs(leg_normal_b[rows], st.ax_l, dd_l)
        if dd_r != 0.0:
            rows = st.leg_norm_right_rot
            leg_normal_b[rows] = _rodrigues_dirs(leg_normal_b[rows], st.ax_r, dd_r)

    if side_nodes_b is not None:
        # Unused slots follow their padding corner, as in build_ring_lattice.
        for slot in range(side_nodes_b.shape[2]):
            for side, corner in ((0, 2), (1, 0)):
                unused = rings.side_counts[:, side] <= slot
                side_nodes_b[unused, side, slot] = corners_b[unused, corner]

    return (
        a_b,
        b_b,
        cp_b,
        normal_bc_b,
        corners_b,
        te_left_b,
        te_right_b,
        te_l_phys_b,
        te_r_phys_b,
        side_nodes_b,
        a_kink_b,
        b_kink_b,
        leg_normal_b,
    )


def _ring_check_points(corners: np.ndarray, side_nodes: np.ndarray | None) -> np.ndarray:
    """Return the ring corners and side nodes [m] as an ``(n, 3)`` array for the ground check.

    The ring lattice extends aft of the trailing edge, so a ring corner can
    reach the ground before the lattice nodes do.
    """
    pts = [np.asarray(corners, dtype=np.float64).reshape(-1, 3)]
    if side_nodes is not None:
        pts.append(np.asarray(side_nodes, dtype=np.float64).reshape(-1, 3))
    return np.vstack(pts)


def _compute_flap_velocities(
    rig: _ControlRig,
    lattice: VortexLattice,
    rings: RingLattice,
    rate_step: np.ndarray,
    a_b: np.ndarray,
    b_b: np.ndarray,
    cp_b: np.ndarray,
    te_l_phys_b: np.ndarray,
    te_r_phys_b: np.ndarray,
    a_kink_b: np.ndarray,
    b_kink_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return body-frame flap velocities ``(v_cp_b, v_load_b, v_te_b)`` [m/s] from hinge rates."""
    n_p = rings.n_panels
    n_s = rings.n_strips
    v_cp_b = np.zeros((n_p, 3), dtype=np.float64)
    v_a_b = np.zeros((n_p, 3), dtype=np.float64)
    v_b_b = np.zeros((n_p, 3), dtype=np.float64)
    v_te_l_b = np.zeros((n_s, 3), dtype=np.float64)
    v_te_r_b = np.zeros((n_s, 3), dtype=np.float64)
    v_a_kink_b = np.zeros((n_p, 3), dtype=np.float64)
    v_b_kink_b = np.zeros((n_p, 3), dtype=np.float64)

    for st in rig.strips:
        s = st.strip
        r_l = float(rate_step[s, 0])
        r_r = float(rate_step[s, 1])
        r_f = float(rate_step[s, 2])
        if r_l == 0.0 and r_r == 0.0 and r_f == 0.0:
            continue

        if r_f != 0.0:
            w_f = r_f * st.ax_f
            for p in st.cp_rot_panels:
                v_cp_b[p] = cross3(w_f, cp_b[p] - st.H_f)
        if r_l != 0.0:
            w_l = r_l * st.ax_l
            v_a_b[st.a_rot_panels] = cross3(w_l[None, :], a_b[st.a_rot_panels] - st.H_l[None, :])
            v_te_l_b[s] = cross3(w_l, te_l_phys_b[s] - st.H_l)
            if not st.is_chain:
                v_a_kink_b[st.akink_rot_panels] = v_te_l_b[s]
            else:
                for p in st.akink_rot_panels:
                    v_a_kink_b[p] = cross3(w_l, a_kink_b[p] - st.H_l)
        if r_r != 0.0:
            w_r = r_r * st.ax_r
            v_b_b[st.b_rot_panels] = cross3(w_r[None, :], b_b[st.b_rot_panels] - st.H_r[None, :])
            v_te_r_b[s] = cross3(w_r, te_r_phys_b[s] - st.H_r)
            if not st.is_chain:
                v_b_kink_b[st.bkink_rot_panels] = v_te_r_b[s]
            else:
                for p in st.bkink_rot_panels:
                    v_b_kink_b[p] = cross3(w_r, b_kink_b[p] - st.H_r)

    p_strip = rings.panel_strip
    f_p = np.asarray(lattice.cp_frac, dtype=np.float64)[p_strip][:, None]
    v_mid_b = (1.0 - f_p) * v_a_b + f_p * v_b_b
    v_a_te_p = v_te_l_b[p_strip]
    v_b_te_p = v_te_r_b[p_strip]
    if lattice.leg_next is None:
        v_a_e, v_b_e = v_a_te_p, v_b_te_p
    else:
        v_a_e, v_b_e = chain_ends(v_a_b, v_b_b, v_a_te_p, v_b_te_p, lattice.leg_next)
    v_leg_start = np.vstack([v_a_kink_b, v_b_b, v_a_e, v_b_kink_b])
    v_leg_end = np.vstack([v_a_b, v_b_kink_b, v_a_kink_b, v_b_e])
    v_load_b = np.vstack([v_mid_b, 0.5 * (v_leg_start + v_leg_end)])
    f_s = np.asarray(lattice.cp_frac, dtype=np.float64)[:, None]
    v_te_b = (1.0 - f_s) * v_te_l_b + f_s * v_te_r_b
    return v_cp_b, v_load_b, v_te_b


def _update_bound_influence_blocks(
    A_bb_real: np.ndarray,
    rig: _ControlRig,
    cp_b: np.ndarray,
    normal_bc_b: np.ndarray,
    corners_b: np.ndarray,
    side_nodes_b: np.ndarray | None,
    side_counts: np.ndarray | None,
    rc_ring: np.ndarray | float,
    *,
    backend: str | None,
) -> None:
    """Update only the moving rows and columns of *A_bb_real* [1/m] in place."""
    c_m = rig.moving_col_panels
    r_m = rig.moving_row_panels
    c_f = rig.fixed_col_panels
    sn_cm = None if side_nodes_b is None else side_nodes_b[c_m]
    sc_cm = None if side_counts is None else side_counts[c_m]
    A_bb_real[:, c_m] = ring_normal_influence(
        cp_b,
        normal_bc_b,
        corners_b[c_m],
        _slice_rc_sub(rc_ring, None, c_m),
        side_nodes=sn_cm,
        side_counts=sc_cm,
        backend=backend,
    )
    if r_m.size > 0 and c_f.size > 0:
        sn_cf = None if side_nodes_b is None else side_nodes_b[c_f]
        sc_cf = None if side_counts is None else side_counts[c_f]
        A_bb_real[np.ix_(r_m, c_f)] = ring_normal_influence(
            cp_b[r_m],
            normal_bc_b[r_m],
            corners_b[c_f],
            _slice_rc_sub(rc_ring, r_m, c_f),
            side_nodes=sn_cf,
            side_counts=sc_cf,
            backend=backend,
        )


def _deduplicate_load_points(
    P_load_b: np.ndarray,
    rc_load_ring: np.ndarray | float,
    rc_load_wake: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unique_idx, inv_idx)`` merging coincident load points when target cores do not vary."""
    n_eval = P_load_b.shape[0]
    if np.ndim(rc_load_ring) == 2 or np.ndim(rc_load_wake) == 2 or n_eval == 0:
        idx = np.arange(n_eval, dtype=np.int64)
        return idx, idx

    fast = _deduplicate_load_points_fast(P_load_b)
    if fast is not None:
        return fast
    return _deduplicate_load_points_loop(P_load_b)


def _deduplicate_load_points_fast(P_load_b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return merged load-point indices when every integer bucket holds one point value.

    The loop merges a point only with a candidate of its own integer
    bucket. When all points of a bucket are equal, every pair passes its
    tolerance test, so the merged classes are exactly the buckets, in first
    occurrence order. Return None when any bucket holds two different
    points, so that the caller keeps the loop and its tolerance test.

    Parameters
    ----------
    P_load_b : numpy.ndarray
        Load-point coordinates [m], shape ``(n, 3)``.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(unique_idx, inv_idx)``, or None when the fast path does not apply.
    """
    if not np.all(np.isfinite(P_load_b)):
        return None
    scale = max(float(np.max(np.abs(P_load_b))), 1.0)
    keys = np.rint(P_load_b * (1.0 / (1.0e-11 * scale))).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    if first.size != P_load_b.shape[0]:
        order = np.lexsort((np.arange(inverse.size), inverse))
        points = P_load_b[order]
        buckets = inverse[order]
        same_bucket = buckets[1:] == buckets[:-1]
        bit_same = np.all(points[1:] == points[:-1], axis=1)
        if np.any(same_bucket & ~bit_same):
            return None
    by_first = np.argsort(first)
    rank = np.empty(by_first.size, dtype=np.int64)
    rank[by_first] = np.arange(by_first.size, dtype=np.int64)
    return first[by_first].astype(np.int64), rank[inverse]


def _deduplicate_load_points_loop(P_load_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return merged load-point indices with the tolerance loop of one integer bucket.

    Parameters
    ----------
    P_load_b : numpy.ndarray
        Load-point coordinates [m], shape ``(n, 3)``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(unique_idx, inv_idx)``.
    """
    n_eval = P_load_b.shape[0]
    unique_idx: list[int] = []
    inv_idx = np.empty(n_eval, dtype=np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    scale = max(float(np.max(np.abs(P_load_b))), 1.0)
    tol = 1.0e-13 * scale
    inv_grid = 1.0 / (1.0e-11 * scale)

    for i in range(n_eval):
        pt = P_load_b[i]
        key = (int(round(pt[0] * inv_grid)), int(round(pt[1] * inv_grid)), int(round(pt[2] * inv_grid)))
        found = -1
        cand = buckets.get(key)
        if cand is not None:
            for u_pos in cand:
                rep = P_load_b[unique_idx[u_pos]]
                if abs(pt[0] - rep[0]) <= tol and abs(pt[1] - rep[1]) <= tol and abs(pt[2] - rep[2]) <= tol:
                    found = u_pos
                    break
        if found >= 0:
            inv_idx[i] = found
        else:
            u_pos = len(unique_idx)
            unique_idx.append(i)
            inv_idx[i] = u_pos
            buckets.setdefault(key, []).append(u_pos)

    return np.asarray(unique_idx, dtype=np.int64), inv_idx


def _wake_age_contraction(V: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Contract a wake-influence tensor with the shed strengths by wake age.

    Equivalent to ``np.einsum("rmsi,rs->mi", V, gamma)`` but one three-index
    contraction per last-axis component. numpy uses a fast path for the
    three-index pattern and a generic loop for the four-index one, and the
    generic loop dominates the stationary time march. Each output element is
    the sum of the same products in the same order (over ``r`` then ``s``),
    so the result differs only by floating-point round-off.

    Parameters
    ----------
    V : numpy.ndarray
        Wake influence of shape ``(n_age, n_points, n_strips, 3)``
        [m/s per (m^2/s)].
    gamma : numpy.ndarray
        Shed ring strength of each wake row, shape ``(n_age, n_strips)``
        [m^2/s].

    Returns
    -------
    numpy.ndarray
        Induced velocity of shape ``(n_points, 3)`` [m/s].
    """
    n_points = V.shape[1]
    n_comp = V.shape[3]
    out = np.empty((n_points, n_comp), dtype=np.result_type(V.dtype, gamma.dtype))
    for i in range(n_comp):
        out[:, i] = np.einsum("rms,rs->m", V[..., i], gamma)
    return out


def _concat_ring_rc(rc: np.ndarray | float, n_rings: int) -> np.ndarray | float:
    """Return core radii [m] of a ring set followed by its ground images.

    The image rings use the same cores as the real rings, so the radii are
    repeated along the ring axis. A prepared core expands its strip block to
    *n_rings* columns first.

    Parameters
    ----------
    rc : numpy.ndarray or float
        Core radius [m], scalar, 1-D or 2-D, or a prepared core.
    n_rings : int
        Number of real rings in the call.

    Returns
    -------
    numpy.ndarray or float
        Core radius for the doubled ring set.
    """
    if isinstance(rc, _PreparedRingCore):
        rc = rc.numpy_radii(n_rings)
    if np.ndim(rc) == 0:
        return rc
    arr = np.asarray(rc, dtype=np.float64)
    return np.concatenate([arr, arr], axis=-1)


def _ring_velocity_sum_pair(
    P: np.ndarray,
    corners: np.ndarray,
    img_corners: np.ndarray,
    rc: np.ndarray | float,
    gamma: np.ndarray,
    *,
    side_nodes: np.ndarray | None = None,
    img_side_nodes: np.ndarray | None = None,
    side_counts: np.ndarray | None = None,
    backend: str | None = None,
) -> np.ndarray:
    """Sum real ring velocities minus ground-image ring velocities in one kernel call.

    Concatenate the real corners and the image corners and give the image
    rings the negated strengths. One kernel call then returns the same sum
    as the subtraction of the two separate kernel results, up to the order
    of the accumulation (floating-point round-off).

    Parameters
    ----------
    P : numpy.ndarray
        Evaluation points [m], shape ``(M, 3)``.
    corners : numpy.ndarray
        Real ring corners [m], shape ``(N, 4, 3)``.
    img_corners : numpy.ndarray
        Ground-image ring corners [m], shape ``(N, 4, 3)``.
    rc : numpy.ndarray or float
        Core radius [m], scalar, shape ``(N,)`` or shape ``(M, N)``.
    gamma : numpy.ndarray
        Ring circulations [m^2/s], shape ``(N,)``.
    side_nodes : numpy.ndarray or None, optional
        Intermediate side-edge nodes of the real rings [m], shape ``(N, 2, K, 3)``.
    img_side_nodes : numpy.ndarray or None, optional
        Intermediate side-edge nodes of the image rings [m], same shape.
    side_counts : numpy.ndarray or None, optional
        Active node counts [-], shape ``(N, 2)``.
    backend : str or None, optional
        ``"auto"``, ``"tenuon"``, ``"numba"`` or ``"numpy"``.

    Returns
    -------
    numpy.ndarray
        Real-minus-image induced velocity [m/s], shape ``(M, 3)``.
    """
    side_all = None if side_nodes is None else np.concatenate([side_nodes, img_side_nodes], axis=0)
    counts_all = None if side_counts is None else np.concatenate([side_counts, side_counts], axis=0)
    return _ring_velocity_sum(
        P,
        np.concatenate([corners, img_corners], axis=0),
        _concat_ring_rc(rc, corners.shape[0]),
        np.concatenate([gamma, -gamma]),
        side_nodes=side_all,
        side_counts=counts_all,
        backend=backend,
    )


def _bound_velocity_at(
    P: np.ndarray,
    corners: np.ndarray,
    side_nodes: np.ndarray | None,
    side_counts: np.ndarray | None,
    gamma: np.ndarray,
    rc_ring: np.ndarray | float,
    *,
    ground: GroundPlane | None,
    backend: str | None,
    image_only: bool = False,
) -> np.ndarray:
    """Return induced velocity [m/s] at *P* from bound rings (and optional ground images)."""
    m = P.shape[0]
    v_out = np.zeros((m, 3), dtype=np.float64)
    img_corners = None if ground is None else ground.reflect_points(corners)
    img_sn = None if (ground is None or side_nodes is None) else ground.reflect_points(side_nodes)
    for i0 in range(0, m, _LOAD_POINT_CHUNK):
        i1 = min(m, i0 + _LOAD_POINT_CHUNK)
        Pc = P[i0:i1]
        rc_c = _slice_rc_rows(rc_ring, i0, i1)
        if img_corners is None:
            if not image_only:
                v_out[i0:i1] += _ring_velocity_sum(
                    Pc, corners, rc_c, gamma, side_nodes=side_nodes, side_counts=side_counts, backend=backend,
                )
        elif image_only:
            v_out[i0:i1] -= _ring_velocity_sum(
                Pc, img_corners, rc_c, gamma, side_nodes=img_sn, side_counts=side_counts, backend=backend,
            )
        else:
            v_out[i0:i1] += _ring_velocity_sum_pair(
                Pc,
                corners,
                img_corners,
                rc_c,
                gamma,
                side_nodes=side_nodes,
                img_side_nodes=img_sn,
                side_counts=side_counts,
                backend=backend,
            )
    return v_out


def _fused_normal_sum(
    P: np.ndarray,
    normals: np.ndarray,
    corners: np.ndarray,
    gamma: np.ndarray,
    rc: _PreparedRingCore | np.ndarray | float,
) -> np.ndarray:
    """Return ``sum_j gamma_j (v_ij . n_i)`` with the fused Numba ring kernel.

    Straight rings only. The kernel accumulates the normal influence per
    evaluation point, so it never writes the ``(M, N)`` influence matrix.

    Parameters
    ----------
    P : numpy.ndarray
        Evaluation points [m], shape ``(M, 3)``.
    normals : numpy.ndarray
        Unit normal vectors at *P* [-], shape ``(M, 3)``.
    corners : numpy.ndarray
        Ring corner coordinates [m], shape ``(N, 4, 3)``.
    gamma : numpy.ndarray
        Ring circulations [m^2/s], shape ``(N,)``.
    rc : _PreparedRingCore, numpy.ndarray or float
        Core radius [m], scalar, shape ``(N,)`` or shape ``(M, N)``, or an
        internal prepared core that reuses its packed squares [m^2].

    Returns
    -------
    numpy.ndarray
        Strength-weighted normal velocity [m/s], shape ``(M,)``.
    """
    m, n = P.shape[0], corners.shape[0]
    if isinstance(rc, _PreparedRingCore):
        if rc.packed is None:
            rc.packed = _ring_nb.pack_rc2(rc.rc, m, n)
        rc2, rc_is_2d = rc.packed
    else:
        rc2, rc_is_2d = _ring_nb.pack_rc2(rc, m, n)
    return _ring_nb.ring_normal_sum_kernel(
        np.ascontiguousarray(P),
        np.ascontiguousarray(normals),
        np.ascontiguousarray(corners),
        np.ascontiguousarray(gamma),
        rc2,
        rc_is_2d,
    )


def _wake_normal_rhs(
    cp: np.ndarray,
    normal_bc: np.ndarray,
    wake_corners: np.ndarray,
    wake_gamma: np.ndarray,
    n_active: int,
    rc_wake: np.ndarray | float,
    *,
    ground: GroundPlane | None,
    backend: str | None,
    core_cache: _WakeCoreCache | None = None,
) -> np.ndarray:
    """Return wake normal velocity [m/s] at *cp* from the first *n_active* wake rows."""
    if core_cache is None:
        core_cache = _WakeCoreCache(wake_corners.shape[1], backend)
    vn = np.zeros(cp.shape[0], dtype=np.float64)
    chosen_rb = _ring_backend(backend)
    if n_active > 0 and ground is None and chosen_rb in ("numba", "tenuon"):
        # Straight rings, no ground: one fused kernel call over all active
        # rows. It accumulates gamma_j (v_ij . n_i) per point, so the
        # (M, N) influence matrix is never written.
        wc = wake_corners[:n_active].reshape(-1, 4, 3)
        wg = wake_gamma[:n_active].ravel()
        rc_c = core_cache.get(rc_wake, n_active, 0, cp.shape[0])
        if chosen_rb == "tenuon":
            from ventorum.aero import vortex_ring_tenuon as _ring_tn

            if rc_c.packed is None:
                rc_c.packed = _ring_tn.pack_rc2(rc_c.rc, cp.shape[0], wc.shape[0])
            vn += _ring_tn.ring_normal_sum_tenuon(cp, normal_bc, wc, wg, rc_c.packed[0])
        else:
            vn += _fused_normal_sum(cp, normal_bc, wc, wg, rc_c)
        return vn
    for r0 in range(0, n_active, _WAKE_ROW_CHUNK):
        r1 = min(n_active, r0 + _WAKE_ROW_CHUNK)
        n_chunk = r1 - r0
        wc = wake_corners[r0:r1].reshape(-1, 4, 3)
        wg = wake_gamma[r0:r1].ravel()
        rc_c = core_cache.get(rc_wake, n_chunk, 0, cp.shape[0])
        if ground is None:
            vn += ring_normal_influence(cp, normal_bc, wc, rc_c, backend=backend) @ wg
        else:
            # One call for the real rings and the image rings with negated
            # strengths. The image rings have the same strip radii in the same
            # order, so the prepared core of the real rings serves both.
            wc_all = np.concatenate([wc, ground.reflect_points(wc)], axis=0)
            wg_all = np.concatenate([wg, -wg])
            vn += ring_normal_influence(cp, normal_bc, wc_all, rc_c, backend=backend) @ wg_all
    return vn


def _wake_velocity_at(
    P: np.ndarray,
    wake_corners: np.ndarray,
    wake_gamma: np.ndarray,
    n_active: int,
    rc_wake: np.ndarray | float,
    *,
    ground: GroundPlane | None,
    backend: str | None,
    core_cache: _WakeCoreCache | None = None,
) -> np.ndarray:
    """Return wake induced velocity [m/s] at *P* from the first *n_active* wake rows."""
    if core_cache is None:
        core_cache = _WakeCoreCache(wake_corners.shape[1], backend)
    m = P.shape[0]
    v_out = np.zeros((m, 3), dtype=np.float64)
    if n_active > 0 and ground is None and _ring_backend(backend) in ("numba", "tenuon"):
        # Numba, straight rings, no ground: one ring kernel call over all
        # active rows. The prepared core repeats over the rows, so the chunk
        # loop would only add kernel launches.
        wc = wake_corners[:n_active].reshape(-1, 4, 3)
        wg = wake_gamma[:n_active].ravel()
        for i0 in range(0, m, _LOAD_POINT_CHUNK):
            i1 = min(m, i0 + _LOAD_POINT_CHUNK)
            rc_c = core_cache.get(rc_wake, n_active, i0, i1)
            v_out[i0:i1] += _ring_velocity_sum(P[i0:i1], wc, rc_c, wg, backend=backend)
        return v_out
    for r0 in range(0, n_active, _WAKE_ROW_CHUNK):
        r1 = min(n_active, r0 + _WAKE_ROW_CHUNK)
        n_chunk = r1 - r0
        wc = wake_corners[r0:r1].reshape(-1, 4, 3)
        wg = wake_gamma[r0:r1].ravel()
        wc_img = None if ground is None else ground.reflect_points(wc)
        for i0 in range(0, m, _LOAD_POINT_CHUNK):
            i1 = min(m, i0 + _LOAD_POINT_CHUNK)
            Pc = P[i0:i1]
            rc_c = core_cache.get(rc_wake, n_chunk, i0, i1)
            if wc_img is None:
                v_out[i0:i1] += _ring_velocity_sum(Pc, wc, rc_c, wg, backend=backend)
            else:
                # The image rings repeat the strip radii of the real rings, so
                # the prepared core of the real rings serves the doubled set.
                v_out[i0:i1] += _ring_velocity_sum(
                    Pc,
                    np.concatenate([wc, wc_img], axis=0),
                    rc_c,
                    np.concatenate([wg, -wg]),
                    backend=backend,
                )
    return v_out


def _resolve_six_axis_motion(
    z: Sequence[float] | np.ndarray | Callable[[float], float] | None,
    theta: Sequence[float] | np.ndarray | Callable[[float], float] | None,
    motion: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None,
    time: np.ndarray,
    dt_val: float,
    notes: list[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Validate and sample the six rigid-body motion axes and their time derivatives."""
    if motion is not None and not isinstance(motion, Mapping):
        raise InputError(f"motion must be a mapping from axis name to history, got {type(motion).__name__}.")
    m_map: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] = {} if motion is None else motion

    for key in m_map:
        if key not in _MOTION_AXES:
            raise InputError(f"Unknown motion axis {key!r}; allowed axes are {_MOTION_AXES}.")
    if z is not None and "z" in m_map:
        raise InputError("Motion axis 'z' cannot be set in both z and motion.")
    if theta is not None and "pitch" in m_map:
        raise InputError("Motion axis 'pitch' cannot be set in both theta and motion.")

    n_pts = int(time.size)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for axis in _MOTION_AXES:
        if axis == "z" and z is not None:
            out[axis] = _sample_motion(z, time, dt_val, "z", notes)
        elif axis == "pitch" and theta is not None:
            out[axis] = _sample_motion(theta, time, dt_val, "theta", notes)
        elif axis in m_map:
            out[axis] = _sample_motion(m_map[axis], time, dt_val, axis, notes)
        else:
            out[axis] = (np.zeros(n_pts, dtype=np.float64), np.zeros(n_pts, dtype=np.float64))
    return out


def _build_body_load_geometry(
    lattice: VortexLattice,
    rings: RingLattice,
    rp: np.ndarray,
    a_b: np.ndarray,
    b_b: np.ndarray,
    corners_b: np.ndarray,
    te_l_phys_b: np.ndarray,
    te_r_phys_b: np.ndarray,
    side_nodes_b: np.ndarray | None,
    a_kink_b: np.ndarray | None,
    b_kink_b: np.ndarray | None,
    leg_normal_b: np.ndarray,
    rc_load_ring: np.ndarray | float,
    rc_load_wake: np.ndarray | float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | float,
    np.ndarray | float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Build body-frame Kutta-Joukowski, TE-correction and apparent-mass geometry."""
    n_p = rings.n_panels
    p_strip = rings.panel_strip
    f_p = np.asarray(lattice.cp_frac, dtype=np.float64)[p_strip][:, None]
    mid_b = a_b + f_p * (b_b - a_b)
    l_vec_b = b_b - a_b

    start_l_b, start_r_b = wake_start_points(lattice, te_l_phys_b, te_r_phys_b)
    a_te_p = start_l_b[p_strip]
    b_te_p = start_r_b[p_strip]
    if a_kink_b is None:
        leg_start = np.vstack([a_te_p, b_b])
        leg_end = np.vstack([a_b, b_te_p])
    else:
        if lattice.leg_next is None:
            a_e, b_e = a_te_p, b_te_p
        else:
            a_e, b_e = chain_ends(a_b, b_b, a_te_p, b_te_p, lattice.leg_next)
        leg_start = np.vstack([a_kink_b, b_b, a_e, b_kink_b])
        leg_end = np.vstack([a_b, b_kink_b, a_kink_b, b_e])

    leg_mid_b = 0.5 * (leg_start + leg_end)
    leg_vec_b = leg_end - leg_start
    P_load_b = np.vstack([mid_b, leg_mid_b])
    seg_vec_b = np.vstack([l_vec_b, leg_vec_b])
    seg_normal_b = np.vstack([np.zeros((n_p, 3), dtype=np.float64), leg_normal_b])
    arm_b = P_load_b - rp[None, :]

    load_unique_idx, load_inv_idx = _deduplicate_load_points(P_load_b, rc_load_ring, rc_load_wake)
    P_load_u_b = P_load_b[load_unique_idx]
    arm_u_b = arm_b[load_unique_idx]
    rc_load_u_ring = rc_load_ring[load_unique_idx] if np.ndim(rc_load_ring) == 2 else rc_load_ring
    rc_load_u_wake = rc_load_wake[load_unique_idx] if np.ndim(rc_load_wake) == 2 else rc_load_wake

    l_te_b = start_r_b - start_l_b
    p_te_b = start_l_b + np.asarray(lattice.cp_frac, dtype=np.float64)[:, None] * l_te_b
    arm_te_b = p_te_b - rp[None, :]

    area_vec_b, ring_centroid_b, area_moment_vec_b = _physical_ring_areas_from_arrays(
        corners_b,
        te_l_phys_b,
        te_r_phys_b,
        rings.te_mask,
        side_nodes_b,
        rings.side_counts,
        rp,
    )
    arm_ring_b = ring_centroid_b - rp[None, :]
    return (
        P_load_u_b,
        arm_b,
        arm_u_b,
        seg_vec_b,
        seg_normal_b,
        load_unique_idx,
        load_inv_idx,
        rc_load_u_ring,
        rc_load_u_wake,
        p_te_b,
        l_te_b,
        arm_te_b,
        area_vec_b,
        arm_ring_b,
        area_moment_vec_b,
    )


@dataclass(slots=True)
class _StepLoads:
    """Aerodynamic loads and diagnostics of one time step of :class:`_TimeDomainStepper`.

    Attributes
    ----------
    CL, CD, CY : float
        Force coefficients along mean wind axes [-].
    Cl, Cm, Cn : float
        Moment coefficients in body axes of the mean state about the
        instantaneous reference point [-].
    strip_cl : numpy.ndarray
        Per-strip section lift coefficient [-], shape ``(n_strips,)``.
    gust_ref : numpy.ndarray
        Gust air velocity at the instantaneous reference point in geometry axes
        [m/s], shape ``(3,)``.
    F_tot : numpy.ndarray
        Dimensional aerodynamic force vector in mean geometry axes [N],
        shape ``(3,)``.
    M_tot : numpy.ndarray
        Dimensional aerodynamic moment vector about the instantaneous reference
        point in mean geometry axes [N m], shape ``(3,)``.
    """

    CL: float
    CD: float
    CY: float
    Cl: float
    Cm: float
    Cn: float
    strip_cl: np.ndarray
    gust_ref: np.ndarray
    F_tot: np.ndarray
    M_tot: np.ndarray


@dataclass(slots=True)
class _StepperState:
    """Saved mutable time-marching state of :class:`_TimeDomainStepper`."""

    step: int
    prev_base_l: Any | None
    prev_base_r: Any | None
    prev_gamma: Any | None
    prev2_gamma: Any | None
    wake_l_nodes: Any | None
    wake_r_nodes: Any | None
    viscous: tuple[Any, ...] | None = None


class _TimeDomainStepper:
    """Private single-step time-domain vortex-ring marcher with state save and restore.

    Holds the vortex-ring geometry, core radii, precomputed real bound
    influence matrix, optional stationary caches, and wake buffers for one
    time-domain run on the CPU or the GPU. Calling :meth:`advance` marches one
    step ``step`` from a given six-axis pose, pose rates and control-surface
    edge deflections and rates. Calling :meth:`save_state` before a step and
    :meth:`restore_state` inside sub-iterations rolls back the wake and bound
    circulation history (copying device buffers on the GPU without host round
    trips) so the step can be repeated with updated state iterates. On the GPU,
    a gust callable is evaluated on the host at every step and its velocities
    are copied to the device, so it adds a host cost per step.
    """

    def __init__(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        *,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        ref_point: np.ndarray | None = None,
        n_steps: int,
        dt: float | None = None,
        ground: GroundPlane | None = None,
        wake_dir: np.ndarray | None = None,
        te_extension_fraction: float = 0.25,
        rc: np.ndarray | float | None = None,
        use_cross_surface_core: bool = True,
        te_correction: bool = True,
        wake_alignment: str = "freestream",
        backend: str | None = None,
        gust: Callable[[np.ndarray, float], np.ndarray] | None = None,
        ctrl_rig: _ControlRig | None = None,
        is_stationary: bool = False,
        at_mean_pose: bool = True,
        m_axes: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        ctrl_arrs: dict[str, np.ndarray] | None = None,
        ctrl_dots: dict[str, np.ndarray] | None = None,
        build_Dynamic_controls: Sequence[str] | None = None,
        initial_wake: str = "impulsive",
        initial_wake_length: float | None = None,
        profile_drag: bool = False,
        aircraft: Aircraft | None = None,
        polars: Any = None,
        dynamic_stall: Any = None,
        drag_ratio: Callable[[dict[str, float]], np.ndarray] | None = None,
    ) -> None:
        _validate_profile_drag(profile_drag)
        if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)):
            raise InputError(f"n_steps must be an integer >= 1, got {n_steps!r}.")
        n_steps_int = int(n_steps)
        if n_steps_int < 1:
            raise InputError(f"n_steps must be >= 1, got {n_steps_int}.")

        for name, val in (
            ("V_inf", condition.V_inf),
            ("rho", condition.rho),
            ("S_ref", S_ref),
            ("b_ref", b_ref),
            ("c_ref", c_ref),
        ):
            v = float(val)
            if not math.isfinite(v) or v <= 0.0:
                raise InputError(f"{name} must be finite and > 0, got {val!r}.")
        if wake_alignment not in ("freestream", "body"):
            raise InputError(f"wake_alignment must be 'freestream' or 'body', got {wake_alignment!r}.")

        rp = np.zeros(3, dtype=np.float64) if ref_point is None else np.asarray(ref_point, dtype=np.float64)
        if rp.shape != (3,) or not np.all(np.isfinite(rp)):
            raise InputError(f"ref_point must be a finite 3-vector [m], got {ref_point!r}.")

        V_inf = float(condition.V_inf)
        rho = float(condition.rho)
        S_ref_f = float(S_ref)
        b_ref_f = float(b_ref)
        c_ref_f = float(c_ref)
        q_inf = 0.5 * rho * V_inf * V_inf
        qS = q_inf * S_ref_f

        d_0 = freestream_direction(float(condition.alpha), float(condition.beta))
        L_0 = lift_direction(float(condition.alpha))
        S_0 = side_direction(float(condition.alpha), float(condition.beta))
        V_0 = V_inf * d_0
        e_x = d_0
        e_z = L_0 if ground is None else np.asarray(ground.normal, dtype=np.float64)
        if ground is None:
            e_y = S_0
        else:
            e_y_raw = cross3(e_z, e_x)
            e_y_norm = float(np.linalg.norm(e_y_raw))
            e_y = e_y_raw / e_y_norm if e_y_norm > 1e-12 else S_0

        if wake_dir is None:
            if wake_alignment == "body" and ground is None:
                wd_in = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                wd_in = d_0
        else:
            wd_in = np.asarray(wake_dir, dtype=np.float64)

        rings = build_ring_lattice(
            lattice,
            wake_dir=wd_in,
            te_extension_fraction=te_extension_fraction,
        )
        n_p = rings.n_panels
        n_s = rings.n_strips
        te_idx = rings.te_indices

        dx_te = np.asarray(lattice.panel_length[te_idx], dtype=np.float64)
        dx_te_mean = float(np.sum(rings.strip_width * dx_te) / np.sum(rings.strip_width))
        if not math.isfinite(dx_te_mean) or dx_te_mean <= 0.0:
            raise InputError(f"Invalid mean trailing-edge panel length dx_te_mean={dx_te_mean!r}.")
        dt_default = dx_te_mean / V_inf

        notes: list[str] = []
        if profile_drag and polars is None:
            notes.append("Profile drag uses the static section polars at the local effective angle. "
                         "It does not model dynamic stall.")
        if wake_alignment == "body" and ground is None:
            if m_axes is None or any(np.any(m_axes[axis][0]) for axis in ("z", "pitch")):
                notes.append(NOTE_BODY_WAKE_LIMIT)
        if dt is None:
            dt_val = dt_default
        else:
            dt_val = float(dt)
            if not math.isfinite(dt_val) or dt_val <= 0.0:
                raise InputError(f"dt must be finite and > 0, got {dt!r}.")
            if abs(dt_val - dt_default) > 0.25 * dt_default:
                notes.append(
                    f"Time step dt = {dt_val:.6g} s differs from the default dx_TE / V_inf = "
                    f"{dt_default:.6g} s by more than 25 % (ratio {dt_val / dt_default:.3g})."
                )

        dx_w = V_inf * dt_val
        if dx_w == 0.0:
            raise InputError(f"dt = {dt_val:.6g} s gives zero wake-row length and unbounded wake rows.")
        f_te = dx_te / (2.0 * (dx_te + dx_w))
        wake_conv = dx_w * rings.wake_dir
        initial_wake_mode, n_initial_wake, initial_wake_len = _resolve_initial_wake(
            initial_wake,
            initial_wake_length,
            c_ref=c_ref_f,
            b_ref=b_ref_f,
            dx_w=dx_w,
        )
        _check_wake_memory(n_initial_wake + n_steps_int, n_s, dt_val, gust is not None)

        if gust is not None and not callable(gust):
            raise InputError(f"gust must be a callable gust(points, t) -> velocities or None, got {type(gust).__name__}.")
        gust_fn: Callable[[np.ndarray, float], np.ndarray] | None = None
        if gust is not None:
            bind_fn = getattr(gust, "_bind_flow", None)
            gust_fn = bind_fn(condition, ground) if callable(bind_fn) else gust
            if ground is not None:
                notes.append(
                    "In ground effect, wake rows convect using only the gust velocity component "
                    "parallel to the ground so that wake nodes do not cross the ground plane."
                )
                notes.append(
                    "In ground effect, the gust velocity field is applied as given (not reflected); "
                    "a gust with a normal component at the ground does not satisfy the ground "
                    "impermeability condition by itself."
                )
            if bool(getattr(gust, "_is_shear", False)):
                notes.append(
                    "Wind shear is rotational flow; the potential-flow vortex-ring method feels it "
                    "only as an onset velocity at the wing and wake nodes."
                )

        time = np.arange(n_steps_int + 1, dtype=np.float64) * dt_val
        leg_normal_0, leg_scale, _ = leg_force_rules(lattice)
        leg_start_0, leg_end_0 = leg_segments(lattice)
        n_leg_sets = leg_start_0.shape[0] // n_p

        delta0_by_name: dict[str, float] = {}
        if build_Dynamic_controls is not None:
            ctrl_rig, delta0_by_name = _build_dynamic_control_rig(
                lattice, rings, leg_normal_0, build_Dynamic_controls, n_steps_int + 1,
            )

        rc_ring, rc_wake = _ring_pair_cores(rings, rc, use_cross_surface_core)
        eval_panels = np.tile(np.arange(n_p, dtype=np.int64), 1 + n_leg_sets)
        eval_strips = rings.panel_strip[eval_panels]
        seg_scale = np.concatenate([np.ones(n_p, dtype=np.float64), leg_scale])
        rc_load_ring, rc_load_wake = _eval_pair_cores(rings, eval_panels, rc, use_cross_surface_core)
        rc_te_ring, rc_te_wake = _eval_pair_cores(rings, te_idx, rc, use_cross_surface_core)
        strip_area = np.asarray(lattice.chord, dtype=np.float64) * np.asarray(lattice.width, dtype=np.float64)

        a_b = np.asarray(lattice.a, dtype=np.float64)
        b_b = np.asarray(lattice.b, dtype=np.float64)
        cp_b = rings.cp
        normal_bc_b = rings.normal_bc
        corners_b = rings.corners
        te_left_b = rings.te_left
        te_right_b = rings.te_right
        te_l_phys_b = np.asarray(lattice.te_left, dtype=np.float64)
        te_r_phys_b = np.asarray(lattice.te_right, dtype=np.float64)
        side_nodes_b = rings.side_nodes
        a_kink_b = None if lattice.a_kink is None else np.asarray(lattice.a_kink, dtype=np.float64)
        b_kink_b = None if lattice.b_kink is None else np.asarray(lattice.b_kink, dtype=np.float64)
        leg_normal_b = leg_normal_0

        controls_vary = (ctrl_rig is not None) and ctrl_rig.deflections_vary
        if ctrl_rig is not None and not controls_vary:
            (
                a_b,
                b_b,
                cp_b,
                normal_bc_b,
                corners_b,
                te_left_b,
                te_right_b,
                te_l_phys_b,
                te_r_phys_b,
                side_nodes_b,
                a_kink_b,
                b_kink_b,
                leg_normal_b,
            ) = _deform_body_geometry(ctrl_rig, lattice, rings, ctrl_rig.dd_edges[0])

        if ctrl_rig is None:
            mid_b = np.asarray(lattice.force_points, dtype=np.float64)
            l_vec_b = b_b - a_b
            leg_mid_b = 0.5 * (leg_start_0 + leg_end_0)
            leg_vec_b = leg_end_0 - leg_start_0
            P_load_b = np.vstack([mid_b, leg_mid_b])
            seg_vec_b = np.vstack([l_vec_b, leg_vec_b])
            seg_normal_b = np.vstack([np.zeros((n_p, 3), dtype=np.float64), leg_normal_b])
            arm_b = P_load_b - rp[None, :]
            load_unique_idx, load_inv_idx = _deduplicate_load_points(P_load_b, rc_load_ring, rc_load_wake)
            P_load_u_b = P_load_b[load_unique_idx]
            arm_u_b = arm_b[load_unique_idx]
            rc_load_u_ring = rc_load_ring[load_unique_idx] if np.ndim(rc_load_ring) == 2 else rc_load_ring
            rc_load_u_wake = rc_load_wake[load_unique_idx] if np.ndim(rc_load_wake) == 2 else rc_load_wake
            start_l_b, start_r_b = wake_start_points(lattice, te_l_phys_b, te_r_phys_b)
            l_te_b = start_r_b - start_l_b
            p_te_b = start_l_b + np.asarray(lattice.cp_frac, dtype=np.float64)[:, None] * l_te_b
            arm_te_b = p_te_b - rp[None, :]
            area_vec_b, ring_centroid_b, area_moment_vec_b = _physical_ring_areas(lattice, rings, ref_point=rp)
            arm_ring_b = ring_centroid_b - rp[None, :]
        else:
            (
                P_load_u_b,
                arm_b,
                arm_u_b,
                seg_vec_b,
                seg_normal_b,
                load_unique_idx,
                load_inv_idx,
                rc_load_u_ring,
                rc_load_u_wake,
                p_te_b,
                l_te_b,
                arm_te_b,
                area_vec_b,
                arm_ring_b,
                area_moment_vec_b,
            ) = _build_body_load_geometry(
                lattice,
                rings,
                rp,
                a_b,
                b_b,
                corners_b,
                te_l_phys_b,
                te_r_phys_b,
                side_nodes_b,
                a_kink_b,
                b_kink_b,
                leg_normal_b,
                rc_load_ring,
                rc_load_wake,
            )

        n_eval_u = P_load_u_b.shape[0]
        cache_bound_load = (not controls_vary) and ((n_eval_u * n_p * 24) <= _MAX_CACHE_BYTES)
        is_stationary_eff = bool(is_stationary and (not controls_vary))
        is_stationary_wake = is_stationary_eff and (gust_fn is None) and (n_initial_wake == 0 or bool(at_mean_pose))

        if backend in ("numpy", "numba"):
            device, precision, dev_notes = "cpu", "float64", []
        else:
            device, precision, dev_notes = _select_time_device(
                n_steps_int, n_p, n_s, ground is not None,
            )
        notes.extend(dev_notes)

        self.lattice = lattice
        self.condition = condition
        self._speed_of_sound = isa_speed_of_sound(float(condition.rho))
        # Each repeated step overwrites its diagnostic. Coupling iterates and
        # GPU fallback must not retain a peak from a discarded evaluation.
        self.local_mach = np.zeros(n_steps_int + 1, dtype=np.float64)
        self.local_cl = np.zeros((n_steps_int + 1, n_s), dtype=np.float64)
        # A coupling retry can overwrite the current slot. It always reads
        # the previous accepted step from the other slot.
        self._potential_cn = np.zeros((2, n_s), dtype=np.float64)
        self._strip_speed = np.zeros((2, n_s), dtype=np.float64)
        self._qc_arm = np.asarray(lattice.qc_mid) - rp
        self.rings = rings
        self.ground = ground
        self.backend = backend
        self.te_correction = bool(te_correction)
        self.rp = rp
        self.V_inf = V_inf
        self.rho = rho
        self.S_ref = S_ref_f
        self.b_ref = b_ref_f
        self.c_ref = c_ref_f
        self.q_inf = q_inf
        self.qS = qS
        self.d_0 = d_0
        self.L_0 = L_0
        self.S_0 = S_0
        self.V_0 = V_0
        self.e_x = e_x
        self.e_y = e_y
        self.e_z = e_z
        self.n_steps = n_steps_int
        self.n_panels = n_p
        self.n_strips = n_s
        self.n_chord = rings.n_chord
        self.te_idx = te_idx
        self.dx_te_mean = dx_te_mean
        self.dt_default = dt_default
        self.dt = dt_val
        self.dx_w = dx_w
        self.f_te = f_te
        self.wake_conv = wake_conv
        self.initial_wake = initial_wake_mode
        self.n_initial_wake = n_initial_wake
        self.initial_wake_length = initial_wake_len
        self._steady_wake_ready = False
        self.time = time
        self.notes = notes
        self.device = device
        self.precision = precision
        self._gpu_oom_count = 0
        self._gpu_state: _TimeDomainGPUState | None = None
        self.gust_fn = gust_fn
        self.leg_normal_0 = leg_normal_0
        self.n_leg_sets = n_leg_sets
        self.ctrl_rig = ctrl_rig
        self.controls_vary = controls_vary
        self.delta0_by_name = delta0_by_name
        self.rc_ring = rc_ring
        self.rc_wake = rc_wake
        self.eval_strips = eval_strips
        self.seg_scale = seg_scale
        self.rc_load_ring = rc_load_ring
        self.rc_load_wake = rc_load_wake
        self.rc_te_ring = rc_te_ring
        self.rc_te_wake = rc_te_wake
        self._wake_core_cache = _WakeCoreCache(n_s, backend)
        self.strip_area = strip_area
        self._viscous = None
        self.viscous_alpha = None
        self.viscous_airfoils = None
        self.viscous_height = None
        if polars is not None or dynamic_stall is not None:
            from ventorum.unsteady.dynamic_stall import _StripCoupling, _validate_model

            _validate_model(polars, dynamic_stall)
            self._viscous = _StripCoupling(self, aircraft, polars, dynamic_stall)
            self.viscous_alpha = np.zeros_like(self.local_cl)
            self.viscous_airfoils = []
        self._section_moment_groups = []
        self._section_drag_groups = []
        # Polar moment of each strip at its zero-lift angle [-] (ventorum.aero.section_couple).
        self._section_cm0 = np.zeros(lattice.n_strips)
        # |W| / |U| of each strip of the steady state (see set_drag_ratio), for the profile drag.
        self._drag_ratio_of = drag_ratio
        self._drag_ratio = np.ones(n_s)
        for airfoil, indices in group_strips_by_airfoil(lattice.airfoils):
            # Geometric camber supplies a pitch couple but no profile drag.
            if profile_drag and (not isinstance(airfoil, LinearAirfoil) or airfoil.Cd0 != 0.0):
                self._section_drag_groups.append((airfoil, indices))
            if isinstance(airfoil, LinearAirfoil) and airfoil.Cm0 == 0.0:
                continue
            if lattice.geometric_camber is not None:
                indices = indices[~lattice.geometric_camber[indices]]
            if indices.size:
                self._section_moment_groups.append((airfoil, indices))
                self._section_cm0[indices] = section_cm(airfoil, airfoil.alpha_L0)

        self.a_b = a_b
        self.b_b = b_b
        self.cp_b = cp_b
        self.normal_bc_b = normal_bc_b
        # As in steady V1, the strip residual supplies the incidence correction.
        self._slope_rows = None if polars is not None else _ring_slope_rows(lattice, (a_b, b_b, cp_b, normal_bc_b))
        self.corners_b = corners_b
        self.te_left_b = te_left_b
        self.te_right_b = te_right_b
        self.te_l_phys_b = te_l_phys_b
        self.te_r_phys_b = te_r_phys_b
        self.side_nodes_b = side_nodes_b
        self.a_kink_b = a_kink_b
        self.b_kink_b = b_kink_b
        self.leg_normal_b = leg_normal_b
        self._seal_b = _seal_core_paths(lattice, rings, corners_b, a_kink_b, b_kink_b, te_l_phys_b, te_r_phys_b)
        self._rc_given = rc
        self.joint_slits: list[_OpenSlit] = []
        self._update_joint_legs()

        self.P_load_u_b = P_load_u_b
        self.arm_b = arm_b
        self.arm_u_b = arm_u_b
        self.seg_vec_b = seg_vec_b
        self.seg_normal_b = seg_normal_b
        self.load_unique_idx = load_unique_idx
        self.load_inv_idx = load_inv_idx
        self.rc_load_u_ring = rc_load_u_ring
        self.rc_load_u_wake = rc_load_u_wake
        self.p_te_b = p_te_b
        self.l_te_b = l_te_b
        self.arm_te_b = arm_te_b
        self.area_vec_b = area_vec_b
        self.arm_ring_b = arm_ring_b
        self.area_moment_vec_b = area_moment_vec_b

        self.cache_bound_load = cache_bound_load
        self.is_stationary = is_stationary_eff
        self._is_stationary_wake = is_stationary_wake
        self.A_bb_real: np.ndarray | None = None
        self.lu_Abb: Any = None
        self.V_bound_load_b: np.ndarray | None = None
        self.V_bound_te_b: np.ndarray | None = None
        self.A_wake_stat: np.ndarray | None = None
        self.V_wake_load_stat: np.ndarray | None = None
        self.V_wake_te_stat: np.ndarray | None = None
        self.V_bound_img_load_stat: np.ndarray | None = None
        self.V_bound_img_te_stat: np.ndarray | None = None
        self.wake_corners_earth: np.ndarray | None = None
        self.wake_corners_cur: np.ndarray | None = None
        self.wake_gamma_buf: np.ndarray | None = None
        self.wake_l_nodes: np.ndarray | None = None
        self.wake_r_nodes: np.ndarray | None = None
        self.v_base_wake = V_inf * rings.wake_dir

        self.step = 0
        self.prev_base_l: np.ndarray | None = None
        self.prev_base_r: np.ndarray | None = None
        self.prev_gamma: np.ndarray | None = None
        self.prev2_gamma: np.ndarray | None = None
        self.prev_pose_ge: tuple[float, float, float, float, float, float] | None = None
        self.prev_dd: np.ndarray | None = None

        self.m_axes = m_axes
        self.ctrl_arrs = {} if ctrl_arrs is None else ctrl_arrs
        self.ctrl_dots = {} if ctrl_dots is None else ctrl_dots
        self.set_drag_ratio({name: float(np.asarray(arr).ravel()[0]) for name, arr in self.ctrl_arrs.items()})

        if ground is not None:
            if ctrl_rig is None:
                self._wing_pts_rel: np.ndarray | None = np.vstack(
                    [lattice.all_points(), _ring_check_points(self.rings.corners, self.rings.side_nodes)]
                ) - rp[None, :]
                self._fixed_pts: np.ndarray | None = None
            else:
                self._wing_pts_rel = None
                le_pts = np.vstack([sf.edge_le for sf in lattice.surfaces])
                self._fixed_pts = np.vstack([le_pts, ctrl_rig.hinge_points])
            self._cached_pts_rel: np.ndarray | None = None
        else:
            self._wing_pts_rel = None
            self._fixed_pts = None
            self._cached_pts_rel = None

        if self.device == "gpu":
            self._init_with_gpu_fallback()
        else:
            self._init_cpu_matrices()

    def _update_joint_legs(self) -> None:
        """Find the rule of the legs at the joints of two surfaces for the body geometry of this step."""
        self._joint_legs = ring_joint_legs(self.lattice, self.rings, (
            self.a_b, self.b_b, self.cp_b, self.normal_bc_b, self.corners_b, self.te_left_b, self.te_right_b,
            self.te_l_phys_b, self.te_r_phys_b, self.side_nodes_b, self.a_kink_b, self.b_kink_b,
        ), rc=self._rc_given)
        if self.ctrl_rig is not None:
            # Keep the worst state of each slit for the trust score.
            slits = _joint_slits(self.lattice, self.te_l_phys_b, self.te_r_phys_b)
            self.joint_slits = [max(pair, key=_slit_error) for pair in zip(slits, self.joint_slits or slits)]

    def _init_cpu_matrices(self) -> None:
        """Assemble CPU bound influence matrix, caches and wake buffers."""
        rings = self.rings
        n_p = self.n_panels
        n_s = self.n_strips
        n_steps_int = self.n_steps
        n_eval_u = self.P_load_u_b.shape[0]
        backend = self.backend

        A_bb_real = ring_normal_influence(
            rings.cp,
            rings.normal_bc,
            rings.corners,
            self.rc_ring,
            side_nodes=rings.side_nodes,
            side_counts=rings.side_counts,
            backend=backend,
        )
        if self.ctrl_rig is not None and not self.controls_vary:
            _update_bound_influence_blocks(
                A_bb_real,
                self.ctrl_rig,
                self.cp_b,
                self.normal_bc_b,
                self.corners_b,
                self.side_nodes_b,
                rings.side_counts,
                self.rc_ring,
                backend=backend,
            )

        # Keep the real influence matrix raw. A moving flap replaces only
        # some blocks. Its slope correction can change on every chord row.
        if self._seal_b is not None:
            self._seal_b.add(A_bb_real, self.cp_b, self.rc_ring, normals=self.normal_bc_b, backend=backend)
        self.A_bb_real = A_bb_real
        if self.ground is None and not self.controls_vary:
            self.lu_Abb = sl.lu_factor(_ring_system(A_bb_real, self._slope_rows, None, copy=True))
        else:
            self.lu_Abb = None
        self.V_bound_load_b = (
            ring_velocity(
                self.P_load_u_b,
                self.corners_b,
                self.rc_load_u_ring,
                side_nodes=self.side_nodes_b,
                side_counts=rings.side_counts,
                backend=backend,
            )
            if self.cache_bound_load
            else None
        )
        self.V_bound_te_b = (
            ring_velocity(
                self.p_te_b,
                self.corners_b,
                self.rc_te_ring,
                side_nodes=self.side_nodes_b,
                side_counts=rings.side_counts,
                backend=backend,
            )
            if (not self.controls_vary) and self.te_correction and ((n_s * n_p * 24) <= _MAX_CACHE_BYTES)
            else None
        )
        is_sw = self._is_stationary_wake
        n_cap = self.n_initial_wake + n_steps_int
        self.A_wake_stat = (
            np.empty((n_cap, n_p, n_s), dtype=np.float64)
            if is_sw and (n_cap * n_p * n_s * 8) <= _MAX_CACHE_BYTES
            else None
        )
        self.V_wake_load_stat = (
            np.empty((n_cap, n_eval_u, n_s, 3), dtype=np.float64)
            if is_sw and (n_cap * n_eval_u * n_s * 24) <= _MAX_CACHE_BYTES
            else None
        )
        self.V_wake_te_stat = (
            np.empty((n_cap, n_s, n_s, 3), dtype=np.float64)
            if is_sw and self.te_correction and (n_cap * n_s * n_s * 24) <= _MAX_CACHE_BYTES
            else None
        )
        self.V_bound_img_load_stat = None
        self.V_bound_img_te_stat = None

        self.wake_corners_earth = np.empty((n_cap, n_s, 4, 3), dtype=np.float64)
        self.wake_corners_cur = np.empty((n_cap, n_s, 4, 3), dtype=np.float64)
        self.wake_gamma_buf = np.empty((n_cap, n_s), dtype=np.float64)
        self.wake_l_nodes = (
            np.empty((n_cap + 1, n_s, 3), dtype=np.float64) if self.gust_fn is not None else None
        )
        self.wake_r_nodes = (
            np.empty((n_cap + 1, n_s, 3), dtype=np.float64) if self.gust_fn is not None else None
        )

    def _init_with_gpu_fallback(self) -> None:
        """Initialise GPU buffers with one OOM retry, falling back to CPU after two OOM errors."""
        from ventorum.gpu import memory as gpu_memory
        from ventorum.gpu.pipeline import is_out_of_memory

        message = ""
        for _attempt in range(2):
            try:
                self._init_gpu()
                return
            except Exception as exc:  # noqa: BLE001 - only out-of-memory errors are caught
                if not is_out_of_memory(exc):
                    self.release_gpu()
                    raise
                self._gpu_oom_count += 1
                message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            self.release_gpu()
            gpu_memory.release()
        self._fallback_to_cpu(message)

    def _fallback_to_cpu(self, message: str) -> None:
        """Rebuild the CPU float64 matrices after two GPU memory errors."""
        warnings.warn(
            f"The GPU ran out of memory twice ({message}). The time-domain march falls back to the CPU.",
            RuntimeWarning,
            stacklevel=4,
        )
        self.device = "cpu"
        self.precision = "float64"
        if NOTE_GPU_OUT_OF_MEMORY not in self.notes:
            self.notes.append(NOTE_GPU_OUT_OF_MEMORY)
        self._init_cpu_matrices()

    def _run_with_gpu_fallback(self, march: Callable[[], Any]) -> Any:
        """Run a complete march with one GPU retry, then restart on the CPU.

        GPU steps replace host geometry attributes and keep mutable wake,
        circulation and matrix buffers in ``_gpu_state``. Keep the initial
        host attributes without that device state. Restore them after an
        OOM so a retry rebuilds all buffers and starts at t = 0 s. The
        callback must also restart its output histories and coupling state.
        """
        if self.device != "gpu":
            return march()
        from ventorum.gpu import memory as gpu_memory
        from ventorum.gpu.pipeline import is_out_of_memory

        initial = {key: value for key, value in vars(self).items() if key != "_gpu_state"}
        initial["notes"] = list(self.notes)
        oom_count = self._gpu_oom_count
        initialise = False
        while True:
            try:
                if initialise:
                    self._init_gpu()
                return march()
            except Exception as exc:  # noqa: BLE001 - only out-of-memory errors are caught
                if not is_out_of_memory(exc):
                    raise
                oom_count += 1
                message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            # Leave the exception handler before releasing memory. Its
            # traceback can hold device temporaries from the failed step.
            self.release_gpu()
            gpu_memory.release()
            vars(self).update(initial)
            self.notes = list(initial["notes"])
            self._gpu_oom_count = oom_count
            if oom_count >= 2:
                self._fallback_to_cpu(message)
                return march()
            initialise = True

    def _upload_body_geometry_gpu(self) -> None:
        """Upload current body-frame geometry and load arrays to the GPU state."""
        import torch

        from ventorum.gpu import engine

        assert self._gpu_state is not None
        st = self._gpu_state.tensors
        dev = engine._dev()
        st["cp_b"] = engine._f64(self.cp_b)
        st["normal_bc_b"] = engine._f64(self.normal_bc_b)
        st["corners_b"] = engine._f64(self.corners_b)
        st["te_left_b"] = engine._f64(self.te_left_b)
        st["te_right_b"] = engine._f64(self.te_right_b)
        if self.side_nodes_b is not None:
            st["side_nodes_b"] = engine._f64(self.side_nodes_b)
        else:
            st["side_nodes_b"] = None

        st["P_load_u_b"] = engine._f64(self.P_load_u_b)
        st["load_inv_idx"] = torch.as_tensor(self.load_inv_idx, dtype=torch.int64, device=dev)
        st["rc_load_u_ring"] = _to_gpu_rc(self.rc_load_u_ring)
        st["rc_load_u_wake"] = _to_gpu_rc(self.rc_load_u_wake)
        st["p_te_b"] = engine._f64(self.p_te_b)
        st["joint_legs"] = None
        if self._joint_legs is not None:
            rows, panels, tensor = self._joint_legs.matrix()
            st["joint_legs"] = (torch.as_tensor(self.n_panels + rows, device=dev),
                                torch.as_tensor(panels, device=dev), engine._f64(tensor))

        # All load vectors use the same rotation. Split the buffers once
        # so a moving step needs only one matrix product.
        vectors = (self.arm_b, self.arm_u_b, self.seg_vec_b, self.seg_normal_b, self.arm_te_b,
                   self.l_te_b, self.area_vec_b, self.arm_ring_b, self.lattice.normal)
        if self.area_moment_vec_b is not None:
            vectors += (self.area_moment_vec_b,)
        sizes = [len(v) for v in vectors]
        tail = (None,) if self.area_moment_vec_b is None else ()
        st["load_vectors"] = engine._f64(np.concatenate(vectors))
        st["load_views"] = st["load_vectors"].split(sizes) + tail
        st["rotated"] = torch.empty_like(st["load_vectors"])
        st["rotated_views"] = st["rotated"].split(sizes) + tail

    def _init_gpu(self) -> None:
        """Assemble GPU bound influence matrix, caches and device wake buffers."""
        import torch

        from ventorum.gpu import engine, linalg
        from ventorum.gpu import ring_kernels as RK

        rings = self.rings
        n_p = self.n_panels
        n_s = self.n_strips
        n_steps_int = self.n_steps
        n_eval_u = self.P_load_u_b.shape[0]
        prec = self.precision
        t_dtype = engine.torch_dtype(prec)
        dev = engine._dev()

        self._gpu_state = _TimeDomainGPUState(prec)
        st = self._gpu_state.tensors

        st["rp"] = engine._f64(self.rp)
        st["pose"] = st["rp"].new_empty((6, 3))
        st["V_0"] = engine._f64(self.V_0)
        st["L_0"] = engine._f64(self.L_0)
        st["f_te"] = engine._f64(self.f_te)
        st["wake_conv"] = engine._f64(self.wake_conv)
        st["v_base_wake"] = engine._f64(self.v_base_wake)
        st["te_idx"] = torch.as_tensor(self.te_idx, dtype=torch.int64, device=dev)
        st["eval_strip_gather"] = torch.as_tensor(
            _strip_gather_index(self.eval_strips, n_s), dtype=torch.int64, device=dev,
        )
        st["panel_strip_gather"] = torch.as_tensor(
            _strip_gather_index(rings.panel_strip, n_s), dtype=torch.int64, device=dev,
        )
        st["seg_scale"] = engine._f64(self.seg_scale)
        st["g_norm"] = None if self.ground is None else engine._f64(self.ground.normal)
        st["side_counts"] = (
            None
            if (self.side_nodes_b is None or rings.side_counts is None)
            else engine._i32(rings.side_counts)
        )
        st["rc_ring"] = _to_gpu_rc(self.rc_ring)
        st["rc_wake"] = _to_gpu_rc(self.rc_wake)
        st["rc_te_ring"] = _to_gpu_rc(self.rc_te_ring)
        st["rc_te_wake"] = _to_gpu_rc(self.rc_te_wake)

        if self.ctrl_rig is not None:
            st["moving_col_panels"] = torch.as_tensor(self.ctrl_rig.moving_col_panels, dtype=torch.int64, device=dev)
            st["moving_row_panels"] = torch.as_tensor(self.ctrl_rig.moving_row_panels, dtype=torch.int64, device=dev)
            st["fixed_col_panels"] = torch.as_tensor(self.ctrl_rig.fixed_col_panels, dtype=torch.int64, device=dev)

        chain_levels: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.lattice.leg_next is not None and bool(np.any(self.lattice.leg_next)):
            pos = chain_position(self.lattice.leg_next)
            for lvl in range(1, int(pos.max(initial=0)) + 1):
                dst = np.flatnonzero(pos == lvl)
                chain_levels.append(
                    (
                        torch.as_tensor(dst, dtype=torch.int64, device=dev),
                        torch.as_tensor(dst - 1, dtype=torch.int64, device=dev),
                    )
                )
        st["chain_levels"] = chain_levels

        self._upload_body_geometry_gpu()

        sc_g = st["side_counts"]
        A_bb_real_g = RK.ring_normal_influence_gpu(
            st["cp_b"],
            st["normal_bc_b"],
            st["corners_b"],
            st["rc_ring"],
            side_nodes=st["side_nodes_b"],
            side_counts=sc_g,
            ground=None,
            precision=prec,
            out_tensor=True,
        ).to(torch.float64)
        if self._seal_b is not None:
            self._seal_b.add(A_bb_real_g, st["cp_b"], self.rc_ring, normals=st["normal_bc_b"], precision=prec)
        st["A_bb_real"] = A_bb_real_g
        if self.ground is None and not self.controls_vary:
            st["lu_Abb"], st["piv_Abb"] = linalg.lu_factor(
                _ring_system(A_bb_real_g, self._slope_rows, None, copy=True)
            )
        else:
            st["lu_Abb"] = None
            st["piv_Abb"] = None

        if self.cache_bound_load:
            st["V_bound_load_b"] = RK.ring_velocity_gpu(
                st["P_load_u_b"],
                st["corners_b"],
                st["rc_load_u_ring"],
                side_nodes=st["side_nodes_b"],
                side_counts=sc_g,
                ground=None,
                precision=prec,
                out_tensor=True,
            )
        else:
            st["V_bound_load_b"] = None

        if (not self.controls_vary) and self.te_correction and ((n_s * n_p * 24) <= _MAX_CACHE_BYTES):
            st["V_bound_te_b"] = RK.ring_velocity_gpu(
                st["p_te_b"],
                st["corners_b"],
                st["rc_te_ring"],
                side_nodes=st["side_nodes_b"],
                side_counts=sc_g,
                ground=None,
                precision=prec,
                out_tensor=True,
            )
        else:
            st["V_bound_te_b"] = None

        is_sw = self._is_stationary_wake
        n_cap = self.n_initial_wake + n_steps_int
        st["A_wake_stat"] = (
            torch.empty((n_cap, n_p, n_s), dtype=t_dtype, device=dev)
            if is_sw and (n_cap * n_p * n_s * 8) <= _MAX_CACHE_BYTES
            else None
        )
        st["V_wake_load_stat"] = (
            torch.empty((n_cap, n_eval_u, n_s, 3), dtype=t_dtype, device=dev)
            if is_sw and (n_cap * n_eval_u * n_s * 24) <= _MAX_CACHE_BYTES
            else None
        )
        st["V_wake_te_stat"] = (
            torch.empty((n_cap, n_s, n_s, 3), dtype=t_dtype, device=dev)
            if is_sw and self.te_correction and (n_cap * n_s * n_s * 24) <= _MAX_CACHE_BYTES
            else None
        )
        st["V_bound_img_load_stat"] = None
        st["V_bound_img_te_stat"] = None

        st["wake_corners_earth"] = (
            torch.empty((n_cap, n_s, 4, 3), dtype=torch.float64, device=dev)
            if self.gust_fn is None
            else None
        )
        st["wake_corners_cur"] = torch.empty((n_cap, n_s, 4, 3), dtype=torch.float64, device=dev)
        st["wake_gamma_buf"] = torch.empty((n_cap, n_s), dtype=torch.float64, device=dev)
        st["wake_l_nodes"] = (
            torch.empty((n_cap + 1, n_s, 3), dtype=torch.float64, device=dev)
            if self.gust_fn is not None
            else None
        )
        st["wake_r_nodes"] = (
            torch.empty((n_cap + 1, n_s, 3), dtype=torch.float64, device=dev)
            if self.gust_fn is not None
            else None
        )
        st["prev_base_l"] = None
        st["prev_base_r"] = None
        st["prev_gamma"] = None
        st["prev2_gamma"] = None

    def release_gpu(self) -> int:
        """Clear CPU core caches, release CUDA tensors and return freed CUDA bytes [B]."""
        self._wake_core_cache._blocks.clear()
        self._wake_core_cache._bytes = 0
        if self._gpu_state is None:
            return 0
        from ventorum.gpu import ring_kernels as RK

        freed = self._gpu_state.release_gpu(force=True)
        RK.unregister_device_holder(self._gpu_state)
        self._gpu_state = None
        return freed

    @classmethod
    def from_prescribed(
        cls,
        lattice: VortexLattice,
        condition: FlightCondition,
        *,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        ref_point: np.ndarray | None = None,
        z: Sequence[float] | np.ndarray | Callable[[float], float] | None = None,
        theta: Sequence[float] | np.ndarray | Callable[[float], float] | None = None,
        motion: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
        controls: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
        gust: Callable[[np.ndarray, float], np.ndarray] | None = None,
        n_steps: int,
        dt: float | None = None,
        ground: GroundPlane | None = None,
        wake_dir: np.ndarray | None = None,
        te_extension_fraction: float = 0.25,
        rc: np.ndarray | float | None = None,
        use_cross_surface_core: bool = True,
        te_correction: bool = True,
        wake_alignment: str = "freestream",
        backend: str | None = None,
        control_increments: bool = False,
        initial_wake: str = "impulsive",
        initial_wake_length: float | None = None,
        profile_drag: bool = False,
        aircraft: Aircraft | None = None,
        polars: Any = None,
        dynamic_stall: Any = None,
        drag_ratio: Callable[[dict[str, float]], np.ndarray] | None = None,
    ) -> _TimeDomainStepper:
        """Build a :class:`_TimeDomainStepper` with pre-sampled prescribed motion and controls.

        With *control_increments* the values of *controls* are increments over
        the built deflection of each surface instead of absolute deflections.
        *drag_ratio* gives |W| / |U| [-] of each strip of the steady state at
        the t = 0 control values [rad], for the profile drag (None is 1).
        """
        _validate_initial_wake_args(initial_wake, initial_wake_length)
        if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)):
            raise InputError(f"n_steps must be an integer >= 1, got {n_steps!r}.")
        n_steps_int = int(n_steps)
        if n_steps_int < 1:
            raise InputError(f"n_steps must be >= 1, got {n_steps_int}.")

        for name, val in (
            ("V_inf", condition.V_inf),
            ("rho", condition.rho),
            ("S_ref", S_ref),
            ("b_ref", b_ref),
            ("c_ref", c_ref),
        ):
            v = float(val)
            if not math.isfinite(v) or v <= 0.0:
                raise InputError(f"{name} must be finite and > 0, got {val!r}.")
        if wake_alignment not in ("freestream", "body"):
            raise InputError(f"wake_alignment must be 'freestream' or 'body', got {wake_alignment!r}.")

        rp = np.zeros(3, dtype=np.float64) if ref_point is None else np.asarray(ref_point, dtype=np.float64)
        if rp.shape != (3,) or not np.all(np.isfinite(rp)):
            raise InputError(f"ref_point must be a finite 3-vector [m], got {ref_point!r}.")

        V_inf = float(condition.V_inf)
        d_0 = freestream_direction(float(condition.alpha), float(condition.beta))
        if wake_dir is None:
            wd_in = np.array([1.0, 0.0, 0.0], dtype=np.float64) if (wake_alignment == "body" and ground is None) else d_0
        else:
            wd_in = np.asarray(wake_dir, dtype=np.float64)
        rings = build_ring_lattice(lattice, wake_dir=wd_in, te_extension_fraction=te_extension_fraction)
        dx_te = np.asarray(lattice.panel_length[rings.te_indices], dtype=np.float64)
        dx_te_mean = float(np.sum(rings.strip_width * dx_te) / np.sum(rings.strip_width))
        if not math.isfinite(dx_te_mean) or dx_te_mean <= 0.0:
            raise InputError(f"Invalid mean trailing-edge panel length dx_te_mean={dx_te_mean!r}.")
        dt_default = dx_te_mean / V_inf
        if dt is None:
            dt_val = dt_default
        else:
            dt_val = float(dt)
            if not math.isfinite(dt_val) or dt_val <= 0.0:
                raise InputError(f"dt must be finite and > 0, got {dt!r}.")

        _check_prescribed_inputs(
            lattice, motion=motion, controls=controls, gust=gust, n_pts=n_steps_int + 1, z=z, theta=theta,
        )

        time = np.arange(n_steps_int + 1, dtype=np.float64) * dt_val
        input_notes: list[str] = []
        m_axes = _resolve_six_axis_motion(z, theta, motion, time, dt_val, input_notes)
        leg_normal_0, _, _ = leg_force_rules(lattice)
        ctrl_rig, ctrl_arrs, ctrl_dots = _build_control_rig(
            lattice, rings, leg_normal_0, controls, time, dt_val, input_notes,
            increments=control_increments,
        )
        # A commanded deflection meets the limit of a built deflection.
        for cname, arr in ctrl_arrs.items():
            _check_control_command_limit(lattice, cname, arr, time, increments=control_increments)

        # Validate ground clearance at every step before constructing the stepper.
        if ground is not None:
            S_0 = side_direction(float(condition.alpha), float(condition.beta))
            e_x = d_0
            e_z = np.asarray(ground.normal, dtype=np.float64)
            e_y_raw = cross3(e_z, e_x)
            e_y_norm = float(np.linalg.norm(e_y_raw))
            e_y = e_y_raw / e_y_norm if e_y_norm > 1e-12 else S_0
            x_arr, _ = m_axes["x"]
            y_arr, _ = m_axes["y"]
            z_arr, _ = m_axes["z"]
            roll_arr, _ = m_axes["roll"]
            pitch_arr, _ = m_axes["pitch"]
            yaw_arr, _ = m_axes["yaw"]

            if ctrl_rig is None:
                wing_pts_rel = np.vstack(
                    [lattice.all_points(), _ring_check_points(rings.corners, rings.side_nodes)]
                ) - rp[None, :]
                for step in range(n_steps_int + 1):
                    x_ref_s = rp + x_arr[step] * e_x + y_arr[step] * e_y + z_arr[step] * e_z
                    rn, pn, yn = float(roll_arr[step]), float(pitch_arr[step]), float(yaw_arr[step])
                    if rn == 0.0 and pn == 0.0 and yn == 0.0:
                        pts_s = x_ref_s[None, :] + wing_pts_rel
                    elif rn == 0.0 and yn == 0.0:
                        pts_s = x_ref_s[None, :] + _rot_y(wing_pts_rel, pn)
                    else:
                        R_s = _rotation_matrix_321(rn, pn, yn)
                        pts_s = x_ref_s[None, :] + wing_pts_rel @ R_s.T
                    h_min = float(np.min(ground.height(pts_s)))
                    if h_min <= 0.0:
                        raise InputError(
                            f"Wing or vortex ring node reaches or crosses the ground plane at step {step} "
                            f"(t = {time[step]:.6g} s, minimum height {h_min:.4g} m)."
                        )
            else:
                le_pts = np.vstack([sf.edge_le for sf in lattice.surfaces])
                fixed_pts = np.vstack([le_pts, ctrl_rig.hinge_points])
                cached_pts_rel: np.ndarray | None = None
                for step in range(n_steps_int + 1):
                    if cached_pts_rel is None or ctrl_rig.deflections_vary:
                        deformed_s = _deform_body_geometry(ctrl_rig, lattice, rings, ctrl_rig.dd_edges[step])
                        a_s, b_s, cp_s = deformed_s[0], deformed_s[1], deformed_s[2]
                        te_lp_s, te_rp_s = deformed_s[7], deformed_s[8]
                        ring_pts_s = _ring_check_points(deformed_s[4], deformed_s[9])
                        pts_rel_s = np.vstack([fixed_pts, a_s, b_s, cp_s, te_lp_s, te_rp_s, ring_pts_s]) - rp[None, :]
                        if not ctrl_rig.deflections_vary:
                            cached_pts_rel = pts_rel_s
                    else:
                        pts_rel_s = cached_pts_rel
                    x_ref_s = rp + x_arr[step] * e_x + y_arr[step] * e_y + z_arr[step] * e_z
                    rn, pn, yn = float(roll_arr[step]), float(pitch_arr[step]), float(yaw_arr[step])
                    if rn == 0.0 and pn == 0.0 and yn == 0.0:
                        pts_s = x_ref_s[None, :] + pts_rel_s
                    elif rn == 0.0 and yn == 0.0:
                        pts_s = x_ref_s[None, :] + _rot_y(pts_rel_s, pn)
                    else:
                        R_s = _rotation_matrix_321(rn, pn, yn)
                        pts_s = x_ref_s[None, :] + pts_rel_s @ R_s.T
                    h_min = float(np.min(ground.height(pts_s)))
                    if h_min <= 0.0:
                        raise InputError(
                            f"Wing, flap or vortex ring node reaches or crosses the ground plane at step {step} "
                            f"(t = {time[step]:.6g} s, minimum height {h_min:.4g} m)."
                        )

        controls_vary = (ctrl_rig is not None) and ctrl_rig.deflections_vary
        is_stationary = bool(
            (not controls_vary)
            and all(np.all(m_axes[axis][0] == m_axes[axis][0][0]) for axis in _MOTION_AXES)
        )
        at_mean_pose = bool(all(np.all(m_axes[axis][0] == 0.0) for axis in _MOTION_AXES))

        stepper = cls(
            lattice,
            condition,
            S_ref=S_ref,
            b_ref=b_ref,
            c_ref=c_ref,
            ref_point=rp,
            n_steps=n_steps_int,
            dt=dt,
            ground=ground,
            wake_dir=wake_dir,
            te_extension_fraction=te_extension_fraction,
            rc=rc,
            use_cross_surface_core=use_cross_surface_core,
            te_correction=te_correction,
            wake_alignment=wake_alignment,
            backend=backend,
            gust=gust,
            ctrl_rig=ctrl_rig,
            is_stationary=is_stationary,
            at_mean_pose=at_mean_pose,
            m_axes=m_axes,
            ctrl_arrs=ctrl_arrs,
            ctrl_dots=ctrl_dots,
            initial_wake=initial_wake,
            initial_wake_length=initial_wake_length,
            profile_drag=profile_drag,
            aircraft=aircraft,
            polars=polars,
            dynamic_stall=dynamic_stall,
            drag_ratio=drag_ratio,
        )
        stepper.notes.extend(input_notes)
        return stepper

    def min_ground_clearance(
        self,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
        dd_step: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray] | None:
        """Return ``(h_min, lowest_point)`` [m] above ``ground``, or None in free air."""
        if self.ground is None:
            return None
        if self.ctrl_rig is None:
            assert self._wing_pts_rel is not None
            pts_rel = self._wing_pts_rel
        else:
            assert self._fixed_pts is not None
            if dd_step is None:
                dd_use = self.ctrl_rig.dd_edges[min(self.step, self.n_steps)]
            else:
                dd_use = dd_step
            if self._cached_pts_rel is None or self.ctrl_rig.deflections_vary or dd_step is not None:
                deformed_s = _deform_body_geometry(self.ctrl_rig, self.lattice, self.rings, dd_use)
                a_s, b_s, cp_s = deformed_s[0], deformed_s[1], deformed_s[2]
                te_lp_s, te_rp_s = deformed_s[7], deformed_s[8]
                ring_pts = _ring_check_points(deformed_s[4], deformed_s[9])
                pts_rel = np.vstack([self._fixed_pts, a_s, b_s, cp_s, te_lp_s, te_rp_s, ring_pts]) - self.rp[None, :]
                if not self.ctrl_rig.deflections_vary and dd_step is None:
                    self._cached_pts_rel = pts_rel
            else:
                pts_rel = self._cached_pts_rel

        x_ref_s = self.rp + float(x) * self.e_x + float(y) * self.e_y + float(z) * self.e_z
        rn, pn, yn = float(roll), float(pitch), float(yaw)
        if rn == 0.0 and pn == 0.0 and yn == 0.0:
            pts_s = x_ref_s[None, :] + pts_rel
        elif rn == 0.0 and yn == 0.0:
            pts_s = x_ref_s[None, :] + _rot_y(pts_rel, pn)
        else:
            R_s = _rotation_matrix_321(rn, pn, yn)
            pts_s = x_ref_s[None, :] + pts_rel @ R_s.T
        heights = self.ground.height(pts_s)
        idx_min = int(np.argmin(heights))
        return float(heights[idx_min]), pts_s[idx_min].copy()

    def viscous_notes(self, last: int) -> list[str]:
        """Return the strip warnings through the last accepted step."""
        if self._viscous is None:
            return []
        self._viscous.mach = float(np.max(self.local_mach[:last + 1]))
        return self._viscous.report(last, self.ground is not None, self.device == "gpu")

    @_gpu_step_scoped
    def save_state(self) -> _StepperState:
        """Return a snapshot of the mutable time-marching state before the current step."""
        s = self.step
        n_lines = self.n_initial_wake + s
        if self._gpu_state is not None:
            st = self._gpu_state.tensors
            wl = st.get("wake_l_nodes")
            wr = st.get("wake_r_nodes")
            pbl = st.get("prev_base_l")
            pbr = st.get("prev_base_r")
            pg = st.get("prev_gamma")
            p2g = st.get("prev2_gamma")
            return _StepperState(
                step=s,
                viscous=None if st.get("viscous") is None else tuple(v.clone() for v in st["viscous"]),
                # A trial replaces these tensors. Only the convected nodes
                # and the viscous state can change in place.
                prev_base_l=pbl,
                prev_base_r=pbr,
                prev_gamma=pg,
                prev2_gamma=p2g,
                wake_l_nodes=None if (wl is None or n_lines == 0) else wl[:n_lines].clone(),
                wake_r_nodes=None if (wr is None or n_lines == 0) else wr[:n_lines].clone(),
            )
        state = None if self._viscous is None else self._viscous.cpu.get("viscous")
        return _StepperState(
            step=s,
            viscous=None if state is None else tuple(v.copy() for v in state),
            prev_base_l=None if self.prev_base_l is None else self.prev_base_l.copy(),
            prev_base_r=None if self.prev_base_r is None else self.prev_base_r.copy(),
            prev_gamma=None if self.prev_gamma is None else self.prev_gamma.copy(),
            prev2_gamma=None if self.prev2_gamma is None else self.prev2_gamma.copy(),
            wake_l_nodes=(
                None if (self.wake_l_nodes is None or n_lines == 0) else self.wake_l_nodes[:n_lines].copy()
            ),
            wake_r_nodes=(
                None if (self.wake_r_nodes is None or n_lines == 0) else self.wake_r_nodes[:n_lines].copy()
            ),
        )

    @_gpu_step_scoped
    def restore_state(self, saved: _StepperState) -> None:
        """Restore the time-marching state to *saved* so step ``saved.step`` can be repeated."""
        s = int(saved.step)
        self.step = s
        # A repeated step can use a different pose, including the mean-pose
        # trim probe of a frozen free-flight run. Its ground images change.
        self.V_bound_img_load_stat = None
        self.V_bound_img_te_stat = None
        n0 = self.n_initial_wake
        n_lines = n0 + s
        n_w = n0 + s - 1
        if self._gpu_state is not None:
            st = self._gpu_state.tensors
            if self._viscous is not None:
                st["viscous"] = None if saved.viscous is None else tuple(v.clone() for v in saved.viscous)
            st["V_bound_img_load_stat"] = None
            st["V_bound_img_te_stat"] = None
            st["prev_base_l"] = saved.prev_base_l
            st["prev_base_r"] = saved.prev_base_r
            st["prev_gamma"] = saved.prev_gamma
            st["prev2_gamma"] = saved.prev2_gamma
            wl = st.get("wake_l_nodes")
            wr = st.get("wake_r_nodes")
            wcc = st["wake_corners_cur"]
            if wl is not None and saved.wake_l_nodes is not None:
                assert wr is not None and saved.wake_r_nodes is not None
                wl[:n_lines] = saved.wake_l_nodes
                wr[:n_lines] = saved.wake_r_nodes
                if s >= 1 and n_w >= 1:
                    _pack_wake_nodes_gpu(wcc, wl, wr, n_w)
            elif self.gust_fn is None and s >= 1 and n_w >= 1:
                shift_prev_g = float(s - 1) * st["wake_conv"]
                import torch

                torch.add(st["wake_corners_earth"][:n_w], shift_prev_g[None, :, None, :], out=wcc[:n_w])
            return
        if self._viscous is not None:
            self._viscous.cpu["viscous"] = None if saved.viscous is None else tuple(v.copy() for v in saved.viscous)
        self.prev_base_l = None if saved.prev_base_l is None else saved.prev_base_l.copy()
        self.prev_base_r = None if saved.prev_base_r is None else saved.prev_base_r.copy()
        self.prev_gamma = None if saved.prev_gamma is None else saved.prev_gamma.copy()
        self.prev2_gamma = None if saved.prev2_gamma is None else saved.prev2_gamma.copy()
        if self.wake_l_nodes is not None and saved.wake_l_nodes is not None:
            self.wake_l_nodes[:n_lines] = saved.wake_l_nodes
            assert self.wake_r_nodes is not None and saved.wake_r_nodes is not None
            self.wake_r_nodes[:n_lines] = saved.wake_r_nodes
            if s >= 1 and n_w >= 1:
                assert self.wake_corners_cur is not None
                self.wake_corners_cur[:n_w, :, 0, :] = self.wake_l_nodes[1 : n_w + 1]
                self.wake_corners_cur[:n_w, :, 1, :] = self.wake_r_nodes[1 : n_w + 1]
                self.wake_corners_cur[:n_w, :, 2, :] = self.wake_r_nodes[:n_w]
                self.wake_corners_cur[:n_w, :, 3, :] = self.wake_l_nodes[:n_w]
        elif self.gust_fn is None and s >= 1 and n_w >= 1:
            shift_prev = float(s - 1) * self.wake_conv
            assert self.wake_corners_cur is not None and self.wake_corners_earth is not None
            self.wake_corners_cur[:n_w] = self.wake_corners_earth[:n_w] + shift_prev[None, :, None, :]

    def _init_steady_wake_cpu(self) -> None:
        """Populate the ``n_initial_wake`` steady wake rows and steady circulations on the CPU."""
        n0 = self.n_initial_wake
        n_s = self.n_strips
        n_p = self.n_panels
        backend = self.backend
        ground = self.ground
        assert self.wake_corners_cur is not None
        assert self.wake_corners_earth is not None
        assert self.wake_gamma_buf is not None
        assert self.A_bb_real is not None

        ages = np.arange(n0 - 1, -1, -1, dtype=np.float64)[:, None, None]
        conv = self.wake_conv[None, :, :]
        lead_l = self.te_left_b[None, :, :] + ages * conv
        lead_r = self.te_right_b[None, :, :] + ages * conv
        trail_l = lead_l + conv
        trail_r = lead_r + conv

        self.wake_corners_cur[:n0, :, 0, :] = lead_l
        self.wake_corners_cur[:n0, :, 1, :] = lead_r
        self.wake_corners_cur[:n0, :, 2, :] = trail_r
        self.wake_corners_cur[:n0, :, 3, :] = trail_l
        if self.gust_fn is None:
            self.wake_corners_earth[:n0] = self.wake_corners_cur[:n0]
        else:
            assert self.wake_l_nodes is not None and self.wake_r_nodes is not None
            node_ages = np.arange(n0, -1, -1, dtype=np.float64)[:, None, None]
            self.wake_l_nodes[: n0 + 1] = self.te_left_b[None, :, :] + node_ages * conv
            self.wake_r_nodes[: n0 + 1] = self.te_right_b[None, :, :] + node_ages * conv

        A_w_sum = np.zeros((n_p, n_s), dtype=np.float64)
        for r0 in range(0, n0, _WAKE_ROW_CHUNK):
            r1 = min(n0, r0 + _WAKE_ROW_CHUNK)
            n_chunk = r1 - r0
            wc = self.wake_corners_cur[r0:r1].reshape(-1, 4, 3)
            rc_c = self._wake_core_cache.get(self.rc_wake, n_chunk, 0, n_p)
            blk = ring_normal_influence(self.cp_b, self.normal_bc_b, wc, rc_c, backend=backend)
            if ground is not None:
                wc_img = ground.reflect_points(wc)
                blk = blk - ring_normal_influence(self.cp_b, self.normal_bc_b, wc_img, rc_c, backend=backend)
            blk_3d = blk.reshape(n_p, n_chunk, n_s)
            if self.A_wake_stat is not None:
                for k_off in range(n_chunk):
                    age_k = n0 - 1 - (r0 + k_off)
                    self.A_wake_stat[age_k] = blk_3d[:, k_off, :]
            A_w_sum += np.sum(blk_3d, axis=1)

        if ground is None:
            A_steady = self.A_bb_real.copy()
        else:
            img_c0 = ground.reflect_points(self.corners_b)
            img_sn0 = None if self.side_nodes_b is None else ground.reflect_points(self.side_nodes_b)
            A_img0 = ring_normal_influence(
                self.cp_b,
                self.normal_bc_b,
                img_c0,
                self.rc_ring,
                side_nodes=img_sn0,
                side_counts=self.rings.side_counts,
                backend=backend,
            )
            A_bb_mean = self.A_bb_real - A_img0
            if self._seal_b is not None:
                self._seal_b.add(A_bb_mean, self.cp_b, self.rc_ring, normals=self.normal_bc_b,
                                 ground=ground, image_only=True, backend=backend)
            A_steady = A_bb_mean.copy()
            self.lu_Abb = sl.lu_factor(_ring_system(A_bb_mean, self._slope_rows, ground))
            self.prev_pose_ge = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        A_steady[:, self.te_idx] += A_w_sum
        A_steady = _ring_system(A_steady, self._slope_rows, ground)
        rhs_steady = np.sum((-self.V_0[None, :]) * self.normal_bc_b, axis=1)
        if self._viscous is None:
            gamma_steady = sl.solve(A_steady, rhs_steady)
        else:
            lu = sl.lu_factor(A_steady)
            gamma_steady = self._steady_strips(sl.lu_solve(lu, rhs_steady), lu)
        self.wake_gamma_buf[:n0] = gamma_steady[self.te_idx][None, :]
        self._steady_wake_ready = True

    def _fill_steady_wake_vel_cache_cpu(
        self,
        cache: np.ndarray,
        P: np.ndarray,
        rc_wake: np.ndarray | float,
    ) -> None:
        """Populate ages ``0 .. n_initial_wake - 1`` of a stationary CPU wake velocity cache."""
        n0 = self.n_initial_wake
        n_s = self.n_strips
        m = P.shape[0]
        assert self.wake_corners_cur is not None
        for r0 in range(0, n0, _WAKE_ROW_CHUNK):
            r1 = min(n0, r0 + _WAKE_ROW_CHUNK)
            n_chunk = r1 - r0
            wc = self.wake_corners_cur[r0:r1].reshape(-1, 4, 3)
            wc_img = None if self.ground is None else self.ground.reflect_points(wc)
            for i0 in range(0, m, _LOAD_POINT_CHUNK):
                i1 = min(m, i0 + _LOAD_POINT_CHUNK)
                Pc = P[i0:i1]
                rc_c = self._wake_core_cache.get(rc_wake, n_chunk, i0, i1)
                vw = ring_velocity(Pc, wc, rc_c, backend=self.backend)
                if wc_img is not None:
                    vw = vw - ring_velocity(Pc, wc_img, rc_c, backend=self.backend)
                vw_4d = vw.reshape(i1 - i0, n_chunk, n_s, 3)
                for k_off in range(n_chunk):
                    age_k = n0 - 1 - (r0 + k_off)
                    cache[age_k, i0:i1] = vw_4d[:, k_off, :, :]

    def _init_steady_wake_gpu(self) -> None:
        """Populate the ``n_initial_wake`` steady wake rows and steady circulations on the GPU."""
        import torch

        from ventorum.gpu import engine, linalg
        from ventorum.gpu import ring_kernels as RK

        assert self._gpu_state is not None
        st = self._gpu_state.tensors
        dev = engine._dev()
        prec = self.precision
        n0 = self.n_initial_wake
        n_s = self.n_strips
        n_p = self.n_panels
        ground = self.ground

        ages_g = torch.arange(n0 - 1, -1, -1, dtype=torch.float64, device=dev)[:, None, None]
        conv_g = st["wake_conv"][None, :, :]
        lead_l_g = st["te_left_b"][None, :, :] + ages_g * conv_g
        lead_r_g = st["te_right_b"][None, :, :] + ages_g * conv_g
        trail_l_g = lead_l_g + conv_g
        trail_r_g = lead_r_g + conv_g

        wcc = st["wake_corners_cur"]
        wcc[:n0, :, 0, :] = lead_l_g
        wcc[:n0, :, 1, :] = lead_r_g
        wcc[:n0, :, 2, :] = trail_r_g
        wcc[:n0, :, 3, :] = trail_l_g
        if self.gust_fn is None:
            st["wake_corners_earth"][:n0] = wcc[:n0]
        else:
            node_ages_g = torch.arange(n0, -1, -1, dtype=torch.float64, device=dev)[:, None, None]
            st["wake_l_nodes"][: n0 + 1] = st["te_left_b"][None, :, :] + node_ages_g * conv_g
            st["wake_r_nodes"][: n0 + 1] = st["te_right_b"][None, :, :] + node_ages_g * conv_g

        A_w_sum_g = torch.zeros((n_p, n_s), dtype=torch.float64, device=dev)
        A_wake_stat_g = st["A_wake_stat"]
        for r0 in range(0, n0, _WAKE_ROW_CHUNK):
            r1 = min(n0, r0 + _WAKE_ROW_CHUNK)
            n_chunk = r1 - r0
            wc_g = wcc[r0:r1].reshape(-1, 4, 3).contiguous()
            rc_c = _tile_wake_rc_gpu(st["rc_wake"], n_chunk)
            blk_raw = RK.ring_normal_influence_gpu(
                st["cp_b"],
                st["normal_bc_b"],
                wc_g,
                rc_c,
                ground=ground,
                precision=prec,
                out_tensor=True,
            )
            if A_wake_stat_g is not None:
                blk_raw_3d = blk_raw.reshape(n_p, n_chunk, n_s)
                for k_off in range(n_chunk):
                    age_k = n0 - 1 - (r0 + k_off)
                    A_wake_stat_g[age_k] = blk_raw_3d[:, k_off, :]
            blk_f64 = blk_raw.to(torch.float64).reshape(n_p, n_chunk, n_s)
            A_w_sum_g = A_w_sum_g + torch.sum(blk_f64, dim=1)

        if ground is None:
            A_bb_mean_g = st["A_bb_real"]
        else:
            A_img0_signed = RK.ring_normal_influence_gpu(
                st["cp_b"],
                st["normal_bc_b"],
                st["corners_b"],
                st["rc_ring"],
                side_nodes=st["side_nodes_b"],
                side_counts=st["side_counts"],
                ground=ground,
                img_mode=2,
                precision=prec,
                out_tensor=True,
            ).to(torch.float64)
            A_bb_mean_g = st["A_bb_real"] + A_img0_signed
            if self._seal_b is not None:
                self._seal_b.add(A_bb_mean_g, st["cp_b"], self.rc_ring, normals=st["normal_bc_b"],
                                 ground=ground, image_only=True, precision=prec)
            st["lu_Abb"], st["piv_Abb"] = linalg.lu_factor(
                _ring_system(A_bb_mean_g, self._slope_rows, ground, copy=True)
            )
            self.prev_pose_ge = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        A_steady_g = A_bb_mean_g.clone()
        te_idx_g = st["te_idx"]
        A_steady_g[:, te_idx_g] = A_steady_g[:, te_idx_g] + A_w_sum_g
        A_steady_g = _ring_system(A_steady_g, self._slope_rows, ground)
        rhs_steady_g = torch.sum((-st["V_0"][None, :]) * st["normal_bc_b"], dim=1)
        if self._viscous is None:
            gamma_steady_g = linalg.solve(A_steady_g, rhs_steady_g)
        else:
            lu = linalg.lu_factor(A_steady_g)
            gamma_steady_g = self._steady_strips(linalg.lu_solve(*lu, rhs_steady_g[:, None]).squeeze(1), lu)
        st["wake_gamma_buf"][:n0] = gamma_steady_g[te_idx_g].unsqueeze(0).expand(n0, -1)
        self._steady_wake_ready = True

    def _fill_steady_wake_vel_cache_gpu(
        self,
        cache_g: Any,
        P_g: Any,
        rc_wake_g: Any,
    ) -> None:
        """Populate ages ``0 .. n_initial_wake - 1`` of a stationary GPU wake velocity cache."""
        from ventorum.gpu import ring_kernels as RK

        assert self._gpu_state is not None
        st = self._gpu_state.tensors
        n0 = self.n_initial_wake
        n_s = self.n_strips
        m = int(P_g.shape[0])
        wcc = st["wake_corners_cur"]
        for r0 in range(0, n0, _WAKE_ROW_CHUNK):
            r1 = min(n0, r0 + _WAKE_ROW_CHUNK)
            n_chunk = r1 - r0
            wc_g = wcc[r0:r1].reshape(-1, 4, 3).contiguous()
            for i0 in range(0, m, _LOAD_POINT_CHUNK):
                i1 = min(m, i0 + _LOAD_POINT_CHUNK)
                Pc_g = P_g[i0:i1].contiguous()
                rc_c = _tile_wake_rc_gpu(_slice_rc_rows_gpu(rc_wake_g, i0, i1), n_chunk)
                vw = RK.ring_velocity_gpu(
                    Pc_g,
                    wc_g,
                    rc_c,
                    ground=self.ground,
                    precision=self.precision,
                    out_tensor=True,
                )
                vw_4d = vw.reshape(i1 - i0, n_chunk, n_s, 3)
                for k_off in range(n_chunk):
                    age_k = n0 - 1 - (r0 + k_off)
                    cache_g[age_k, i0:i1] = vw_4d[:, k_off, :, :]

    def _record_local_mach(self, step: int, peak_speed: float) -> None:
        """Store the peak onset speed [m/s] of one step as a Mach number [-]."""
        self.local_mach[step] = peak_speed / self._speed_of_sound

    def advance_prescribed(self, step: int | None = None) -> _StepLoads:
        """Advance one step using the pre-sampled prescribed motion and control histories."""
        assert self.m_axes is not None
        s = self.step if step is None else int(step)
        self.step = s
        dd_s = None if self.ctrl_rig is None else self.ctrl_rig.dd_edges[s]
        rate_s = None if self.ctrl_rig is None else self.ctrl_rig.rate_edges[s]
        return self.advance(
            x=float(self.m_axes["x"][0][s]),
            y=float(self.m_axes["y"][0][s]),
            z=float(self.m_axes["z"][0][s]),
            roll=float(self.m_axes["roll"][0][s]),
            pitch=float(self.m_axes["pitch"][0][s]),
            yaw=float(self.m_axes["yaw"][0][s]),
            x_dot=float(self.m_axes["x"][1][s]),
            y_dot=float(self.m_axes["y"][1][s]),
            z_dot=float(self.m_axes["z"][1][s]),
            roll_dot=float(self.m_axes["roll"][1][s]),
            pitch_dot=float(self.m_axes["pitch"][1][s]),
            yaw_dot=float(self.m_axes["yaw"][1][s]),
            dd_step=dd_s,
            rate_step=rate_s,
        )

    def _record_stall(self, normal_force: np.ndarray, speed: np.ndarray) -> None:
        """Lag the potential normal load [N] at the local strip speed [m/s].

        Use the pressure deficiency of J. G. Leishman and T. S. Beddoes
        (1989). Integrate speed over the step [s] with the trapezoidal
        rule. Apply the change of normal coefficient [-] at mid-step.
        The first sample has no pressure deficiency.
        """
        i = self.step
        slot = i % 2
        self._strip_speed[slot] = speed
        cn = self._potential_cn[slot]
        q_area = 0.5 * self.rho * speed**2 * self.strip_area
        cn.fill(0.0)
        np.divide(normal_force, q_area, out=cn, where=q_area > 0.0)
        if i == 0:
            self.local_cl[i] = cn
            return
        previous = self._potential_cn[1 - slot]
        ds = self.dt * (speed + self._strip_speed[1 - slot]) / self.lattice.chord
        half = np.exp(-0.5 * ds / _PRESSURE_LAG_TP)
        deficiency = (previous - self.local_cl[i - 1]) * half**2 + (cn - previous) * half
        self.local_cl[i] = cn - deficiency

    def _steady_strips(self, gamma, lu):
        """Match the mean circulation [m^2/s] before filling the steady wake."""
        onset = np.broadcast_to(self.V_0, (self.n_strips, 3))
        speed = np.full(self.n_strips, self.V_inf)
        angle = self._strip_angle(onset, None)
        return self._viscous.correct(self, gamma, lu, onset, speed, None, self.rp, angle, steady=True)

    def _strip_angle(self, onset, rotation):
        """Return the kinematic angle [rad] in each moving section plane."""
        body = onset if rotation is None else onset @ rotation
        return np.arctan2(np.sum(body * self.lattice.normal, axis=1), np.sum(body * self.lattice.chord_dir, axis=1))

    def _section_flow(
        self,
        R: np.ndarray | None,
        x_ref: np.ndarray,
        v_trans: np.ndarray,
        omega: np.ndarray,
        time: float,
        load_points: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Get quarter-chord arms [m], onset and speed [m/s] and the load gust [m/s].

        Evaluate the gust at the load points and quarter chords in one batch.
        """
        arm = self._qc_arm if R is None else self._qc_arm @ R.T
        onset = self.V_0 - v_trans - cross3(omega[None, :], arm)
        gust_load = None
        if self.gust_fn is not None:
            gust = _eval_gust(self.gust_fn, np.vstack((load_points, x_ref + arm)), time)
            onset += gust[-self.n_strips:]
            gust_load = gust[:-self.n_strips]
        if self._viscous is not None:
            # The pitch rate uses three-quarter-chord kinematics. Do not
            # differentiate the circulation response inside strip Newton.
            offset = 0.5 * self.lattice.chord[:, None] * self.lattice.chord_dir
            arm_75 = arm + (offset if R is None else offset @ R.T)
            velocity = self.V_0 - v_trans - cross3(omega[None, :], arm_75)
            if self.gust_fn is not None:
                velocity += _eval_gust(self.gust_fn, x_ref + arm_75, time)
            self._kinematic = self._strip_angle(velocity, R)
        return arm, onset, np.linalg.norm(onset, axis=1), gust_load

    def set_drag_ratio(self, controls0: dict[str, float]) -> None:
        """Take |W| / |U| of the profile drag of each strip from the steady state at the t = 0 controls [rad].

        It does nothing without a profile drag or without the function of the
        steady state (``drag_ratio``).
        """
        if self._drag_ratio_of is not None and (self._section_drag_groups or self._viscous is not None):
            self._drag_ratio = np.asarray(self._drag_ratio_of(controls0), dtype=np.float64)

    def _section_loads(
        self,
        strip_gamma: np.ndarray,
        R: np.ndarray | None,
        arm: np.ndarray,
        onset: np.ndarray,
        speed: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Return polar loads [N, N m] in mean axes.

        Use the steady section couple of the loads
        (:mod:`ventorum.aero.section_couple`): ``q_s c^2 width Cm_eff`` about
        the span axis of each strip, which turns with the body, or normal to
        the onset when the onset has a part along the span. Here ``q_s`` is
        the pressure of the onset in the section plane [Pa], ``c`` and
        ``width`` are lengths [m] and ``Cm_eff`` is unitless.
        The onset [m/s] at the moved quarter chord includes the gust and
        rigid-body velocity. Geometric camber already supplies its section
        moment. For profile drag, add the polar force along that onset
        and its quarter-chord moment (Düssler and Palacios, 2024, equations
        9 to 15, and Li et al., 2022, section 2.2.4). As in the steady
        VLM, infer the effective angle from circulation and the section
        slope. Düssler and Palacios take the incidence from the total
        section lift with a 2 pi slope and an averaged section velocity;
        here the circulatory lift (no added-mass part) at the quarter
        chord is used, so that the steady VLM and the march agree. This
        correction does not change the ring strengths.

        Parameters
        ----------
        strip_gamma : numpy.ndarray
            Strip circulation [m^2/s], shape (n_strips,).
        R : numpy.ndarray or None
            Body-to-mean rotation [-], shape (3, 3), or None for identity.
        arm : numpy.ndarray
            Quarter-chord moment arms [m], shape (n_strips, 3).
        onset : numpy.ndarray
            Relative onset velocities [m/s], shape (n_strips, 3).
        speed : numpy.ndarray
            Relative onset speeds [m/s], shape (n_strips,).

        Returns
        -------
        drag : numpy.ndarray or None
            Profile force [N] per strip, shape (n_strips, 3), or None.
        moment : numpy.ndarray
            Sum of pitch couples and drag moments [N m], shape (3,).
        """
        lattice = self.lattice
        cl = 2.0 * strip_gamma / (np.maximum(speed, 1e-300) * lattice.chord)

        direction = onset / np.maximum(speed[:, None], 1e-300)
        alpha_eff = lattice.alpha_L0 + cl / np.maximum(lattice.a0, 1e-9)
        drag = None
        if self._section_drag_groups or self._viscous is not None:
            if self._viscous is not None:
                cd = self._viscous.cd
            else:
                cd = np.zeros(self.n_strips)
                for airfoil, indices in self._section_drag_groups:
                    cd[indices] = section_cd(airfoil, alpha_eff[indices])
            magnitude = 0.5 * self.rho * (speed * self._drag_ratio)**2 * lattice.chord * lattice.width * cd
            drag = magnitude[:, None] * direction
            drag_moment = np.sum(cross3(arm, drag), axis=0)
            if not self._section_moment_groups and self._viscous is None:
                return drag, drag_moment
        if self._viscous is not None:
            cm, cm0 = self._viscous.cm, self._viscous.cm0
        else:
            cm = np.zeros(self.n_strips, dtype=np.float64)
            for airfoil, indices in self._section_moment_groups:
                cm[indices] = section_cm(airfoil, alpha_eff[indices])
            cm0 = self._section_cm0
        geometry = couple_geometry(lattice)
        # The speed ratio and the flap moment are those of the body frame.
        body = direction if R is None else direction @ R
        couple = section_plane_couple(lattice, body, cm, cm0, geometry.flap_cm)
        # With flow along the span, the couple turns normal to the onset (about the span axis without it).
        along, chordwise = couple_axis_parts(lattice.chord_dir, lattice.dl, body)
        axis = geometry.axis * along[:, None] + lattice.chord_dir * chordwise[:, None]
        axis = axis if R is None else axis @ R.T
        moments = 0.5 * self.rho * speed ** 2 * lattice.chord ** 2 * lattice.width * couple
        moment = np.sum(moments[:, None] * axis, axis=0)
        if drag is not None:
            moment += drag_moment
        return drag, moment

    def advance(
        self,
        *,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
        x_dot: float,
        y_dot: float,
        z_dot: float,
        roll_dot: float,
        pitch_dot: float,
        yaw_dot: float,
        dd_step: np.ndarray | None = None,
        rate_step: np.ndarray | None = None,
    ) -> _StepLoads:
        """Advance step ``self.step`` for the given pose, rates and control deflections."""
        if self._gpu_state is not None:
            return self._advance_gpu(
                x=x,
                y=y,
                z=z,
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                x_dot=x_dot,
                y_dot=y_dot,
                z_dot=z_dot,
                roll_dot=roll_dot,
                pitch_dot=pitch_dot,
                yaw_dot=yaw_dot,
                dd_step=dd_step,
                rate_step=rate_step,
            )
        step = self.step
        xn, yn, zn = float(x), float(y), float(z)
        roll_n, pitch_n, yaw_n = float(roll), float(pitch), float(yaw)
        xd, yd, zd = float(x_dot), float(y_dot), float(z_dot)
        roll_d, pitch_d, yaw_d = float(roll_dot), float(pitch_dot), float(yaw_dot)

        rp = self.rp
        e_x, e_y, e_z = self.e_x, self.e_y, self.e_z
        rings = self.rings
        lattice = self.lattice
        ground = self.ground
        backend = self.backend
        ctrl_rig = self.ctrl_rig

        x_ref = rp + xn * e_x + yn * e_y + zn * e_z
        v_trans = xd * e_x + yd * e_y + zd * e_z
        omega_g = _angular_velocity_321(pitch_n, yaw_n, roll_d, pitch_d, yaw_d)

        if roll_n == 0.0 and pitch_n == 0.0 and yaw_n == 0.0:
            R: np.ndarray | None = None
            pitch_only: float | None = None
        elif roll_n == 0.0 and yaw_n == 0.0:
            R = _rotation_matrix_321(0.0, pitch_n, 0.0)
            pitch_only = pitch_n
        else:
            R = _rotation_matrix_321(roll_n, pitch_n, yaw_n)
            pitch_only = None

        ctrl_changed = False
        if self.controls_vary and ctrl_rig is not None:
            dd_use = ctrl_rig.dd_edges[step] if dd_step is None else dd_step
            if self.prev_dd is None or not np.array_equal(dd_use, self.prev_dd):
                (
                    self.a_b,
                    self.b_b,
                    self.cp_b,
                    self.normal_bc_b,
                    self.corners_b,
                    self.te_left_b,
                    self.te_right_b,
                    self.te_l_phys_b,
                    self.te_r_phys_b,
                    self.side_nodes_b,
                    self.a_kink_b,
                    self.b_kink_b,
                    self.leg_normal_b,
                ) = _deform_body_geometry(ctrl_rig, lattice, rings, dd_use)
                old_rc_load_u_wake = self.rc_load_u_wake
                (
                    self.P_load_u_b,
                    self.arm_b,
                    self.arm_u_b,
                    self.seg_vec_b,
                    self.seg_normal_b,
                    self.load_unique_idx,
                    self.load_inv_idx,
                    self.rc_load_u_ring,
                    self.rc_load_u_wake,
                    self.p_te_b,
                    self.l_te_b,
                    self.arm_te_b,
                    self.area_vec_b,
                    self.arm_ring_b,
                    self.area_moment_vec_b,
                ) = _build_body_load_geometry(
                    lattice,
                    rings,
                    rp,
                    self.a_b,
                    self.b_b,
                    self.corners_b,
                    self.te_l_phys_b,
                    self.te_r_phys_b,
                    self.side_nodes_b,
                    self.a_kink_b,
                    self.b_kink_b,
                    self.leg_normal_b,
                    self.rc_load_ring,
                    self.rc_load_wake,
                )
                self._update_joint_legs()
                self.rc_load_u_wake = self._wake_core_cache.reuse(old_rc_load_u_wake, self.rc_load_u_wake)
                _update_bound_influence_blocks(
                    self.A_bb_real,
                    ctrl_rig,
                    self.cp_b,
                    self.normal_bc_b,
                    self.corners_b,
                    self.side_nodes_b,
                    rings.side_counts,
                    self.rc_ring,
                    backend=backend,
                )
                if self._viscous is None:
                    self._slope_rows = _ring_slope_rows(lattice, (self.a_b, self.b_b, self.cp_b, self.normal_bc_b))
                if self._seal_b is not None:
                    self._seal_b = _seal_core_paths(
                        lattice, rings, self.corners_b, self.a_kink_b, self.b_kink_b, self.te_l_phys_b, self.te_r_phys_b,
                    )
                    self._seal_b.add(self.A_bb_real, self.cp_b, self.rc_ring, normals=self.normal_bc_b,
                                     backend=backend)
                if ground is None:
                    self.lu_Abb = sl.lu_factor(_ring_system(self.A_bb_real, self._slope_rows, None, copy=True))
                self.prev_dd = dd_use.copy()
                self.prev_pose_ge = None
                ctrl_changed = True

        n0 = self.n_initial_wake
        n_active = n0 + step
        if step == 0 and n0 > 0:
            self._init_steady_wake_cpu()

        cp, normal_bc, corners, te_left, te_right, side_nodes = _move_wing_geometry(
            self.cp_b,
            self.normal_bc_b,
            self.corners_b,
            self.te_left_b,
            self.te_right_b,
            self.side_nodes_b,
            rp,
            x_ref,
            R,
            pitch_only,
        )

        if ctrl_rig is not None:
            rate_use = ctrl_rig.rate_edges[step] if rate_step is None else rate_step
            v_fl_cp_b, v_fl_load_b, v_fl_te_b = _compute_flap_velocities(
                ctrl_rig,
                lattice,
                rings,
                rate_use,
                self.a_b,
                self.b_b,
                self.cp_b,
                self.te_l_phys_b,
                self.te_r_phys_b,
                self.a_kink_b,
                self.b_kink_b,
            )
            v_fl_cp = _rotate_vecs(v_fl_cp_b, R, pitch_only)
            v_fl_load = _rotate_vecs(v_fl_load_b, R, pitch_only)
            v_fl_te = _rotate_vecs(v_fl_te_b, R, pitch_only)
        else:
            v_fl_cp = None
            v_fl_load = None
            v_fl_te = None

        t_now = float(self.time[step])
        gust_fn = self.gust_fn
        if gust_fn is None:
            gust_ref_step = np.zeros(3, dtype=np.float64)
            shift_conv = float(step) * self.wake_conv
            base_l = te_left - shift_conv
            base_r = te_right - shift_conv
            if step == 0 and n0 > 0:
                # The first shed row starts at the leading edge of the steady
                # wake, so the wake stays continuous when the march starts
                # away from the mean pose (as in the gust path).
                base_l = self.wake_corners_earth[n0 - 1, :, 0, :].copy()
                base_r = self.wake_corners_earth[n0 - 1, :, 1, :].copy()

            if step > 0:
                row_idx = n0 + step - 1
                self.wake_corners_earth[row_idx, :, 0, :] = base_l
                self.wake_corners_earth[row_idx, :, 1, :] = base_r
                self.wake_corners_earth[row_idx, :, 2, :] = self.prev_base_r
                self.wake_corners_earth[row_idx, :, 3, :] = self.prev_base_l
                self.wake_gamma_buf[row_idx] = self.prev_gamma[self.te_idx]
                self.wake_corners_cur[:n_active] = self.wake_corners_earth[:n_active] + shift_conv[None, :, None, :]
        else:
            assert self.wake_l_nodes is not None and self.wake_r_nodes is not None
            gust_ref_step = _eval_gust(gust_fn, x_ref[None, :], t_now)[0]
            if step == 0:
                if n0 == 0:
                    self.wake_l_nodes[0] = te_left
                    self.wake_r_nodes[0] = te_right
            else:
                _advect_wake_nodes_rk4(
                    self.wake_l_nodes,
                    self.wake_r_nodes,
                    n_active,
                    self.v_base_wake,
                    gust_fn,
                    float(self.time[step - 1]),
                    self.dt,
                    ground,
                )
                self.wake_l_nodes[n_active] = te_left
                self.wake_r_nodes[n_active] = te_right
                self.wake_corners_cur[:n_active, :, 0, :] = self.wake_l_nodes[1 : n_active + 1]
                self.wake_corners_cur[:n_active, :, 1, :] = self.wake_r_nodes[1 : n_active + 1]
                self.wake_corners_cur[:n_active, :, 2, :] = self.wake_r_nodes[:n_active]
                self.wake_corners_cur[:n_active, :, 3, :] = self.wake_l_nodes[:n_active]
                self.wake_gamma_buf[n_active - 1] = self.prev_gamma[self.te_idx]
            base_l = None
            base_r = None

        seal = None if self._seal_b is None else self._seal_b.moved(rp, x_ref, R)
        if ground is not None:
            pose_key = (xn, yn, zn, roll_n, pitch_n, yaw_n)
            pose_changed = (self.prev_pose_ge is None) or (pose_key != self.prev_pose_ge) or ctrl_changed
            if pose_changed:
                img_corners = ground.reflect_points(corners)
                img_sn = None if side_nodes is None else ground.reflect_points(side_nodes)
                A_img = ring_normal_influence(
                    cp,
                    normal_bc,
                    img_corners,
                    self.rc_ring,
                    side_nodes=img_sn,
                    side_counts=rings.side_counts,
                    backend=backend,
                )
                bound = self.A_bb_real - A_img
                if seal is not None:
                    seal.add(bound, cp, self.rc_ring, normals=normal_bc, ground=ground,
                             image_only=True, backend=backend)
                self.lu_Abb = sl.lu_factor(_ring_system(bound, self._slope_rows, ground))
                self.prev_pose_ge = pose_key

        v_surf_cp = v_trans[None, :] + cross3(omega_g[None, :], cp - x_ref[None, :])
        if v_fl_cp is not None:
            v_surf_cp = v_surf_cp + v_fl_cp
        v_onset_cp = self.V_0[None, :] if gust_fn is None else self.V_0[None, :] + _eval_gust(gust_fn, cp, t_now)
        self._record_local_mach(step, float(np.max(np.linalg.norm(v_onset_cp - v_surf_cp, axis=1))))
        rhs = np.sum((v_surf_cp - v_onset_cp) * normal_bc, axis=1)

        if n_active > 0:
            if self.A_wake_stat is not None:
                if step > 0:
                    age = n_active - 1
                    wc_age = self.wake_corners_cur[0]
                    rc_c = self._wake_core_cache.get(self.rc_wake, 1, 0, cp.shape[0])
                    blk = ring_normal_influence(cp, normal_bc, wc_age, rc_c, backend=backend)
                    if ground is not None:
                        blk -= ring_normal_influence(
                            cp, normal_bc, ground.reflect_points(wc_age), rc_c, backend=backend,
                        )
                    self.A_wake_stat[age] = blk
                gamma_by_age = self.wake_gamma_buf[:n_active][::-1]
                rhs -= np.einsum("rms,rs->m", self.A_wake_stat[:n_active], gamma_by_age)
            else:
                rhs -= _wake_normal_rhs(
                    cp,
                    normal_bc,
                    self.wake_corners_cur,
                    self.wake_gamma_buf,
                    n_active,
                    self.rc_wake,
                    ground=ground,
                    backend=backend,
                    core_cache=self._wake_core_cache,
                )

        gamma_n = sl.lu_solve(self.lu_Abb, rhs)

        if R is None:
            arm_all = self.arm_b
            arm_u = self.arm_u_b
            seg_vec = self.seg_vec_b
            seg_normal = self.seg_normal_b
            arm_te = self.arm_te_b
            l_te = self.l_te_b
            area_vec = self.area_vec_b
            arm_ring = self.arm_ring_b
            area_moment_vec = self.area_moment_vec_b
        else:
            arm_all = _rotate_vecs(self.arm_b, R, pitch_only)
            arm_u = arm_all[self.load_unique_idx]
            seg_vec = _rotate_vecs(self.seg_vec_b, R, pitch_only)
            seg_normal = _rotate_vecs(self.seg_normal_b, R, pitch_only)
            arm_te = _rotate_vecs(self.arm_te_b, R, pitch_only)
            l_te = _rotate_vecs(self.l_te_b, R, pitch_only)
            area_vec = _rotate_vecs(self.area_vec_b, R, pitch_only)
            arm_ring = _rotate_vecs(self.arm_ring_b, R, pitch_only)
            area_moment_vec = (
                None if self.area_moment_vec_b is None else _rotate_vecs(self.area_moment_vec_b, R, pitch_only)
            )
        P_load_u = x_ref[None, :] + arm_u
        p_te = x_ref[None, :] + arm_te
        arm_qc, onset, speed, gust_load = self._section_flow(R, x_ref, v_trans, omega_g, t_now, P_load_u)
        if self._viscous is not None:
            gamma_n = self._viscous.correct(self, gamma_n, self.lu_Abb, onset, speed, R, x_ref, self._kinematic)

        if self.V_bound_load_b is not None:
            v_real_b = self.V_bound_load_b.swapaxes(1, 2) @ gamma_n
            v_ind_u = _rotate_vecs(v_real_b, R, pitch_only)
            if ground is not None:
                if self.is_stationary and self.cache_bound_load:
                    if self.V_bound_img_load_stat is None:
                        img_c = ground.reflect_points(corners)
                        img_s = None if side_nodes is None else ground.reflect_points(side_nodes)
                        self.V_bound_img_load_stat = ring_velocity(
                            P_load_u,
                            img_c,
                            self.rc_load_u_ring,
                            side_nodes=img_s,
                            side_counts=rings.side_counts,
                            backend=backend,
                        )
                    v_ind_u = v_ind_u - (self.V_bound_img_load_stat.swapaxes(1, 2) @ gamma_n)
                else:
                    v_ind_u = v_ind_u + _bound_velocity_at(
                        P_load_u,
                        corners,
                        side_nodes,
                        rings.side_counts,
                        gamma_n,
                        self.rc_load_u_ring,
                        ground=ground,
                        backend=backend,
                        image_only=True,
                    )
        else:
            v_ind_u = _bound_velocity_at(
                P_load_u,
                corners,
                side_nodes,
                rings.side_counts,
                gamma_n,
                self.rc_load_u_ring,
                ground=ground,
                backend=backend,
                image_only=False,
            )

        if n_active > 0:
            if self.V_wake_load_stat is not None:
                if step == 0:
                    self._fill_steady_wake_vel_cache_cpu(self.V_wake_load_stat, P_load_u, self.rc_load_u_wake)
                else:
                    age = n_active - 1
                    wc_age = self.wake_corners_cur[0]
                    rc_c = self._wake_core_cache.get(self.rc_load_u_wake, 1, 0, P_load_u.shape[0])
                    v_row = ring_velocity(P_load_u, wc_age, rc_c, backend=backend)
                    if ground is not None:
                        v_row -= ring_velocity(
                            P_load_u, ground.reflect_points(wc_age), rc_c, backend=backend,
                        )
                    self.V_wake_load_stat[age] = v_row
                gamma_by_age = self.wake_gamma_buf[:n_active][::-1]
                v_ind_u = v_ind_u + _wake_age_contraction(self.V_wake_load_stat[:n_active], gamma_by_age)
            else:
                v_ind_u = v_ind_u + _wake_velocity_at(
                    P_load_u,
                    self.wake_corners_cur,
                    self.wake_gamma_buf,
                    n_active,
                    self.rc_load_u_wake,
                    ground=ground,
                    backend=backend,
                    core_cache=self._wake_core_cache,
                )

        if seal is not None:
            seal.add(v_ind_u, P_load_u, self.rc_load_u_ring, gamma=gamma_n, ground=ground, backend=backend)
        v_ind_load = v_ind_u[self.load_inv_idx]
        if self._joint_legs is not None:
            v_ind_load[self.n_panels:] -= _rotate_vecs(self._joint_legs.velocity(gamma_n), R, pitch_only)

        v_surf_load = v_trans[None, :] + cross3(omega_g[None, :], arm_all)
        if v_fl_load is not None:
            v_surf_load = v_surf_load + v_fl_load
        v_onset_load = self.V_0[None, :] if gust_load is None else self.V_0[None, :] + gust_load[self.load_inv_idx]
        V_tot = v_onset_load - v_surf_load + v_ind_load
        V_eff = V_tot - np.sum(V_tot * seg_normal, axis=1, keepdims=True) * seg_normal

        g_hs = _rings_to_horseshoe(gamma_n, rings.n_chord)
        g_leg = leg_strength(lattice, g_hs)
        g_all = np.concatenate([g_hs] + [g_leg] * self.n_leg_sets)

        F_seg = (self.rho * g_all * self.seg_scale)[:, None] * cross3(V_eff, seg_vec)
        F_tot = np.sum(F_seg, axis=0)
        M_tot = np.sum(cross3(arm_all, F_seg), axis=0)
        s_lift = np.zeros(self.n_strips, dtype=np.float64)
        np.add.at(s_lift, self.eval_strips, F_seg @ self.L_0)
        # The potential load excludes the polar drag. Each set of segments
        # has the same strip and chord order as the bound panels.
        strip_force = F_seg.reshape(-1, self.n_strips, rings.n_chord, 3).sum(axis=(0, 2))
        if self._viscous is not None or self._section_moment_groups or self._section_drag_groups:
            drag, moment = self._section_loads(gamma_n[self.te_idx], R, arm_qc, onset, speed)
            M_tot += moment
            if drag is not None:
                F_tot += drag.sum(axis=0)
                s_lift += drag @ self.L_0

        if step >= 2:
            dG_dt = (3.0 * gamma_n - 4.0 * self.prev_gamma + self.prev2_gamma) / (2.0 * self.dt)
        elif step == 1:
            dG_dt = (gamma_n - self.prev_gamma) / self.dt
        else:
            dG_dt = None

        if dG_dt is not None:
            coef_am = self.rho * dG_dt
            F_am = coef_am[:, None] * area_vec
            F_tot = F_tot + np.sum(F_am, axis=0)
            if area_moment_vec is not None:
                M_tot = M_tot + np.sum(coef_am[:, None] * area_moment_vec, axis=0)
            else:
                M_tot = M_tot + np.sum(cross3(arm_ring, F_am), axis=0)
            np.add.at(s_lift, rings.panel_strip, F_am @ self.L_0)
            strip_force += F_am.reshape(self.n_strips, rings.n_chord, 3).sum(axis=1)

        if self.te_correction and n_active >= 1:
            if self.V_bound_te_b is not None:
                v_te_real = self.V_bound_te_b.swapaxes(1, 2) @ gamma_n
                v_ind_te = _rotate_vecs(v_te_real, R, pitch_only)
                if ground is not None:
                    if self.is_stationary:
                        if self.V_bound_img_te_stat is None:
                            img_c = ground.reflect_points(corners)
                            img_s = None if side_nodes is None else ground.reflect_points(side_nodes)
                            self.V_bound_img_te_stat = ring_velocity(
                                p_te,
                                img_c,
                                self.rc_te_ring,
                                side_nodes=img_s,
                                side_counts=rings.side_counts,
                                backend=backend,
                            )
                        v_ind_te = v_ind_te - (self.V_bound_img_te_stat.swapaxes(1, 2) @ gamma_n)
                    else:
                        v_ind_te = v_ind_te + _bound_velocity_at(
                            p_te,
                            corners,
                            side_nodes,
                            rings.side_counts,
                            gamma_n,
                            self.rc_te_ring,
                            ground=ground,
                            backend=backend,
                            image_only=True,
                        )
            else:
                v_ind_te = _bound_velocity_at(
                    p_te,
                    corners,
                    side_nodes,
                    rings.side_counts,
                    gamma_n,
                    self.rc_te_ring,
                    ground=ground,
                    backend=backend,
                    image_only=False,
                )

            if self.V_wake_te_stat is not None:
                if step == 0:
                    self._fill_steady_wake_vel_cache_cpu(self.V_wake_te_stat, p_te, self.rc_te_wake)
                else:
                    age = n_active - 1
                    wc_age = self.wake_corners_cur[0]
                    rc_c = self._wake_core_cache.get(self.rc_te_wake, 1, 0, p_te.shape[0])
                    v_row_te = ring_velocity(p_te, wc_age, rc_c, backend=backend)
                    if ground is not None:
                        v_row_te -= ring_velocity(
                            p_te, ground.reflect_points(wc_age), rc_c, backend=backend,
                        )
                    self.V_wake_te_stat[age] = v_row_te
                gamma_by_age = self.wake_gamma_buf[:n_active][::-1]
                v_ind_te = v_ind_te + _wake_age_contraction(self.V_wake_te_stat[:n_active], gamma_by_age)
            else:
                v_ind_te = v_ind_te + _wake_velocity_at(
                    p_te,
                    self.wake_corners_cur,
                    self.wake_gamma_buf,
                    n_active,
                    self.rc_te_wake,
                    ground=ground,
                    backend=backend,
                    core_cache=self._wake_core_cache,
                )

            if seal is not None:
                seal.add(v_ind_te, p_te, self.rc_te_ring, gamma=gamma_n, ground=ground, backend=backend)
            v_surf_te = v_trans[None, :] + cross3(omega_g[None, :], arm_te)
            if v_fl_te is not None:
                v_surf_te = v_surf_te + v_fl_te
            v_onset_te = self.V_0[None, :] if gust_fn is None else self.V_0[None, :] + _eval_gust(gust_fn, p_te, t_now)
            V_te = v_onset_te - v_surf_te + v_ind_te
            dg_te = self.f_te * (self.wake_gamma_buf[n_active - 1] - gamma_n[self.te_idx])
            F_te = (self.rho * dg_te)[:, None] * cross3(V_te, l_te)
            F_tot = F_tot + np.sum(F_te, axis=0)
            M_tot = M_tot + np.sum(cross3(arm_te, F_te), axis=0)
            s_lift = s_lift + (F_te @ self.L_0)
            strip_force += F_te

        normal = lattice.normal if R is None else lattice.normal @ R.T
        self._record_stall(np.sum(strip_force * normal, axis=1), speed)
        CL_step = float((F_tot @ self.L_0) / self.qS)
        CD_step = float((F_tot @ self.d_0) / self.qS)
        CY_step = float((F_tot @ self.S_0) / self.qS)
        Cl_step = float(-M_tot[0] / (self.qS * self.b_ref))
        Cm_step = float(M_tot[1] / (self.qS * self.c_ref))
        Cn_step = float(-M_tot[2] / (self.qS * self.b_ref))
        strip_cl_step = s_lift / (self.q_inf * self.strip_area)

        self.prev_base_l = base_l
        self.prev_base_r = base_r
        self.prev2_gamma = self.prev_gamma
        self.prev_gamma = gamma_n
        self.step = step + 1

        return _StepLoads(
            CL=CL_step,
            CD=CD_step,
            CY=CY_step,
            Cl=Cl_step,
            Cm=Cm_step,
            Cn=Cn_step,
            strip_cl=strip_cl_step,
            gust_ref=gust_ref_step,
            F_tot=F_tot,
            M_tot=M_tot,
        )

    def _advance_gpu(self, **kwargs: Any) -> _StepLoads:
        """Advance one step on the GPU; a release of the GPU data waits until the step ends."""
        assert self._gpu_state is not None
        with self._gpu_state.step_scope():
            return self._advance_gpu_step(**kwargs)

    def _advance_gpu_step(
        self,
        *,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
        x_dot: float,
        y_dot: float,
        z_dot: float,
        roll_dot: float,
        pitch_dot: float,
        yaw_dot: float,
        dd_step: np.ndarray | None = None,
        rate_step: np.ndarray | None = None,
    ) -> _StepLoads:
        """Advance step ``self.step`` on the GPU using Warp ring kernels and PyTorch LU."""
        import torch

        from ventorum.gpu import engine, linalg
        from ventorum.gpu import ring_kernels as RK

        assert self._gpu_state is not None
        st = self._gpu_state.tensors
        prec = self.precision

        step = self.step
        xn, yn, zn = float(x), float(y), float(z)
        roll_n, pitch_n, yaw_n = float(roll), float(pitch), float(yaw)
        xd, yd, zd = float(x_dot), float(y_dot), float(z_dot)
        roll_d, pitch_d, yaw_d = float(roll_dot), float(pitch_dot), float(yaw_dot)

        rp = self.rp
        e_x, e_y, e_z = self.e_x, self.e_y, self.e_z
        rings = self.rings
        lattice = self.lattice
        ground = self.ground
        ctrl_rig = self.ctrl_rig

        x_ref = rp + xn * e_x + yn * e_y + zn * e_z
        v_trans = xd * e_x + yd * e_y + zd * e_z
        omega_g = _angular_velocity_321(pitch_n, yaw_n, roll_d, pitch_d, yaw_d)

        # Upload the pose, translation and rates in one transfer.
        pose = st["pose"]
        R = None if roll_n == pitch_n == yaw_n == 0.0 else _rotation_matrix_321(roll_n, pitch_n, yaw_n)
        data = (x_ref, v_trans, omega_g) if R is None else (x_ref, v_trans, omega_g, R)
        packed = torch.from_numpy(np.vstack(data))
        pose[:len(packed)].copy_(packed, non_blocking=True)
        x_ref_g, v_trans_g, omega_g_g = pose[:3]
        R_g = None if R is None else pose[3:]
        sc_g = st["side_counts"]

        ctrl_changed = False
        if self.controls_vary and ctrl_rig is not None:
            dd_use = ctrl_rig.dd_edges[step] if dd_step is None else dd_step
            if self.prev_dd is None or not np.array_equal(dd_use, self.prev_dd):
                (
                    self.a_b,
                    self.b_b,
                    self.cp_b,
                    self.normal_bc_b,
                    self.corners_b,
                    self.te_left_b,
                    self.te_right_b,
                    self.te_l_phys_b,
                    self.te_r_phys_b,
                    self.side_nodes_b,
                    self.a_kink_b,
                    self.b_kink_b,
                    self.leg_normal_b,
                ) = _deform_body_geometry(ctrl_rig, lattice, rings, dd_use)
                (
                    self.P_load_u_b,
                    self.arm_b,
                    self.arm_u_b,
                    self.seg_vec_b,
                    self.seg_normal_b,
                    self.load_unique_idx,
                    self.load_inv_idx,
                    self.rc_load_u_ring,
                    self.rc_load_u_wake,
                    self.p_te_b,
                    self.l_te_b,
                    self.arm_te_b,
                    self.area_vec_b,
                    self.arm_ring_b,
                    self.area_moment_vec_b,
                ) = _build_body_load_geometry(
                    lattice,
                    rings,
                    rp,
                    self.a_b,
                    self.b_b,
                    self.corners_b,
                    self.te_l_phys_b,
                    self.te_r_phys_b,
                    self.side_nodes_b,
                    self.a_kink_b,
                    self.b_kink_b,
                    self.leg_normal_b,
                    self.rc_load_ring,
                    self.rc_load_wake,
                )
                self._update_joint_legs()
                self._upload_body_geometry_gpu()
                _update_bound_influence_blocks_gpu(
                    st["A_bb_real"],
                    st["moving_col_panels"],
                    st["moving_row_panels"],
                    st["fixed_col_panels"],
                    st["cp_b"],
                    st["normal_bc_b"],
                    st["corners_b"],
                    st["side_nodes_b"],
                    sc_g,
                    st["rc_ring"],
                    precision=prec,
                )
                if self._viscous is None:
                    self._slope_rows = _ring_slope_rows(lattice, (self.a_b, self.b_b, self.cp_b, self.normal_bc_b))
                if self._seal_b is not None:
                    self._seal_b = _seal_core_paths(
                        lattice, rings, self.corners_b, self.a_kink_b, self.b_kink_b, self.te_l_phys_b, self.te_r_phys_b,
                    )
                    self._seal_b.add(st["A_bb_real"], st["cp_b"], self.rc_ring, normals=st["normal_bc_b"],
                                     precision=prec)
                if ground is None:
                    st["lu_Abb"], st["piv_Abb"] = linalg.lu_factor(
                        _ring_system(st["A_bb_real"], self._slope_rows, None, copy=True)
                    )
                self.prev_dd = dd_use.copy()
                self.prev_pose_ge = None
                ctrl_changed = True

        n0 = self.n_initial_wake
        n_active = n0 + step
        if step == 0 and n0 > 0:
            self._init_steady_wake_gpu()

        cp_g, normal_bc_g, corners_g, te_left_g, te_right_g, side_nodes_g = _move_wing_geometry_gpu(
            st["cp_b"],
            st["normal_bc_b"],
            st["corners_b"],
            st["te_left_b"],
            st["te_right_b"],
            st["side_nodes_b"],
            st["rp"],
            x_ref_g,
            R_g,
        )

        if ctrl_rig is not None:
            rate_use = ctrl_rig.rate_edges[step] if rate_step is None else rate_step
            v_fl_cp_b, v_fl_load_b, v_fl_te_b = _compute_flap_velocities(
                ctrl_rig,
                lattice,
                rings,
                rate_use,
                self.a_b,
                self.b_b,
                self.cp_b,
                self.te_l_phys_b,
                self.te_r_phys_b,
                self.a_kink_b,
                self.b_kink_b,
            )
            v_fl_cp_g: torch.Tensor | None = _rotate_vecs_gpu(engine._f64(v_fl_cp_b), R_g)
            v_fl_load_g: torch.Tensor | None = _rotate_vecs_gpu(engine._f64(v_fl_load_b), R_g)
            v_fl_te_g: torch.Tensor | None = _rotate_vecs_gpu(engine._f64(v_fl_te_b), R_g)
        else:
            v_fl_cp_g = None
            v_fl_load_g = None
            v_fl_te_g = None

        t_now = float(self.time[step])
        gust_fn = self.gust_fn
        if gust_fn is None:
            gust_ref_step = np.zeros(3, dtype=np.float64)
            shift_conv_g = float(step) * st["wake_conv"]
            base_l_g: torch.Tensor | None = te_left_g - shift_conv_g
            base_r_g: torch.Tensor | None = te_right_g - shift_conv_g
            if step == 0 and n0 > 0:
                # The first shed row starts at the leading edge of the steady
                # wake, so the wake stays continuous (as in the CPU path).
                base_l_g = st["wake_corners_earth"][n0 - 1, :, 0, :].clone()
                base_r_g = st["wake_corners_earth"][n0 - 1, :, 1, :].clone()

            if step > 0:
                row_idx = n0 + step - 1
                wce = st["wake_corners_earth"]
                torch.stack((base_l_g, base_r_g, st["prev_base_r"], st["prev_base_l"]), dim=1, out=wce[row_idx])
                torch.add(wce[:n_active], shift_conv_g[None, :, None, :], out=st["wake_corners_cur"][:n_active])
        else:
            wl_g = st["wake_l_nodes"]
            wr_g = st["wake_r_nodes"]
            gust_ref_step = _eval_gust(gust_fn, x_ref[None, :], t_now)[0]
            if step == 0:
                if n0 == 0:
                    wl_g[0] = te_left_g
                    wr_g[0] = te_right_g
            else:
                _advect_wake_nodes_rk4_gpu(
                    wl_g,
                    wr_g,
                    n_active,
                    st["v_base_wake"],
                    gust_fn,
                    float(self.time[step - 1]),
                    self.dt,
                    st["g_norm"],
                )
                wl_g[n_active] = te_left_g
                wr_g[n_active] = te_right_g
                _pack_wake_nodes_gpu(st["wake_corners_cur"], wl_g, wr_g, n_active)
            base_l_g = None
            base_r_g = None
        if step > 0:
            torch.index_select(st["prev_gamma"], 0, st["te_idx"], out=st["wake_gamma_buf"][n_active - 1])

        seal = None if self._seal_b is None else self._seal_b.moved(rp, x_ref, R)
        if ground is not None:
            pose_key = (xn, yn, zn, roll_n, pitch_n, yaw_n)
            pose_changed = (self.prev_pose_ge is None) or (pose_key != self.prev_pose_ge) or ctrl_changed
            if pose_changed:
                A_img_signed = RK.ring_normal_influence_gpu(
                    cp_g,
                    normal_bc_g,
                    corners_g,
                    st["rc_ring"],
                    side_nodes=side_nodes_g,
                    side_counts=sc_g,
                    ground=ground,
                    img_mode=2,
                    precision=prec,
                    out_tensor=True,
                ).to(torch.float64)
                if seal is not None:
                    seal.add(A_img_signed, cp_g, self.rc_ring, normals=normal_bc_g,
                             ground=ground, image_only=True, precision=prec)
                st["lu_Abb"], st["piv_Abb"] = linalg.lu_factor(
                    _ring_system(st["A_bb_real"] + A_img_signed, self._slope_rows, ground)
                )
                self.prev_pose_ge = pose_key

        v_surf_cp_g = v_trans_g[None, :] + torch.linalg.cross(
            omega_g_g[None, :].expand_as(cp_g), cp_g - x_ref_g[None, :], dim=-1,
        )
        if v_fl_cp_g is not None:
            v_surf_cp_g = v_surf_cp_g + v_fl_cp_g
        if gust_fn is None:
            v_onset_cp_g = st["V_0"][None, :]
        else:
            v_onset_cp_g = st["V_0"][None, :] + engine._f64(_eval_gust(gust_fn, cp_g.cpu().numpy(), t_now))
        relative_g = v_surf_cp_g - v_onset_cp_g
        peak_g = torch.linalg.vector_norm(relative_g, dim=1).max()
        rhs_g = torch.sum(relative_g * normal_bc_g, dim=1)

        if n_active > 0:
            A_wake_stat_g = st["A_wake_stat"]
            if A_wake_stat_g is not None:
                if step > 0:
                    age = n_active - 1
                    wc_age_g = st["wake_corners_cur"][0]
                    blk = RK.ring_normal_influence_gpu(
                        cp_g,
                        normal_bc_g,
                        wc_age_g,
                        st["rc_wake"],
                        ground=ground,
                        precision=prec,
                        out_tensor=True,
                    )
                    A_wake_stat_g[age] = blk
                gamma_by_age_g = torch.flip(st["wake_gamma_buf"][:n_active], dims=(0,))
                rhs_g = rhs_g - torch.einsum("rms,rs->m", A_wake_stat_g[:n_active].to(torch.float64), gamma_by_age_g)
            else:
                rhs_g = rhs_g - _wake_normal_rhs_gpu(
                    cp_g,
                    normal_bc_g,
                    st["wake_corners_cur"],
                    st["wake_gamma_buf"],
                    n_active,
                    st["rc_wake"],
                    ground=ground,
                    precision=prec,
                )

        gamma_n_g = linalg.lu_solve(
            st["lu_Abb"], st["piv_Abb"], rhs_g.unsqueeze(-1),
        ).squeeze(-1)

        if R_g is None:
            vectors = st["load_views"]
        else:
            torch.mm(st["load_vectors"], R_g.T, out=st["rotated"])
            vectors = st["rotated_views"]
        (arm_all_g, arm_u_g, seg_vec_g, seg_normal_g, arm_te_g, l_te_g,
         area_vec_g, arm_ring_g, normal_g, area_moment_vec_g) = vectors
        P_load_u_g = x_ref_g[None, :] + arm_u_g
        p_te_g = x_ref_g[None, :] + arm_te_g
        arm_qc, onset, speed, gust_load = self._section_flow(
            R, x_ref, v_trans, omega_g, t_now, None if gust_fn is None else P_load_u_g.cpu().numpy(),
        )
        if self._viscous is not None:
            lu = st["lu_Abb"], st["piv_Abb"]
            gamma_n_g = self._viscous.correct(self, gamma_n_g, lu, onset, speed, R, x_ref, self._kinematic)

        V_bound_load_b_g = st["V_bound_load_b"]
        if V_bound_load_b_g is not None:
            v_real_b_g = torch.einsum("mni,n->mi", V_bound_load_b_g.to(torch.float64), gamma_n_g)
            v_ind_u_g = _rotate_vecs_gpu(v_real_b_g, R_g)
            if ground is not None:
                if self.is_stationary and self.cache_bound_load:
                    if st["V_bound_img_load_stat"] is None:
                        st["V_bound_img_load_stat"] = RK.ring_velocity_gpu(
                            P_load_u_g,
                            corners_g,
                            st["rc_load_u_ring"],
                            side_nodes=side_nodes_g,
                            side_counts=sc_g,
                            ground=ground,
                            img_mode=2,
                            precision=prec,
                            out_tensor=True,
                        )
                    v_ind_u_g = v_ind_u_g + torch.einsum(
                        "mni,n->mi", st["V_bound_img_load_stat"].to(torch.float64), gamma_n_g,
                    )
                else:
                    v_ind_u_g = v_ind_u_g + _bound_velocity_at_gpu(
                        P_load_u_g,
                        corners_g,
                        side_nodes_g,
                        sc_g,
                        gamma_n_g,
                        st["rc_load_u_ring"],
                        ground=ground,
                        precision=prec,
                        image_only=True,
                    )
        else:
            v_ind_u_g = _bound_velocity_at_gpu(
                P_load_u_g,
                corners_g,
                side_nodes_g,
                sc_g,
                gamma_n_g,
                st["rc_load_u_ring"],
                ground=ground,
                precision=prec,
                image_only=False,
            )

        if n_active > 0:
            V_wake_load_stat_g = st["V_wake_load_stat"]
            if V_wake_load_stat_g is not None:
                if step == 0:
                    self._fill_steady_wake_vel_cache_gpu(V_wake_load_stat_g, P_load_u_g, st["rc_load_u_wake"])
                else:
                    age = n_active - 1
                    wc_age_g = st["wake_corners_cur"][0]
                    v_row = RK.ring_velocity_gpu(
                        P_load_u_g,
                        wc_age_g,
                        st["rc_load_u_wake"],
                        ground=ground,
                        precision=prec,
                        out_tensor=True,
                    )
                    V_wake_load_stat_g[age] = v_row
                gamma_by_age_g = torch.flip(st["wake_gamma_buf"][:n_active], dims=(0,))
                v_ind_u_g = v_ind_u_g + torch.einsum(
                    "rmsi,rs->mi", V_wake_load_stat_g[:n_active].to(torch.float64), gamma_by_age_g,
                )
            else:
                v_ind_u_g = v_ind_u_g + _wake_velocity_at_gpu(
                    P_load_u_g,
                    st["wake_corners_cur"],
                    st["wake_gamma_buf"],
                    n_active,
                    st["rc_load_u_wake"],
                    ground=ground,
                    precision=prec,
                )

        if seal is not None:
            seal.add(v_ind_u_g, P_load_u_g, self.rc_load_u_ring, gamma=gamma_n_g, ground=ground, precision=prec)
        v_ind_load_g = v_ind_u_g[st["load_inv_idx"]]
        if st["joint_legs"] is not None:
            rows_g, panels_g, tensor_g = st["joint_legs"]
            left_out_g = torch.einsum("rjx,j->rx", tensor_g, gamma_n_g[panels_g])
            v_ind_load_g.index_add_(0, rows_g, _rotate_vecs_gpu(left_out_g, R_g), alpha=-1.0)

        v_surf_load_g = v_trans_g[None, :] + torch.linalg.cross(
            omega_g_g[None, :].expand_as(arm_all_g), arm_all_g, dim=-1,
        )
        if v_fl_load_g is not None:
            v_surf_load_g = v_surf_load_g + v_fl_load_g
        if gust_load is None:
            v_onset_load_g = st["V_0"][None, :]
        else:
            vg_load_g = engine._f64(gust_load)
            v_onset_load_g = st["V_0"][None, :] + vg_load_g[st["load_inv_idx"]]
        V_tot_g = v_onset_load_g - v_surf_load_g + v_ind_load_g
        V_eff_g = V_tot_g - torch.sum(V_tot_g * seg_normal_g, dim=1, keepdim=True) * seg_normal_g

        g_hs_g = _rings_to_horseshoe_gpu(gamma_n_g, rings.n_chord)
        chain_levels = st["chain_levels"]
        if chain_levels:
            g_leg_g = g_hs_g.clone()
            for dst_g, src_g in chain_levels:
                g_leg_g[dst_g] = g_leg_g[dst_g] + g_leg_g[src_g]
        else:
            g_leg_g = g_hs_g
        g_all_g = torch.cat([g_hs_g] + [g_leg_g] * self.n_leg_sets, dim=0)

        F_seg_g = (self.rho * g_all_g * st["seg_scale"])[:, None] * torch.linalg.cross(V_eff_g, seg_vec_g, dim=-1)
        F_tot_g = torch.sum(F_seg_g, dim=0)
        M_tot_g = torch.sum(torch.linalg.cross(arm_all_g, F_seg_g, dim=-1), dim=0)
        s_lift_g = _strip_sum_gpu(F_seg_g @ st["L_0"], st["eval_strip_gather"])
        strip_force_g = F_seg_g.reshape(-1, self.n_strips, rings.n_chord, 3).sum(dim=(0, 2))
        polar_loads = bool(self._viscous is not None or self._section_moment_groups or self._section_drag_groups)
        if polar_loads:
            drag, moment = self._section_loads(
                gamma_n_g[st["te_idx"]].cpu().numpy(), R, arm_qc, onset, speed,
            )
            M_tot_g = M_tot_g + engine._f64(moment)
            if drag is not None:
                drag_g = engine._f64(drag)
                F_tot_g = F_tot_g + torch.sum(drag_g, dim=0)
                s_lift_g = s_lift_g + drag_g @ st["L_0"]

        if step >= 2:
            dG_dt_g: torch.Tensor | None = (
                3.0 * gamma_n_g - 4.0 * st["prev_gamma"] + st["prev2_gamma"]
            ) / (2.0 * self.dt)
        elif step == 1:
            dG_dt_g = (gamma_n_g - st["prev_gamma"]) / self.dt
        else:
            dG_dt_g = None

        if dG_dt_g is not None:
            coef_am_g = self.rho * dG_dt_g
            F_am_g = coef_am_g[:, None] * area_vec_g
            F_tot_g = F_tot_g + torch.sum(F_am_g, dim=0)
            if area_moment_vec_g is not None:
                M_tot_g = M_tot_g + torch.sum(coef_am_g[:, None] * area_moment_vec_g, dim=0)
            else:
                M_tot_g = M_tot_g + torch.sum(torch.linalg.cross(arm_ring_g, F_am_g, dim=-1), dim=0)
            s_lift_g = s_lift_g + _strip_sum_gpu(F_am_g @ st["L_0"], st["panel_strip_gather"])
            strip_force_g += F_am_g.reshape(self.n_strips, rings.n_chord, 3).sum(dim=1)

        if self.te_correction and n_active >= 1:
            V_bound_te_b_g = st["V_bound_te_b"]
            if V_bound_te_b_g is not None:
                v_te_real_g = torch.einsum("mni,n->mi", V_bound_te_b_g.to(torch.float64), gamma_n_g)
                v_ind_te_g = _rotate_vecs_gpu(v_te_real_g, R_g)
                if ground is not None:
                    if self.is_stationary:
                        if st["V_bound_img_te_stat"] is None:
                            st["V_bound_img_te_stat"] = RK.ring_velocity_gpu(
                                p_te_g,
                                corners_g,
                                st["rc_te_ring"],
                                side_nodes=side_nodes_g,
                                side_counts=sc_g,
                                ground=ground,
                                img_mode=2,
                                precision=prec,
                                out_tensor=True,
                            )
                        v_ind_te_g = v_ind_te_g + torch.einsum(
                            "mni,n->mi", st["V_bound_img_te_stat"].to(torch.float64), gamma_n_g,
                        )
                    else:
                        v_ind_te_g = v_ind_te_g + _bound_velocity_at_gpu(
                            p_te_g,
                            corners_g,
                            side_nodes_g,
                            sc_g,
                            gamma_n_g,
                            st["rc_te_ring"],
                            ground=ground,
                            precision=prec,
                            image_only=True,
                        )
            else:
                v_ind_te_g = _bound_velocity_at_gpu(
                    p_te_g,
                    corners_g,
                    side_nodes_g,
                    sc_g,
                    gamma_n_g,
                    st["rc_te_ring"],
                    ground=ground,
                    precision=prec,
                    image_only=False,
                )

            V_wake_te_stat_g = st["V_wake_te_stat"]
            if V_wake_te_stat_g is not None:
                if step == 0:
                    self._fill_steady_wake_vel_cache_gpu(V_wake_te_stat_g, p_te_g, st["rc_te_wake"])
                else:
                    age = n_active - 1
                    wc_age_g = st["wake_corners_cur"][0]
                    v_row_te = RK.ring_velocity_gpu(
                        p_te_g,
                        wc_age_g,
                        st["rc_te_wake"],
                        ground=ground,
                        precision=prec,
                        out_tensor=True,
                    )
                    V_wake_te_stat_g[age] = v_row_te
                gamma_by_age_g = torch.flip(st["wake_gamma_buf"][:n_active], dims=(0,))
                v_ind_te_g = v_ind_te_g + torch.einsum(
                    "rmsi,rs->mi", V_wake_te_stat_g[:n_active].to(torch.float64), gamma_by_age_g,
                )
            else:
                v_ind_te_g = v_ind_te_g + _wake_velocity_at_gpu(
                    p_te_g,
                    st["wake_corners_cur"],
                    st["wake_gamma_buf"],
                    n_active,
                    st["rc_te_wake"],
                    ground=ground,
                    precision=prec,
                )

            if seal is not None:
                seal.add(v_ind_te_g, p_te_g, self.rc_te_ring, gamma=gamma_n_g, ground=ground, precision=prec)
            v_surf_te_g = v_trans_g[None, :] + torch.linalg.cross(
                omega_g_g[None, :].expand_as(arm_te_g), arm_te_g, dim=-1,
            )
            if v_fl_te_g is not None:
                v_surf_te_g = v_surf_te_g + v_fl_te_g
            if gust_fn is None:
                v_onset_te_g = st["V_0"][None, :]
            else:
                v_onset_te_g = st["V_0"][None, :] + engine._f64(_eval_gust(gust_fn, p_te_g.cpu().numpy(), t_now))
            V_te_g = v_onset_te_g - v_surf_te_g + v_ind_te_g
            dg_te_g = st["f_te"] * (st["wake_gamma_buf"][n_active - 1] - gamma_n_g[st["te_idx"]])
            F_te_g = (self.rho * dg_te_g)[:, None] * torch.linalg.cross(V_te_g, l_te_g, dim=-1)
            F_tot_g = F_tot_g + torch.sum(F_te_g, dim=0)
            M_tot_g = M_tot_g + torch.sum(torch.linalg.cross(arm_te_g, F_te_g, dim=-1), dim=0)
            s_lift_g = s_lift_g + (F_te_g @ st["L_0"])
            strip_force_g += F_te_g

        # Copy the peak speed and normal force with the loads in one transfer.
        outputs = [F_tot_g, M_tot_g, s_lift_g, (strip_force_g * normal_g).sum(dim=1), peak_g[None]]
        loads_host = torch.cat(outputs, dim=0).cpu().numpy()
        F_tot = loads_host[:3].copy()
        M_tot = loads_host[3:6].copy()
        s_lift = loads_host[6:6 + self.n_strips]
        self._record_local_mach(step, float(loads_host[-1]))
        self._record_stall(loads_host[6 + self.n_strips:-1], speed)

        CL_step = float((F_tot @ self.L_0) / self.qS)
        CD_step = float((F_tot @ self.d_0) / self.qS)
        CY_step = float((F_tot @ self.S_0) / self.qS)
        Cl_step = float(-M_tot[0] / (self.qS * self.b_ref))
        Cm_step = float(M_tot[1] / (self.qS * self.c_ref))
        Cn_step = float(-M_tot[2] / (self.qS * self.b_ref))
        strip_cl_step = s_lift / (self.q_inf * self.strip_area)

        st["prev_base_l"] = base_l_g
        st["prev_base_r"] = base_r_g
        st["prev2_gamma"] = st.get("prev_gamma")
        st["prev_gamma"] = gamma_n_g
        self.step = step + 1

        return _StepLoads(
            CL=CL_step,
            CD=CD_step,
            CY=CY_step,
            Cl=Cl_step,
            Cm=Cm_step,
            Cn=Cn_step,
            strip_cl=strip_cl_step,
            gust_ref=gust_ref_step,
            F_tot=F_tot,
            M_tot=M_tot,
        )

    @_gpu_step_scoped
    def gamma_bound(self) -> np.ndarray:
        """Return bound ring circulations of the last completed step [m^2/s], shape ``(n_panels,)``."""
        if self._gpu_state is not None:
            pg = self._gpu_state.tensors.get("prev_gamma")
            if pg is None:
                return np.zeros(self.n_panels, dtype=np.float64)
            return pg.cpu().numpy().copy()
        if self.prev_gamma is None:
            return np.zeros(self.n_panels, dtype=np.float64)
        return self.prev_gamma.copy()

    @_gpu_step_scoped
    def gamma_wake(self, n_marched: int | None = None) -> np.ndarray:
        """Return wake ring circulations [m^2/s], shape ``(n_wake_rows, n_strips)`` (newest row first)."""
        base_w = self.n_initial_wake if self._steady_wake_ready else 0
        nw = base_w + (max(self.step - 1, 0) if n_marched is None else int(n_marched))
        if self._gpu_state is not None:
            if nw == 0:
                return np.empty((0, self.n_strips), dtype=np.float64)
            return self._gpu_state.tensors["wake_gamma_buf"][:nw].cpu().numpy()[::-1].copy()
        assert self.wake_gamma_buf is not None
        return self.wake_gamma_buf[:nw][::-1].copy()

    @_gpu_step_scoped
    def wake_corners(self, n_marched: int | None = None) -> np.ndarray:
        """Return wake ring corners [m], shape ``(n_wake_rows, n_strips, 4, 3)`` (newest row first)."""
        base_w = self.n_initial_wake if self._steady_wake_ready else 0
        nw = base_w + (max(self.step - 1, 0) if n_marched is None else int(n_marched))
        if self._gpu_state is not None:
            if nw == 0:
                return np.empty((0, self.n_strips, 4, 3), dtype=np.float64)
            return self._gpu_state.tensors["wake_corners_cur"][:nw].cpu().numpy()[::-1].copy()
        assert self.wake_corners_cur is not None
        return self.wake_corners_cur[:nw][::-1].copy()


def _solve_time_rings(
    lattice: VortexLattice,
    condition: FlightCondition,
    *,
    S_ref: float,
    b_ref: float,
    c_ref: float,
    ref_point: np.ndarray | None = None,
    z: Sequence[float] | np.ndarray | Callable[[float], float] | None = None,
    theta: Sequence[float] | np.ndarray | Callable[[float], float] | None = None,
    motion: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
    controls: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
    gust: Callable[[np.ndarray, float], np.ndarray] | None = None,
    n_steps: int,
    dt: float | None = None,
    ground: GroundPlane | None = None,
    wake_dir: np.ndarray | None = None,
    te_extension_fraction: float = 0.25,
    rc: np.ndarray | float | None = None,
    use_cross_surface_core: bool = True,
    te_correction: bool = True,
    wake_alignment: str = "freestream",
    backend: str | None = None,
    control_increments: bool = False,
    initial_wake: str = "impulsive",
    initial_wake_length: float | None = None,
    profile_drag: bool = False,
    aircraft: Aircraft | None = None,
    polars: Any = None,
    dynamic_stall: Any = None,
    progress: Callable[[int], None] | None = None,
    drag_ratio: Callable[[dict[str, float]], np.ndarray] | None = None,
) -> _TimeDomainResponse:
    """March the prescribed-wake time-domain vortex-ring solver for *n_steps* steps.

    In free air with rigid-body motion only (and for stationary geometry in
    ground effect), the ``N x N`` bound influence matrix is LU-factorised once
    (``O(N^3)`` setup, ``O(N^2)`` solve per step). When a control surface moves
    (free air or ground), only the ``M_c`` columns of the moving flap and
    hinge-crossing rings and the ``M_r`` rows of the moved flap collocation
    points are recomputed in the real bound influence matrix
    (``O(N (M_r + M_c))`` kernel work per changing step), followed by
    ``O(N^3)`` refactorisation. In ground effect with wing or flap motion, the
    image bound influence matrix is recomputed (``O(N^2)`` kernel work) and the
    ``N x N`` system is refactorised (``O(N^3)``) at every changing step.

    Parameters
    ----------
    lattice : VortexLattice
        Built vortex-lattice mesh (``collocation="vlm"``).
    condition : FlightCondition
        Mean flight state (``V_inf`` [m/s], ``rho`` [kg/m^3], ``alpha``,
        ``beta`` [rad]).
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point : numpy.ndarray or None, optional
        Moment reference and rotation pivot point [m], shape ``(3,)``. None
        uses the origin.
    z : sequence of float, numpy.ndarray, callable or None, optional
        Prescribed heave displacement of ``ref_point`` [m] (positive up along
        ``e_z``), either an array of length ``n_steps + 1`` or a callable
        ``z(t)`` of time ``t`` [s]. Cannot be set together with
        ``motion['z']``.
    theta : sequence of float, numpy.ndarray, callable or None, optional
        Prescribed pitch angle about ``ref_point`` [rad] (positive nose up),
        either an array of length ``n_steps + 1`` or a callable ``theta(t)``
        of time ``t`` [s]. Cannot be set together with ``motion['pitch']``.
    motion : mapping of str to array or callable, or None, optional
        Prescribed six-axis rigid-body displacements of ``ref_point``:
        translations ``'x'``, ``'y'``, ``'z'`` [m] in mean-flight axes and
        rotations ``'roll'``, ``'pitch'``, ``'yaw'`` [rad] about ``ref_point``
        in the 3-2-1 sequence (AVL signs). Missing entries are zero.
    controls : mapping of str to array or callable, or None, optional
        Prescribed control-surface deflection histories [rad], keyed by
        ``ControlSurface.name``. Missing controls stay at their built lattice
        deflection.
    gust : callable or None, optional
        Optional gust velocity field ``gust(points, t) -> velocities`` where
        *points* has shape ``(n, 3)`` [m] in geometry axes, *t* is time [s],
        and the return array has shape ``(n, 3)`` [m/s] (air velocity added to
        the free stream). None applies no gust. On the GPU, a gust callable is
        evaluated on the host at every step and its velocities are copied to
        the device, so it adds a host cost per step.
    n_steps : int
        Number of time steps to march (must be ``>= 1``). Produces
        ``n_steps + 1`` load samples at ``t = 0, dt, ..., n_steps * dt``.
    dt : float or None, optional
        Time step [s]. None uses the default ``dx_TE / V_inf`` [s], where
        ``dx_TE`` is the strip-width-weighted mean trailing-edge panel length.
        A diagnostic note is added when *dt* differs from ``dx_TE / V_inf`` by
        more than 25 %.
    ground : GroundPlane or None, optional
        Flat ground plane in mean-flight axes, or None for free air.
    wake_dir : numpy.ndarray or None, optional
        Unit wake convection direction [-], shape ``(3,)`` or ``(n_strips, 3)``.
        None uses the free stream (or body x-axis in free air when
        ``wake_alignment="body"``).
    te_extension_fraction : float, optional
        Trailing-edge ring closure distance aft of the trailing edge as a
        fraction of the trailing-edge panel length [-]. Default ``0.25``.
    rc : numpy.ndarray or float or None, optional
        Core radius override [m]. None uses ``lattice.rc`` (with cross-surface
        target core when *use_cross_surface_core* is True).
    use_cross_surface_core : bool, optional
        Add cross-surface target cores between different core groups when *rc*
        is None. Default True.
    te_correction : bool, optional
        Apply the trailing-edge boundary load correction using the first wake
        row as the shed ring. Default True.
    wake_alignment : {'freestream', 'body'}, optional
        Wake convection direction rule when *wake_dir* is None. Default
        ``'freestream'``.
    backend : {'auto', 'tenuon', 'numba', 'numpy'} or None, optional
        Ring-kernel backend override. None follows
        :mod:`ventorum.aero.vortex`.
    control_increments : bool, optional
        Treat *controls* values as increments over the built deflections.
        Default False.
    initial_wake : {'impulsive', 'steady'}, optional
        Start type of the wake. ``"impulsive"`` (default) starts with zero
        wake rows at ``t = 0``. ``"steady"`` populates ``N0 = ceil(L0 / dx_w)``
        initial wake rows at the mean pose with the steady solution of the
        bound-plus-initial-wake system.
    initial_wake_length : float or None, optional
        Length ``L0`` [m] of the steady initial wake (finite and ``> 0``).
        Allowed only with ``initial_wake="steady"``. None uses
        ``max(20 * c_ref, 5 * b_ref)`` [m].
    profile_drag : bool, optional
        Include quasi-steady strip drag and its moment. Default False.
    progress : callable or None, optional
        Report the completed step index. Exclude the initial sample at 0 s.
    drag_ratio : callable or None, optional
        ``drag_ratio(controls0)`` of the control values at t = 0 [rad] returns
        the ratio |W| / |U| [-] of each strip in the steady state
        (:func:`ventorum.aero.drag_speed.speed_ratio`). The profile drag of a
        step uses its onset speed times this ratio. None is 1.

    Returns
    -------
    _TimeDomainResponse
        Time history of six-axis motion, control deflections and load
        coefficients, final bound and wake ring strengths and wake geometry,
        notes and mesh metadata.

    Raises
    ------
    InputError
        If *n_steps*, *dt*, *z*, *theta*, *motion*, *controls*, *lattice* or
        reference scalars are invalid, if the same motion axis is set twice,
        or if any node of the wing or of a deflected flap reaches or crosses
        *ground* at any step.
    """
    stepper = _TimeDomainStepper.from_prescribed(
        lattice,
        condition,
        S_ref=S_ref,
        b_ref=b_ref,
        c_ref=c_ref,
        ref_point=ref_point,
        z=z,
        theta=theta,
        motion=motion,
        controls=controls,
        gust=gust,
        n_steps=n_steps,
        dt=dt,
        ground=ground,
        wake_dir=wake_dir,
        te_extension_fraction=te_extension_fraction,
        rc=rc,
        use_cross_surface_core=use_cross_surface_core,
        te_correction=te_correction,
        wake_alignment=wake_alignment,
        backend=backend,
        control_increments=control_increments,
        initial_wake=initial_wake,
        initial_wake_length=initial_wake_length,
        profile_drag=profile_drag,
        aircraft=aircraft,
        polars=polars,
        dynamic_stall=dynamic_stall,
        drag_ratio=drag_ratio,
    )

    n_steps_int = stepper.n_steps
    n_s = stepper.n_strips
    CL = np.empty(n_steps_int + 1, dtype=np.float64)
    CD = np.empty(n_steps_int + 1, dtype=np.float64)
    CY = np.empty(n_steps_int + 1, dtype=np.float64)
    Cl = np.empty(n_steps_int + 1, dtype=np.float64)
    Cm = np.empty(n_steps_int + 1, dtype=np.float64)
    Cn = np.empty(n_steps_int + 1, dtype=np.float64)
    strip_cl = np.empty((n_steps_int + 1, n_s), dtype=np.float64)
    gust_ref = np.zeros((n_steps_int + 1, 3), dtype=np.float64)

    def march() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Restart the prescribed history from t = 0 s on the current device."""
        for step in range(n_steps_int + 1):
            loads = stepper.advance_prescribed(step)
            CL[step] = loads.CL
            CD[step] = loads.CD
            CY[step] = loads.CY
            Cl[step] = loads.Cl
            Cm[step] = loads.Cm
            Cn[step] = loads.Cn
            strip_cl[step] = loads.strip_cl
            gust_ref[step] = loads.gust_ref
            if progress is not None and step > 0:
                progress(step)

        return stepper.gamma_bound(), stepper.gamma_wake(), stepper.wake_corners()

    try:
        gamma_bound, gamma_wake, wake_corners = stepper._run_with_gpu_fallback(march)
    finally:
        stepper.release_gpu()

    assert stepper.m_axes is not None
    x_arr, x_dot = stepper.m_axes["x"]
    y_arr, y_dot = stepper.m_axes["y"]
    z_arr, z_dot = stepper.m_axes["z"]
    roll_arr, roll_dot = stepper.m_axes["roll"]
    pitch_arr, pitch_dot = stepper.m_axes["pitch"]
    yaw_arr, yaw_dot = stepper.m_axes["yaw"]

    return _TimeDomainResponse(
        time=stepper.time,
        z=z_arr,
        theta=pitch_arr,
        z_dot=z_dot,
        theta_dot=pitch_dot,
        CL=CL,
        CD=CD,
        CY=CY,
        Cl=Cl,
        Cm=Cm,
        Cn=Cn,
        strip_cl=strip_cl,
        local_cl=stepper.local_cl,
        gamma_bound=gamma_bound,
        gamma_wake=gamma_wake,
        wake_corners=wake_corners,
        dt=stepper.dt,
        dt_default=stepper.dt_default,
        dx_w=stepper.dx_w,
        dx_te_mean=stepper.dx_te_mean,
        n_steps=n_steps_int,
        n_panels=stepper.n_panels,
        n_strips=n_s,
        n_chord=stepper.n_chord,
        te_correction=stepper.te_correction,
        c_ref=stepper.c_ref,
        b_ref=stepper.b_ref,
        S_ref=stepper.S_ref,
        x=x_arr,
        y=y_arr,
        roll=roll_arr,
        pitch=pitch_arr,
        yaw=yaw_arr,
        x_dot=x_dot,
        y_dot=y_dot,
        roll_dot=roll_dot,
        pitch_dot=pitch_dot,
        yaw_dot=yaw_dot,
        controls=stepper.ctrl_arrs,
        controls_dot=stepper.ctrl_dots,
        gust_velocity=gust_ref,
        notes=stepper.notes,
        device=stepper.device,
        precision=stepper.precision,
        initial_wake=stepper.initial_wake,
        n_initial_wake=stepper.n_initial_wake,
        initial_wake_length=stepper.initial_wake_length,
        peak_local_mach=float(np.max(stepper.local_mach)),
        peak_local_mach_time=float(stepper.time[np.argmax(stepper.local_mach)]),
        joint_slits=stepper.joint_slits,
        viscous_notes=stepper.viscous_notes(n_steps_int),
        viscous_alpha=stepper.viscous_alpha,
        viscous_airfoils=stepper.viscous_airfoils,
        viscous_height=stepper.viscous_height,
    )
