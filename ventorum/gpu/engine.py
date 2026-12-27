# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Batched lattice pipelines on the GPU (lifting line and vortex lattice).

The functions here compute, for K flight conditions on one lattice, the
quantities that the CPU solvers compute: the circulation, the induced
velocities, the Trefftz-plane normal wash and all the loads (forces, moments,
section coefficients). The equations are those of
:mod:`ventorum.solvers.core` and :mod:`ventorum.aero.loads`; only the result
objects are made on the host (see :mod:`ventorum.gpu.pipeline`).

Data on the GPU
---------------
:class:`DeviceLattice` holds the lattice arrays on the GPU, once per lattice
and precision (it is kept in ``lattice.geom_cache``, as the other
lattice-only data; :mod:`ventorum.gpu.memory` limits the bytes that the
cached lattices keep on the GPU). The part of the system from the bound vortices and the
chordwise legs does not depend on the flight condition: it is computed once
per lattice and unknown map (the GPU kernel cache), and each case adds its
wake legs and ground images.

Dense solves
------------
Small systems: LU with partial pivoting in float64 (``torch.linalg.solve``),
also for a float32 matrix. Batches of larger systems: the inverse of a
reference matrix as preconditioner and defect correction with the residual
in float64 (:func:`batched_solve`). A single large float32 system: LU in
float32 and two steps of iterative refinement with the residual in float64.
The corrections stop at the round-off level of a float64 matrix, or three
orders below the errors of the entries of a float32 matrix (Wilkinson, J.
H., "Rounding Errors in Algebraic Processes", Prentice-Hall, 1963; Higham,
N. J., "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM,
2002, chapter 12). The Newton steps of the nonlinear lifting line use LU in
float32: with two refinements for a float64 Jacobian, as it is for a float32
Jacobian (see :func:`newton_solve`).

Section polars
--------------
Tabulated polars use the shape-preserving piecewise cubic Hermite
interpolation of the CPU path (Fritsch, F. N. and Carlson, R. E., "Monotone
piecewise cubic interpolation", SIAM Journal on Numerical Analysis 17(2),
1980, pp. 238-246): the GPU evaluates the same cubic pieces in Horner form.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import threading
import weakref

import numpy as np
import torch

from ventorum.aero.drag_speed import section_lattice, section_points
from ventorum.aero.section_couple import couple_geometry
from ventorum.aero.section_speed import _onset_speed_strips, image_velocity, polar_ground_heights, section_speed_ratio
from ventorum.aero.system import (
    UnknownMap,
    freestream_direction,
    lift_direction,
    make_unknown_map,
    panel_targets,
    side_direction,
)
from ventorum.core.datatypes import LinearAirfoil, TabulatedAirfoil
from ventorum.gpu import kernels_torch, linalg

try:  # NVIDIA Warp is optional: without it the PyTorch kernels run (see ventorum.gpu.kernel_backend).
    import warp as wp
except ImportError:  # pragma: no cover - depends on the installation
    wp = kernels_torch.TYPES

DEVICE = "cuda:0"
_MIRROR = (1.0, -1.0, 1.0)
_F64 = torch.float64

# Largest tensor of one kernel call [bytes]; larger batches are split into
# chunks of cases.
CHUNK_BYTES = 512 * 1024 ** 2

# Largest byte stride of one array dimension that the Warp kernels can use.
# The Limitations section of the Warp user guide
# (https://nvidia.github.io/warp/) gives these limits: each dimension is at
# most 2^31 - 1 elements, and "the byte stride of each dimension with more
# than one element must fit in a signed 32-bit integer". The largest byte
# stride is therefore 2^31 - 1. Measured on the reference GPU: a vec3d array
# whose case stride was exactly 2^31 bytes gave an illegal memory access (a
# stride of 2^31 - 4096 bytes was correct), and a stride above 2^31 bytes
# gave wrong values without an error. A batched matrix above the limit is
# folded to 2-D (K n, n): the same memory, with no large stride. A test
# lowers it to run the folded path on a small case.
MAX_CASE_STRIDE = 2 ** 31 - 1

# Number of scalar entries of the Warp vector types the engine passes (see elem_bytes).
_VEC_ENTRIES = {"vec3d": 3, "vec3f": 3}

_stream_lock = threading.Lock()
_wp_streams: dict[int, object] = {}


def _dev() -> torch.device:
    return torch.device(DEVICE)


def _wp_stream():
    """Return the Warp stream of the current PyTorch CUDA stream (kernels and torch work stay in order)."""
    ts = torch.cuda.current_stream(_dev())
    key = int(ts.cuda_stream)
    s = _wp_streams.get(key)
    if s is None:
        with _stream_lock:
            s = _wp_streams.get(key)
            if s is None:
                s = wp.stream_from_torch(ts)
                _wp_streams[key] = s
    return s


class _SolveStream(threading.local):
    """The Warp stream of the solve that runs in the calling thread (see :func:`solve_stream`)."""

    depth = 0
    stream = None


_solve_stream = _SolveStream()


@contextlib.contextmanager
def solve_stream():
    """Launch all kernels of the block on the PyTorch stream of the first launch.

    PyTorch and Warp both do work on the host when the current stream is
    read before each launch, so a solve reads it once. The block must not
    change the current stream of PyTorch. A stream that the user sets around
    a solve is the current stream of the whole block.
    """
    _solve_stream.depth += 1
    try:
        yield
    finally:
        _solve_stream.depth -= 1
        if not _solve_stream.depth:
            _solve_stream.stream = None


def backend() -> str:
    """Return the kernel backend of the lattice pipelines: ``"warp"``, ``"torch"`` or ``"tenuon"``."""
    from ventorum import gpu

    return gpu.kernel_backend("lattice") or "torch"


def _fallback_backend() -> str:
    """Return the backend of the lattice steps that Tenuon does not cover: Warp if it can run, else PyTorch."""
    from ventorum import gpu

    return "warp" if gpu.warp_available() else "torch"


# Lattice steps that Tenuon covers (float64 only).
LATTICE_TENUON_STEPS = frozenset({"influence", "tensor", "induced", "trefftz"})


def step_backend(step: str, precision: str | None = None, dl=None, *, chains: bool = False) -> str:
    """Return the kernel backend that runs the lattice *step* for *precision* (see :func:`backend`).

    Tenuon runs only the steps of :data:`LATTICE_TENUON_STEPS` in float64 on
    lattices without leg chains. The other steps and precisions use Warp when
    it can run, else PyTorch. The device lattice *dl* gives the backend that
    was selected for its solve, so the setting is not read for each step.
    """
    selected = getattr(dl, "backend", None) or backend()
    if selected != "tenuon":
        return selected
    fallback = _fallback_backend()
    if step not in LATTICE_TENUON_STEPS:
        return fallback
    if precision is None:
        precision = getattr(dl, "precision", None)
    if precision != "float64":
        return fallback
    if chains or (dl is not None and getattr(dl, "leg_next", None) is not None):
        return fallback
    return "tenuon"


def kernels(precision: str, kinks: bool = False):
    """Return the lattice kernels of *precision* of the selected backend (see :func:`backend`).

    The selected Tenuon backend uses the fallback kernels (Warp if it can
    run, else PyTorch) for the steps that Tenuon does not cover.
    """
    selected = backend()
    if selected == "tenuon":
        selected = _fallback_backend()
    if selected == "warp":
        from ventorum.gpu.kernels import kernels as warp_kernels

        return warp_kernels(precision, kinks=kinks)
    return kernels_torch.kernels(precision, kinks=kinks)


def launch(kernel, dim, inputs) -> None:
    """Launch a kernel on the current PyTorch stream (a Warp kernel, or a PyTorch kernel of the same arguments).

    In a block of :func:`solve_stream`, this is the stream of the first launch of the block.
    """
    if getattr(kernel, "ventorum_torch_kernel", False):
        kernel(tuple(dim) if isinstance(dim, (tuple, list)) else (dim,), *inputs)
        return
    stream = _solve_stream.stream
    if stream is None:
        stream = _wp_stream()
        if _solve_stream.depth:
            _solve_stream.stream = stream
    wp.launch(kernel, dim=dim, inputs=inputs, device=DEVICE, stream=stream)


def influence_kernels(k, cs):
    """Return the kernels that evaluate the influence of the legs for the batch *cs*.

    A batch without ground images (``cs.n_img == 0``) uses the kernels
    without the code of the images (``k.free``): for such a batch they run
    the same code as the kernels with the images, and they need fewer
    registers. The kernels of the PyTorch backend have no such set.
    """
    free = getattr(k, "free", None)
    return k if free is None or cs.n_img else free


def vec3(k, x):
    """Return the 3-vector *x* as a kernel argument of the kernels *k* (a Warp vec3d or a float tuple)."""
    if getattr(k, "backend", "warp") == "torch":
        return tuple(float(c) for c in x)
    return wp.vec3d(*x)


_wp_device = None
_wp_types: dict = {}


def view(t: torch.Tensor, dtype):
    """Return the kernel argument of the CUDA tensor *t* for the lattice kernels (no copy).

    With the Warp kernels (see :func:`backend`) the result is the Warp
    array view of *t* (see :func:`warp_view`); with the PyTorch kernels it
    is *t* itself.
    """
    selected = backend()
    if wp is kernels_torch.TYPES or selected == "torch":
        return t
    if selected == "tenuon" and _fallback_backend() == "torch":
        return t
    return warp_view(t, dtype)


def elem_bytes(t: torch.Tensor, dtype) -> int:
    """Return the bytes per entry of the Warp view of *t* as *dtype* [bytes].

    Warp indexes a vector type (``vec3d``) as one entry of three scalars, so
    its byte size is three times the scalar element size of *t*. A scalar type
    has the element size. The byte stride of an array dimension is the entry
    size times the stride of the dimension in entries (see :func:`fold_cases`).
    """
    name = getattr(dtype, "__name__", dtype)
    return t.element_size() * _VEC_ENTRIES.get(name, 1)


def fold_cases(n: int, elem: int) -> bool:
    """Return True when a batched matrix must be folded to 2-D (see :data:`MAX_CASE_STRIDE`).

    Parameters
    ----------
    n : int
        Matrix size (rows and columns of each case, []).
    elem : int
        Bytes per entry (for example 24 for a vector of three float64, [bytes]).

    Returns
    -------
    bool
        True when the byte stride of the case dimension, ``n^2 elem``, is
        larger than :data:`MAX_CASE_STRIDE` (2^31 - 1 bytes), so a stride
        of at least 2^31 bytes is folded. The number of cases does not
        enter: the stride of the case dimension is the size of one case, for
        every number of cases, so one case at or above the limit is folded
        too. A fold of one case changes only the shape.
    """
    return n * n * elem > MAX_CASE_STRIDE


def view_fold(t: torch.Tensor, dtype, fold: bool, view=view):
    """Return the kernel argument of a batched array, folded to 2-D when *fold*.

    The fold keeps the memory and its order: ``(K, n, ...)`` becomes
    ``(K n, ...)``. It removes the byte stride of the case dimension, which
    passes Warp's limit on a large batch (see :data:`MAX_CASE_STRIDE`). The
    kernels with a ``FOLD`` variant index ``[k * n + j, i]``. *view* makes the
    argument; a solve gives the function of its kernels
    (:func:`_argument_view`), which does not read the backend setting.
    """
    if not fold:
        return view(t, dtype)
    return view(t.reshape(t.shape[0] * t.shape[1], *t.shape[2:]), dtype)


def _torch_view(t: torch.Tensor, dtype):
    """Pass the tensor directly to a PyTorch kernel."""
    return t


def _argument_view(k):
    """Use the backend of the selected kernels for all their arguments."""
    return _torch_view if getattr(k, "backend", "warp") == "torch" else warp_view


# Memo of the Warp views (see :func:`warp_view`): (id(tensor), Warp type) -> (weak reference to the view, data
# pointer, shape, strides of the tensor). It holds no tensor and no view; a dead entry is replaced on the next use
# of its key, and all dead entries are removed when the memo reaches _view_purge_at entries. That is at least
# _VIEW_LIMIT, and after a purge twice the number of the live entries, so a purge scans the memo once per
# doubling and not at every new view when many views are alive.
_views: dict = {}
_VIEW_LIMIT = 4096
_view_purge_at = _VIEW_LIMIT


def _purge_views() -> None:
    """Remove the entries of the view memo whose view is gone, and set the size of the next purge."""
    global _view_purge_at
    for key in [key for key, entry in list(_views.items()) if entry[0]() is None]:
        _views.pop(key, None)
    _view_purge_at = max(_VIEW_LIMIT, 2 * len(_views))


def warp_view(t: torch.Tensor, dtype):
    """Return a Warp array view of the CUDA tensor *t* (no copy); the view keeps *t* alive.

    *dtype* is a Warp scalar type or a 3-vector type (then the last axis of
    *t* has length 3 and unit stride).

    A view that is still in use is given again for the same tensor and
    type (the memo holds it only weakly, so it keeps no view and no tensor
    alive). The view is given again only when the tensor is the same
    object, with the same data pointer, shape and strides: the view keeps
    its tensor alive, so a live view always belongs to a live tensor, and a
    new tensor at the address of a freed one gets a new view.
    """
    global _wp_device
    info = _wp_types.get(dtype)
    if info is None:
        table = {wp.float64: (torch.float64, 1), wp.float32: (torch.float32, 1), wp.int32: (torch.int32, 1),
                 wp.int64: (torch.int64, 1), wp.vec3d: (torch.float64, 3), wp.vec3f: (torch.float32, 3)}
        info = _wp_types[dtype] = table[dtype]
        _wp_device = wp.get_device(DEVICE)
    tdt, width = info
    if t.dtype != tdt or not t.is_cuda:
        raise TypeError(f"A Warp array of {dtype.__name__} needs a CUDA tensor of {tdt}, not {t.dtype} on {t.device}.")
    key = (id(t), dtype)
    ptr, tshape, tstride = t.data_ptr(), t.shape, t.stride()
    entry = _views.get(key)
    if entry is not None:
        # The check "a._ventorum_tensor is t" is a guard only. A live view keeps its tensor alive, so the
        # id of *t* cannot belong to another tensor, and the check cannot fail. The data pointer, the shape
        # and the strides are the real conditions: a tensor can get other storage or another layout in place
        # (set_, resize_, transpose_), and its old view must not be given again.
        a = entry[0]()
        if (a is not None and a._ventorum_tensor is t and entry[1] == ptr and entry[2] == tshape
                and entry[3] == tstride):
            return a
    if width == 1:
        shape = tuple(tshape)
    else:
        if tshape[-1] != width or tstride[-1] != 1:
            raise ValueError(f"A Warp array of {dtype.__name__} needs a last axis of length {width} and unit stride.")
        shape = tuple(tshape[:-1])
    strides = None
    if not t.is_contiguous():
        es = t.element_size()
        strides = tuple(st * es for st in (tstride if width == 1 else tstride[:-1]))
    a = wp.array(ptr=ptr, dtype=dtype, shape=shape, strides=strides, device=_wp_device)
    a._ventorum_tensor = t
    if len(_views) >= _view_purge_at:
        _purge_views()
    _views[key] = (weakref.ref(a), ptr, tshape, tstride)
    return a


def torch_dtype(precision: str) -> torch.dtype:
    """Return the torch type of *precision*."""
    return torch.float64 if precision == "float64" else torch.float32


def _host(x, dtype) -> np.ndarray:
    """Return *x* as a contiguous array that torch can take (a copy if *x* is read-only).

    The cached lattice arrays are read-only, and torch warns about a
    tensor made from a read-only array.
    """
    a = np.ascontiguousarray(x, dtype=dtype)
    return a if a.flags.writeable else a.copy()


def _tensor(x) -> torch.Tensor:
    """Return *x* (an array with its own type) as a tensor on the device, without the read-only warning."""
    a = np.asarray(x)
    return torch.as_tensor(a if a.flags.writeable else a.copy(), device=_dev())


def _f64(x) -> torch.Tensor:
    return torch.as_tensor(_host(x, np.float64), device=_dev())


def _i32(x) -> torch.Tensor:
    return torch.as_tensor(_host(x, np.int32), device=_dev())


def split2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the float32 pair (hi, lo) of the float64 tensor *x*: ``x = hi + lo`` to about 1e-15 relative."""
    hi = x.to(torch.float32)
    lo = (x - hi.to(_F64)).to(torch.float32)
    return hi.contiguous(), lo.contiguous()


def cview(store: dict, name, dtype):
    """Return the Warp view of ``store[name]``, made once (for tensors that live as long as *store*)."""
    key = ("_view", name, dtype)
    v = store.get(key)
    if v is None:
        v = store[key] = view(store[name], dtype)
    return v


_consts: dict = {}
_const_names: dict = {}     # id(tensor) -> name, for the tensors of _consts made by _const


def _const(name: str) -> torch.Tensor:
    """Return a small constant tensor on the GPU (made once): placeholders of unused kernel arrays, the mirror factors."""
    t = _consts.get(name)
    if t is None:
        f32 = torch.float32
        make = {
            "z2v": lambda: torch.zeros((1, 1, 3), dtype=f32, device=_dev()),
            "z2s": lambda: torch.zeros((1, 1), dtype=f32, device=_dev()),
            "z3v": lambda: torch.zeros((1, 1, 1, 3), dtype=f32, device=_dev()),
            "z3s": lambda: torch.zeros((1, 1, 1), dtype=f32, device=_dev()),
            "gk1": lambda: torch.zeros((1, 3), dtype=_F64, device=_dev()),
            "go1": lambda: torch.zeros((1,), dtype=_F64, device=_dev()),
            "mirror": lambda: torch.tensor(_MIRROR, dtype=_F64, device=_dev()),
        }
        t = _consts[name] = make[name]()
        _const_names[id(t)] = name
    return t


def _const_view(name: str, dtype, make):
    """Return the view of the constant tensor *name*, made once with *make* (a constant lives as long as the module)."""
    key = ("_view", name, dtype, make)
    v = _consts.get(key)
    if v is None:
        v = _consts[key] = make(_const(name), dtype)
    return v


class PointSet:
    """Evaluation points on the GPU: float64 coordinates, normals, cross-surface core data and the Warp struct."""

    def __init__(self, dl: DeviceLattice, P: np.ndarray, normals: np.ndarray | None, group: np.ndarray,
                 rc_target: np.ndarray, use_tg: int):
        k = dl.k
        self.m = int(P.shape[0])
        self.P = _f64(P)
        self.Ph, self.Pl = split2(self.P)
        nrm = np.zeros_like(P) if normals is None else normals
        self.N = _f64(nrm).to(dl.T).contiguous()
        self.group = _i32(group)
        self.rc2 = _f64(np.asarray(rc_target, dtype=float) ** 2).to(dl.T).contiguous()
        s = k.Points()
        s.P = view(self.P, wp.vec3d)
        s.Ph = view(self.Ph, wp.vec3f)
        s.Pl = view(self.Pl, wp.vec3f)
        s.N = view(self.N, k.vec)
        s.group = view(self.group, wp.int32)
        s.rc2 = view(self.rc2, k.T)
        s.use_tg = int(use_tg)
        self.struct = s


class MachTransform:
    """Affine coordinate transformation for the Prandtl-Glauert compressibility correction."""

    def __init__(self, mach: float, alpha: float, beta_flow: float, ref_point=None):
        self.mach = float(mach)
        self.alpha = float(alpha)
        self.beta_flow = float(beta_flow)
        self.beta = math.sqrt(1.0 - self.mach * self.mach)
        self.d = freestream_direction(alpha, beta_flow)
        self.lift = lift_direction(alpha)
        self.side = side_direction(alpha, beta_flow)
        self.R = np.vstack([self.d, self.side, self.lift])
        self.ref_point = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
        self.key = (
            self.mach,
            float(self.d[0]),
            float(self.d[1]),
            float(self.d[2]),
            float(self.ref_point[0]),
            float(self.ref_point[1]),
            float(self.ref_point[2]),
        )

    def to_s(self, pts: np.ndarray) -> np.ndarray:
        """Map points to stretched free-stream axes: x_fs / beta, y_fs, z_fs."""
        p_fs = (pts - self.ref_point) @ self.R.T
        p_s = p_fs.copy()
        p_s[:, 0] /= self.beta
        return p_s

    def transform_normal(self, n: np.ndarray) -> np.ndarray:
        """Map boundary condition normals to effective normals in free-stream axes."""
        n_fs = n @ self.R.T
        n_eff = n_fs.copy()
        n_eff[:, 0] /= self.beta
        return n_eff


class DeviceLattice:
    """The lattice arrays on the GPU for one precision.

    Point coordinates are float64. Vectors between points of one source,
    core radii and normals have the type of *precision*.
    """

    def __init__(self, lattice, precision: str, mach_transform: MachTransform | None = None):
        from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION

        self.precision = precision
        self.backend = backend()   # the kernel backend of its kernels (see step_backend)
        self.mach_transform = mach_transform
        self.T = torch_dtype(precision)
        self.n_panels = int(lattice.n_panels)
        self.n_strips = int(lattice.n_strips)
        g = lattice.strip_core_group
        core_group = lattice.strip_surface if g is None else g
        self.panel_group = core_group[lattice.panel_strip]
        self.panel_trc = CROSS_SURFACE_CORE_FRACTION * lattice.width[lattice.panel_strip]
        # The target core changes the result only between different groups.
        self.use_tg = 1 if np.unique(self.panel_group).size > 1 else 0
        T = self.T
        a_k, b_k = lattice.a_kink, lattice.b_kink
        if a_k is None:
            a_k, b_k = lattice.a_te, lattice.b_te
        kink = np.any(a_k != lattice.a_te, axis=1) | np.any(b_k != lattice.b_te, axis=1)
        # All panels of a strip with leg nodes take the node path of the
        # kernels (a straight leg has a zero aft segment there). Their legs
        # lie on the oblique lines of the deflected flap, so the float32
        # Warp kernels compute their cross products as compensated products
        # of the float32 pairs (see ventorum.gpu.compensated); the float32
        # PyTorch kernels compute them in float64.
        kink = np.isin(lattice.panel_strip, lattice.panel_strip[kink])
        # A lattice without leg nodes gets the kernel set without the node
        # code (the same arithmetic for its straight legs, fewer registers).
        self.k = kernels(precision, kinks=bool(np.any(kink)))
        # Leg chains (see VortexLattice.leg_next): the ends of the own leg
        # segments are the bound points of the next panel on a chain.
        from ventorum.aero.loads import leg_ends

        a_e, b_e = leg_ends(lattice)
        nxt = np.zeros(self.n_panels, dtype=np.int32) if lattice.leg_next is None else \
            np.asarray(lattice.leg_next, dtype=np.int32)
        if mach_transform is not None:
            a_k = mach_transform.to_s(a_k)
            b_k = mach_transform.to_s(b_k)
            a_e = mach_transform.to_s(a_e)
            b_e = mach_transform.to_s(b_e)
            a_s = mach_transform.to_s(lattice.a)
            b_s = mach_transform.to_s(lattice.b)
            a_te_s = mach_transform.to_s(lattice.a_te)
            b_te_s = mach_transform.to_s(lattice.b_te)
            self.t = {
                "A": _f64(a_s), "B": _f64(b_s), "ATE": _f64(a_te_s), "BTE": _f64(b_te_s),
                "r0b": _f64(b_s - a_s).to(T).contiguous(),
                "r0a": _f64(a_s - a_te_s).to(T).contiguous(),
                "r0t": _f64(b_te_s - b_s).to(T).contiguous(),
                "rc2": _f64(np.asarray(lattice.rc, dtype=float) ** 2).to(T).contiguous(),
                "group": _i32(self.panel_group),
            }
        else:
            self.t = {
                "A": _f64(lattice.a), "B": _f64(lattice.b), "ATE": _f64(lattice.a_te), "BTE": _f64(lattice.b_te),
                "r0b": _f64(lattice.b - lattice.a).to(T).contiguous(),
                "r0a": _f64(lattice.a - lattice.a_te).to(T).contiguous(),
                "r0t": _f64(lattice.b_te - lattice.b).to(T).contiguous(),
                "rc2": _f64(np.asarray(lattice.rc, dtype=float) ** 2).to(T).contiguous(),
                "group": _i32(self.panel_group),
            }
        a_p = a_s if mach_transform is not None else lattice.a
        b_p = b_s if mach_transform is not None else lattice.b
        self.t["AK"], self.t["BK"] = _f64(a_k), _f64(b_k)
        self.t["r0ka"] = _f64(a_p - a_k).to(T).contiguous()
        self.t["r0kb"] = _f64(b_k - b_p).to(T).contiguous()
        self.t["AE"], self.t["BE"] = _f64(a_e), _f64(b_e)
        self.t["r0ta"] = _f64(a_k - a_e).to(T).contiguous()
        self.t["r0tb"] = _f64(b_e - b_k).to(T).contiguous()
        self.t["kink"] = _i32(kink.astype(np.int32))
        self.t["nxt"] = _i32(nxt)
        self.t["Ah"], self.t["Al"] = split2(self.t["A"])
        # Pairs of the other points of the compensated cross products of the
        # float32 kernels (see ventorum.gpu.kernels); float64 does not read them.
        for name in ("B", "AK", "BK", "AE", "BE"):
            if precision == "float32":
                self.t[name + "h"], self.t[name + "l"] = split2(self.t[name])
            else:
                self.t[name + "h"], self.t[name + "l"] = self.t["Ah"], self.t["Al"]
        self.TE = torch.stack([self.t["ATE"], self.t["BTE"]], dim=1)   # (n, 2, 3)
        k = self.k
        s = k.Sources()
        for name in ("A", "B", "ATE", "BTE"):
            setattr(s, name, view(self.t[name], wp.vec3d))
        s.Ah = view(self.t["Ah"], wp.vec3f)
        s.Al = view(self.t["Al"], wp.vec3f)
        for name in ("B", "AK", "BK", "AE", "BE"):
            setattr(s, name + "h", view(self.t[name + "h"], wp.vec3f))
            setattr(s, name + "l", view(self.t[name + "l"], wp.vec3f))
        for name in ("r0b", "r0a", "r0t", "r0ka", "r0kb", "r0ta", "r0tb"):
            setattr(s, name, view(self.t[name], k.vec))
        s.AK = view(self.t["AK"], wp.vec3d)
        s.BK = view(self.t["BK"], wp.vec3d)
        s.kink = view(self.t["kink"], wp.int32)
        s.n_kink = int(np.count_nonzero(kink))
        s.AE = view(self.t["AE"], wp.vec3d)
        s.BE = view(self.t["BE"], wp.vec3d)
        s.nxt = view(self.t["nxt"], wp.int32)
        s.n_chain = int(np.count_nonzero(nxt))
        self.leg_next = None if s.n_chain == 0 else nxt.astype(bool)
        s.rc2 = view(self.t["rc2"], k.T)
        s.group = view(self.t["group"], wp.int32)
        self.sources = s
        self._maps: dict = {}
        self._fixed: dict = {}
        self._cache: dict = {}
        self.lat = _lattice_tensors(lattice)

    def unknown_map(self, lattice, umap: UnknownMap) -> dict | None:
        """Return the GPU data of an unknown map, or None if its unknowns have different source counts."""
        key = bool(umap.symmetric)
        data = self._maps.get(key)
        if data is None:
            col = np.asarray(umap.panel_column)
            order = np.argsort(col, kind="stable")
            counts = np.bincount(col, minlength=umap.n)
            if counts.size != umap.n or np.any(counts != counts[0]):
                self._maps[key] = False
                return None
            src_of = order.reshape(umap.n, int(counts[0]))   # sources of each unknown, in panel order
            up = np.asarray(umap.unknown_panels)
            # Only the cores: vlm_system adds the section slope rows itself.
            tg = panel_targets(lattice, up, section_rows=False)
            if lattice.collocation == "llt":
                from ventorum.solvers.core import _llt_strip_data

                sd = _llt_strip_data(lattice, umap)
                # The matrix of the lifting line needs the influence along
                # the zero-lift direction of each strip.
                normals = sd["zero_lift"]
                eval_p = lattice.cp[up]
            else:
                sd = None
                if self.mach_transform is not None:
                    eval_p = self.mach_transform.to_s(lattice.cp[up])
                    normals = self.mach_transform.transform_normal(lattice.normal_bc[up])
                else:
                    eval_p = lattice.cp[up]
                    normals = lattice.normal_bc[up]
            pts = PointSet(self, eval_p, normals, tg.group, tg.rc, self.use_tg)
            data = {
                "n": umap.n, "symmetric": bool(umap.symmetric), "pts": pts,
                "src_of": _i32(src_of),
                "unknown_panels": _tensor(up.astype(np.int64)),
                "panel_column": _tensor(col.astype(np.int64)),
            }
            data["w_src_of"] = view(data["src_of"], wp.int32)
            if sd is not None:
                for name in ("normal", "chord_dir", "a0", "chord", "axis", "zero_lift"):
                    data[name] = _f64(sd[name])
                data["strip_np"] = np.asarray(sd["strip"], dtype=np.int64)
                data["strip"] = _tensor(data["strip_np"])
                s = data["strip_np"]
                p34 = lattice.cp[up] + 0.5 * lattice.chord[s][:, None] * lattice.chord_dir[s]
                data["p34"] = _f64(p34)
                if "section" in sd:
                    data["section"] = PointSet(self, sd["section"], normals, tg.group, tg.rc, self.use_tg)
                    data["self"] = _f64(sd["self"]).to(self.T)
            else:
                data["cp"] = _f64(lattice.cp[up])
                if self.mach_transform is not None:
                    data["nbc64"] = _f64(lattice.normal_bc[up])
            if umap.symmetric:
                left = np.setdiff1d(np.arange(lattice.n_panels), up)
                data["left"] = _tensor(left)
                data["left_mirror"] = _tensor(lattice.panel_mirror[left])
            self._maps[key] = data
        return data or None

    def ground_map(self, lattice, umap: UnknownMap) -> dict:
        """Return the data of :meth:`unknown_map` for the linear lifting line in ground effect.

        The section polars of a ground height give their line without their
        image (:func:`ventorum.solvers.core._llt_ground_strip_data`). Without
        such a polar, the data are those of :meth:`unknown_map`.
        """
        from ventorum.solvers.core import _llt_ground_strip_data, _llt_strip_data

        md, sd = self.unknown_map(lattice, umap), _llt_ground_strip_data(lattice, umap)
        if sd is _llt_strip_data(lattice, umap):
            return md
        key = (bool(umap.symmetric), "ground")
        data = self._maps.get(key)
        if data is None:
            # The views and the source columns are made again for this dict.
            data = {name: value for name, value in md.items() if isinstance(name, str) and name != "_tenuon_columns"}
            for name in ("a0", "zero_lift"):
                data[name] = _f64(sd[name])
            # The matrix has the influence along the zero-lift direction at the section points.
            tg = panel_targets(lattice, np.asarray(umap.unknown_panels), section_rows=False)
            points = ("section", sd["section"]) if "section" in sd else ("pts", lattice.cp[umap.unknown_panels])
            data[points[0]] = PointSet(self, points[1], sd["zero_lift"], tg.group, tg.rc, self.use_tg)
            self._maps[key] = data
        return data

    def fixed(self, md: dict, want_v: bool, *, section: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the transposed velocity tensor (n, n, 3) (or a placeholder) and normal part (n, n) of the fixed legs.

        The bound vortices and the chordwise legs do not depend on the flight
        condition, so this part is computed once per unknown map (the GPU
        kernel cache). Entry (i, j) is at [j, i] (see :mod:`ventorum.gpu.kernels`).
        """
        key = (md["symmetric"], want_v, section)
        out = self._fixed.get(key)
        if out is None:
            pts = md["section"] if section else md["pts"]
            n = md["n"]
            k = self.k
            fv = torch.zeros((1, n, n, 3) if want_v else (1, 1, 1, 3), dtype=self.T, device=_dev())
            fn = torch.zeros((1, n, n), dtype=self.T, device=_dev())
            cs = CaseData(self, torch.zeros((1, 3), dtype=_F64, device=_dev()), [None])
            dummy = torch.zeros((1, 1, 3), dtype=self.T, device=_dev())
            if want_v:
                launch(k.tensors[1], (1, n, n), [self.sources, pts.struct, cs.struct(pts),
                                                 md["w_src_of"], view(dummy, k.vec), 1, view(fv, k.vec), view(fn, k.T)])
            else:
                launch(k.normals[1], (1, n, n), [self.sources, pts.struct, cs.struct(pts),
                                                 md["w_src_of"], view(fn[0], k.T), view(fn, k.T)])
            out = (fv[0], fn[0])
            self._fixed[key] = out
        return out


def _lattice_tensors(lattice) -> dict:
    """Return the lattice arrays of the loads on the GPU (float64)."""
    t = {name: _f64(getattr(lattice, name)) for name in (
        "chord", "width", "area", "dl", "normal", "chord_dir", "qc_mid", "a0", "alpha_L0",
        "wake_left", "wake_right", "cp_frac")}
    t["l_vec"] = _f64(lattice.b - lattice.a)
    t["mid"] = _f64(lattice.force_points)
    t["a_te"] = _f64(lattice.a_te)
    t["b_te"] = _f64(lattice.b_te)
    t["a"] = _f64(lattice.a)
    t["b"] = _f64(lattice.b)
    return t


def device_lattice(lattice, precision: str, mach_transform: MachTransform | None = None) -> DeviceLattice:
    """Return the GPU data of *lattice* for *precision* (cached on the lattice).

    A stretched lattice (Mach > 0) depends on the Mach number and the
    free-stream direction. Only the most recent one is kept per precision,
    so a long sweep over many angles does not fill the GPU memory.

    The keys start with one of :data:`ventorum.gpu.memory.GPU_KEYS`. The
    GPU data of the cached lattices have a byte limit, and
    :func:`ventorum.gpu.release` removes them (see :mod:`ventorum.gpu.memory`).
    """
    if mach_transform is None:
        key = ("gpu_lattice", DEVICE, precision, backend())
        dl = lattice.geom_cache.get(key)
        if dl is None:
            dl = DeviceLattice(lattice, precision)
            lattice.geom_cache[key] = dl
        return dl
    key = ("gpu_lattice_mach", DEVICE, precision, backend())
    held = lattice.geom_cache.get(key)
    if held is not None and held[0] == mach_transform.key:
        return held[1]
    dl = DeviceLattice(lattice, precision, mach_transform=mach_transform)
    lattice.geom_cache[key] = (mach_transform.key, dl)
    return dl


class CaseData:
    """Per-case GPU data of a batch: wake directions, ground planes and the float64 wake-leg data.

    The wake-leg data (float32 kernels only) are ``d x TE`` and ``d . TE`` of
    the trailing-edge points of every panel (and of their images), per case,
    made by one kernel (``case_te``). The per-point part (``d x P``,
    ``d . P``) is made for each point set by :meth:`struct`. *GK* and *GO*
    are the ground planes of the cases on the GPU (see :func:`batch_data`);
    without them they are made from *grounds*.
    """

    def __init__(self, dl: DeviceLattice, D: torch.Tensor, grounds: list, GK: torch.Tensor | None = None,
                 GO: torch.Tensor | None = None):
        self.dl = dl
        K = D.shape[0]
        self.K = K
        self.D = D
        self.D_T = D if dl.T == _F64 else D.to(dl.T).contiguous()
        has = [g is not None for g in grounds]
        if any(has) and not all(has):
            raise ValueError("A GPU batch needs all cases in ground effect or none.")
        self.n_img = 1 if all(has) and K > 0 else 0
        if GK is None:
            GKh = np.zeros((K, 3))
            GOh = np.zeros(K)
            if self.n_img:
                for k, g in enumerate(grounds):
                    GKh[k] = g.normal
                    GOh[k] = g.offset
            GK, GO = _f64(GKh), _f64(GOh)
        self.GK = GK
        self.GO = GO
        # The float32 pair arrays are inputs of the Warp kernels only.
        self.pre = dl.precision != "float64" and getattr(dl.k, "backend", "warp") == "warp"
        self.arr: dict[str, torch.Tensor] = {}
        if self.pre:
            a = self.arr
            n = dl.n_panels
            f32 = torch.float32
            sfx = ("", "_i") if self.n_img else ("",)
            for x in sfx:
                for name in ("dxTh", "dxTl"):
                    a[name + x] = torch.empty((K, n, 2, 3), dtype=f32, device=_dev())
                for name in ("dTh", "dTl"):
                    a[name + x] = torch.empty((K, n, 2), dtype=f32, device=_dev())
            if self.n_img:
                a["Aih"] = torch.empty((K, n, 3), dtype=f32, device=_dev())
                a["Ail"] = torch.empty((K, n, 3), dtype=f32, device=_dev())
            img = "_i" if self.n_img else ""
            z2v = _const("z2v")
        self._views: dict = {}
        view = self._argument_view = _argument_view(dl.k)
        self._w = {
            "D": view(self.D_T, dl.k.vec), "GK": view(self.GK, wp.vec3d), "GO": view(self.GO, wp.float64),
        }
        self._keep: list = []
        if self.pre:
            wv = self._view
            launch(dl.k.case_te, (K, n), [
                wv(D, wp.vec3d), self._w["GK"], self._w["GO"], cview(dl.t, "ATE", wp.vec3d),
                cview(dl.t, "BTE", wp.vec3d), cview(dl.t, "A", wp.vec3d), self.n_img,
                wv(a["dxTh"], wp.vec3f), wv(a["dxTl"], wp.vec3f), wv(a["dTh"], wp.float32),
                wv(a["dTl"], wp.float32), wv(a["dxTh" + img], wp.vec3f), wv(a["dxTl" + img], wp.vec3f),
                wv(a["dTh" + img], wp.float32), wv(a["dTl" + img], wp.float32),
                wv(a.get("Aih", z2v), wp.vec3f), wv(a.get("Ail", z2v), wp.vec3f)])

    def _view(self, t: torch.Tensor, dtype):
        """Return the Warp view of *t*, made once per batch (*t* lives as long as the batch)."""
        key = (id(t), dtype)
        v = self._views.get(key)
        if v is None:
            name = _const_names.get(id(t))
            if name is not None and _consts[name] is t:
                # A placeholder tensor lives as long as the module, and so does its view.
                v = _const_view(name, dtype, self._argument_view)
            else:
                v = self._argument_view(t, dtype)
            self._views[key] = v
        return v

    def struct(self, pts: PointSet):
        """Return the Warp struct of the cases for the point set *pts* (it keeps its arrays alive)."""
        k = self.dl.k
        s = k.Cases()
        s.D = self._w["D"]
        s.GK = self._w["GK"]
        s.GO = self._w["GO"]
        s.n_img = self.n_img
        if getattr(k, "backend", "warp") == "torch":
            s.D64 = self.D
        keep = []
        f32 = torch.float32
        z2v, z2s, z3v, z3s = _const("z2v"), _const("z2s"), _const("z3v"), _const("z3s")
        v2 = {"dxPh": z2v, "dxPl": z2v, "dPh": z2s, "dPl": z2s, "Aih": z2v, "Ail": z2v}
        v3 = {"dxTh": z3v, "dxTl": z3v, "dTh": z3s, "dTl": z3s}
        if self.pre:
            K, m = self.K, pts.m
            view = self._view       # the struct takes the same views below
            sfx = ("", "_i") if self.n_img else ("",)
            for x in sfx:
                for name in ("dxPh", "dxPl"):
                    v2[name + x] = torch.empty((K, m, 3), dtype=f32, device=_dev())
                for name in ("dPh", "dPl"):
                    v2[name + x] = torch.empty((K, m), dtype=f32, device=_dev())
            img = "_i" if self.n_img else ""
            launch(k.case_points, (K, m), [
                view(self.D, wp.vec3d), self._w["GK"], pts.struct.P, self.n_img,
                view(v2["dxPh"], wp.vec3f), view(v2["dxPl"], wp.vec3f), view(v2["dPh"], wp.float32),
                view(v2["dPl"], wp.float32), view(v2["dxPh" + img], wp.vec3f), view(v2["dxPl" + img], wp.vec3f),
                view(v2["dPh" + img], wp.float32), view(v2["dPl" + img], wp.float32)])
            for name in ("dxTh", "dxTl", "dTh", "dTl"):
                v3[name] = self.arr[name]
            if self.n_img:
                for name in ("dxTh_i", "dxTl_i", "dTh_i", "dTl_i"):
                    v3[name] = self.arr[name]
                v2["Aih"], v2["Ail"] = self.arr["Aih"], self.arr["Ail"]
            keep += list(v2.values()) + list(v3.values())
        for name in ("dxPh", "dxPl", "dPh", "dPl"):
            v2.setdefault(name + "_i", v2[name])
        for name in ("dxTh", "dxTl", "dTh", "dTl"):
            v3.setdefault(name + "_i", v3[name])
        wv = self._view
        for name, t in v2.items():
            setattr(s, name, wv(t, wp.vec3f if t.dim() == 3 else wp.float32))
        for name, t in v3.items():
            setattr(s, name, wv(t, wp.vec3f if t.dim() == 4 else wp.float32))
        # The struct holds views: the tensors live as long as this batch.
        self._keep.extend(keep)
        return s


# Iterative solve of a batch. The cases are split into REF groups of
# consecutive cases (one group per REF_CASES cases, at most REF_MAX_GROUPS);
# the middle case of each group is the reference. The inverse of each reference
# matrix (float32) is the preconditioner of its group: each case is corrected
# with its residual in float64 until the residual is at the round-off level.
REF_CASES = 128
REF_MAX_GROUPS = 4
REF_MIN_BATCH = 4          # smaller batches use one factorisation per case
REF_MAX_ITER = 40
REF_TOL = 2.0e-13          # relative residual of a converged case (float64 matrix)
REF_ACCEPT = 1.0e-11       # largest relative residual kept without a direct solve (float64 matrix)
# A float32 matrix has relative errors of about 1e-7 in its entries: a solve to
# a relative residual of 1e-10 adds an error three orders below them.
REF_TOL32 = 1.0e-10
REF_ACCEPT32 = 1.0e-9
# Systems up to this size are solved directly in float64 for any batch (a
# batched LU of small matrices is faster than the iterations).
REF_MIN_N = 128


def residual(MT: torch.Tensor, x: torch.Tensor, b: torch.Tensor, diag64: torch.Tensor | None,
             kern, keep: list | None = None) -> torch.Tensor:
    """Return ``b - A x`` (float64) for ``A = M`` or ``A = diag(diag64) - M`` with a float64 accumulator.

    *MT* is the transposed matrix, contiguous (``MT[k, j, i] = M[k, i, j]``).
    A caller that makes many residuals of the same matrix, right-hand side
    and diagonal gives a list as *keep*: it holds their views, so the next
    call finds them again (see :func:`warp_view`).
    """
    K, n = b.shape
    out = torch.empty((K, n), dtype=_F64, device=b.device)
    dg = diag64 if diag64 is not None else b
    view = _argument_view(kern)
    T = wp.float64 if MT.dtype == torch.float64 else wp.float32
    fold = fold_cases(n, MT.element_size())
    w_mt, w_b, w_dg = view_fold(MT, T, fold, view), view(b.contiguous(), wp.float64), view(dg.contiguous(), wp.float64)
    if keep is not None and not keep:
        keep += [w_mt, w_b, w_dg]
    launch(kern.fold.residual if fold else kern.residual, (K, n),
           [w_mt, view(x.contiguous(), wp.float64), w_b, w_dg, 0 if diag64 is None else 1, view(out, wp.float64)])
    return out


def _system(MT: torch.Tensor, diag64: torch.Tensor | None, rows=None) -> torch.Tensor:
    """Return the system matrix ``M`` or ``diag(diag64) - M`` (cases *rows*) from its transpose *MT*.

    The result is a transposed view (column-major per case), in the type of *MT*.
    """
    Ms = MT if rows is None else MT[rows]
    if diag64 is None:
        return Ms.transpose(1, 2)
    A = -Ms
    A.diagonal(dim1=1, dim2=2).add_((diag64 if rows is None else diag64[rows]).to(A.dtype))
    return A.transpose(1, 2)


# Largest system that a direct solve factorises in float64 also for a float32
# matrix (the float64 LU is faster than LU in float32 with refinement there).
DIRECT64_MAX_N = 512
DIRECT64_MAX_BYTES = 256 * 1024 ** 2   # largest float64 copy of the matrices of a direct solve


def _system64(MT: torch.Tensor, diag64: torch.Tensor | None) -> torch.Tensor:
    """Return the system matrix ``M`` or ``diag(diag64) - M`` in float64 (the diagonal not rounded to the type of *MT*)."""
    A = MT.transpose(1, 2).to(_F64)
    if diag64 is None:
        return A
    A = A.neg_() if A.data_ptr() != MT.data_ptr() else -A
    A.diagonal(dim1=1, dim2=2).add_(diag64)
    return A


# The masks of the float32 direct solves whose check of the zero pivots and the
# non-finite solutions waits (see deferred_direct_checks), or None.
_DEFERRED_DIRECT: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "ventorum_deferred_direct_checks", default=None)


@contextlib.contextmanager
def deferred_direct_checks(pending: list):
    """Hold the check of the float32 direct solves (:func:`_direct`) in this context.

    The check of a float32 direct solve (a zero pivot, or a non-finite
    solution) needs the result on the host: it makes the host wait for the
    factorisation on the GPU. In this context, each such solve adds the mask
    of its bad cases (a boolean tensor on the GPU) to *pending* and returns
    the float32 solution without the check, so the host can queue the next
    kernels while the GPU factorises. The caller must test the masks with
    :func:`any_deferred_bad` after its next host sync. When a case is bad, it
    must solve again outside this context: the check then gives these cases
    the float64 LU, or raises for a singular system, as without the
    deferral.
    """
    token = _DEFERRED_DIRECT.set(pending)
    try:
        yield pending
    finally:
        _DEFERRED_DIRECT.reset(token)


def any_deferred_bad(pending: list) -> bool:
    """Return True when a mask of :func:`deferred_direct_checks` marks a bad case."""
    return any(bool(m.cpu().any()) for m in pending)


# Largest batch of one batched LU call with ROCm (HIP). The batched LU of
# hipBLAS can fail with HIPBLAS_STATUS_ALLOC_FAILED for batches of more
# systems of medium size (seen with ROCm 7.2 on Windows for n of 160 to 400
# and 24 or more systems); batches of this size or fewer do not fail.
HIP_LINALG_BATCH = 16


def _linalg(fn, *args):
    """Return ``fn(*args)`` for a batched function of :mod:`ventorum.gpu.linalg`, in batches of HIP_LINALG_BATCH with ROCm.

    The tensors in *args* have the batch on their first axis. The results
    are the same as of one call (each system has its own factorisation).
    """
    K = args[0].shape[0]
    if torch.version.hip is None or K <= HIP_LINALG_BATCH:
        return fn(*args)
    parts = [fn(*(a[k0:k0 + HIP_LINALG_BATCH] for a in args)) for k0 in range(0, K, HIP_LINALG_BATCH)]
    if isinstance(parts[0], torch.Tensor):
        return torch.cat(parts)
    return tuple(torch.cat(p) for p in zip(*parts))


def _solve(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return _linalg(linalg.solve, A, B)


def _lu_factor_ex(A: torch.Tensor):
    return _linalg(lambda a: tuple(linalg.lu_factor_ex(a)), A)


def _lu_solve(LU: torch.Tensor, piv: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return _linalg(linalg.lu_solve, LU, piv, B)


def _direct_tenuon(MT: torch.Tensor, rhs: torch.Tensor, diag64: torch.Tensor | None, kern) -> torch.Tensor:
    """Solve each case with a Tenuon float32 ``DenseLU`` factor and two float64 residual refinements.

    The results agree with the torch float32 LU and refinement path to
    round-off. A singular case (the Tenuon factorization raises
    ``RuntimeError``) or a non-finite solution gets the float64 LU, which
    raises ``torch.linalg.LinAlgError`` when the system is singular also in
    float64, as in :func:`_direct`.
    """
    from ventorum.gpu import linalg_tenuon

    K, n = rhs.shape
    A = _system(MT, diag64)
    x = torch.empty((K, n), dtype=_F64, device=rhs.device)
    bad = torch.zeros((K,), dtype=torch.bool, device=rhs.device)
    stream = torch.cuda.current_stream(MT.device)
    for k in range(K):
        try:
            factor = linalg_tenuon.factorize(A[k], stream=stream)
        except RuntimeError:
            bad[k] = True
            x[k] = 0.0
            continue
        xk = linalg_tenuon.solve(factor, rhs[k].to(torch.float32), stream=stream).to(_F64)
        for _ in range(2):
            r = residual(MT[k:k + 1], xk.unsqueeze(0), rhs[k:k + 1],
                         None if diag64 is None else diag64[k:k + 1], kern)
            xk = xk + linalg_tenuon.solve(factor, r.reshape(-1).to(torch.float32), stream=stream).to(_F64)
        x[k] = xk
    bad_mask = bad | ~torch.isfinite(x).all(dim=1)
    pending = _DEFERRED_DIRECT.get()
    if pending is not None:
        pending.append(bad_mask)
        return x
    bad_idx = torch.nonzero(bad_mask).flatten()
    if bad_idx.numel():
        x[bad_idx] = _solve(_system64(MT[bad_idx], None if diag64 is None else diag64[bad_idx]),
                            rhs[bad_idx].unsqueeze(-1)).squeeze(-1)
    return x


def _direct(MT: torch.Tensor, rhs: torch.Tensor, diag64: torch.Tensor | None, kern) -> torch.Tensor:
    """Solve every case with its own factorisation (float64 LU; large float32 systems: LU and two refinements).

    The float64 LU (``torch.linalg.solve``) raises ``torch.linalg.LinAlgError``
    for a singular system. In the float32 LU, a case with a zero pivot
    (``info != 0``) or a non-finite solution gets the float64 LU, which
    raises when the system is singular also in float64. After a manual
    selection of the Tenuon kernels, the large float32 systems use the Tenuon
    ``DenseLU`` operator (:func:`_direct_tenuon`).
    """
    if MT.dtype == torch.float64 or (MT.shape[-1] <= DIRECT64_MAX_N
                                     and MT.shape[0] * MT.shape[-1] ** 2 * 8 <= DIRECT64_MAX_BYTES):
        return _solve(_system64(MT, diag64), rhs.unsqueeze(-1)).squeeze(-1)
    if MT.dtype == torch.float32:
        from ventorum.gpu import linalg_tenuon

        if linalg_tenuon.ready(MT):
            return _direct_tenuon(MT, rhs, diag64, kern)
    A = _system(MT, diag64)
    LU, piv, info = _lu_factor_ex(A)
    x = _lu_solve(LU, piv, rhs.to(torch.float32).unsqueeze(-1)).squeeze(-1).to(_F64)
    held: list = []
    for _ in range(2):
        r = residual(MT, x, rhs, diag64, kern, held)
        x = x + _lu_solve(LU, piv, r.to(torch.float32).unsqueeze(-1)).squeeze(-1).to(_F64)
    # A zero pivot gives inf or NaN without an error: these cases get the float64 LU.
    bad_mask = (info != 0) | ~torch.isfinite(x).all(dim=1)
    pending = _DEFERRED_DIRECT.get()
    if pending is not None:
        pending.append(bad_mask)  # The caller tests it after its next host sync.
        return x
    bad = torch.nonzero(bad_mask).flatten()
    if bad.numel():
        x[bad] = _solve(_system64(MT[bad], None if diag64 is None else diag64[bad]),
                                    rhs[bad].unsqueeze(-1)).squeeze(-1)
    return x


def batched_solve(MT: torch.Tensor, rhs: torch.Tensor, diag64: torch.Tensor | None = None, kern=None) -> torch.Tensor:
    """Solve the K systems ``A x = rhs`` with ``A = M`` or ``A = diag(diag64) - M``; return x in float64.

    *MT* is the transposed matrix M (K, n, n), contiguous, float32 or float64
    (``MT[k, j, i] = M[k, i, j]``, the layout of the kernels); *rhs* (K, n)
    and *diag64* (K, n) are float64; *kern* is the kernel set of the
    precision of *MT*.

    Small systems (``n <= REF_MIN_N``) and small batches get a direct solve
    (:func:`_direct`). For the others: the cases of a sweep have similar
    matrices, so the inverse of one reference matrix per group of
    consecutive cases is the preconditioner of its group, and each case is
    corrected with its residual in float64 (defect correction; Wilkinson
    1963, Higham 2002, chapter 12) until the relative residual is at the
    round-off level (float64 matrix) or below ``REF_TOL32`` (float32 matrix:
    three orders below the errors of its entries). A case that does not
    converge, a case with a non-finite residual (NaN is not below the
    limit) and the cases of a group whose reference matrix has no inverse
    (``info != 0`` of the inversion) get a direct solve, which raises
    ``torch.linalg.LinAlgError`` for a singular system.
    """
    if kern is None:
        kern = kernels("float64" if MT.dtype == torch.float64 else "float32")
    K, n = rhs.shape
    if K < REF_MIN_BATCH or n <= REF_MIN_N:
        return _direct(MT, rhs, diag64, kern)
    tol, accept = (REF_TOL, REF_ACCEPT) if MT.dtype == torch.float64 else (REF_TOL32, REF_ACCEPT32)
    ng = max(1, min(REF_MAX_GROUPS, round(K / REF_CASES)))
    size = (K + ng - 1) // ng
    refs = [min(K - 1, g * size + size // 2) for g in range(ng)]
    inv_info = [linalg.inv_ex(_system(MT, diag64, [r]).to(torch.float32)) for r in refs]
    inv = torch.stack([iv[0] for iv, _ in inv_info])
    # A reference matrix without an inverse makes the preconditioner of its group unusable.
    ref_bad = torch.stack([info[0] != 0 for _, info in inv_info]) | ~torch.isfinite(inv).flatten(1).all(dim=1)
    pad = ng * size - K

    def precond(r: torch.Tensor) -> torch.Tensor:
        rp = torch.nn.functional.pad(r, (0, 0, 0, pad)) if pad else r
        R = rp.reshape(ng, size, n).transpose(1, 2).to(torch.float32)      # (ng, n, size)
        return torch.bmm(inv, R).transpose(1, 2).reshape(ng * size, n)[:K].to(_F64)

    bnorm = torch.clamp(torch.linalg.vector_norm(rhs, dim=1), min=1e-300)
    x = precond(rhs)
    hist: list[torch.Tensor] = []
    held: list = []
    for _ in range(REF_MAX_ITER):
        r = residual(MT, x, rhs, diag64, kern, held)
        res = torch.linalg.vector_norm(r, dim=1) / bnorm
        hist.append(res)
        # One transfer: the largest residual and whether a case still converges.
        still = (hist[-1] <= 0.5 * hist[-3]).any() if len(hist) >= 3 else torch.ones((), dtype=torch.bool,
                                                                                       device=res.device)
        top, going = torch.stack([res.max(), still.to(_F64)]).tolist()
        if top < tol:
            break
        if not going:
            break   # no case is still converging (round-off floor or divergence)
        x = x + precond(r)
    # "not <=" also marks a NaN residual (a comparison with NaN is False).
    group_bad = ref_bad.repeat_interleave(size)[:K]
    bad = torch.nonzero(~(hist[-1] <= accept) | group_bad).flatten()
    if bad.numel():
        x[bad] = _direct(MT[bad], rhs[bad], None if diag64 is None else diag64[bad], kern)
    return x


def _chunks(K: int, per_case_bytes: int):
    step = max(1, min(K, CHUNK_BYTES // max(1, per_case_bytes)))
    for k0 in range(0, K, step):
        yield k0, min(K, k0 + step)


def linear_chunks(K: int, n: int, elem: int):
    """Yield the case ranges of the chunks of a linear lifting-line batch (:func:`llt_linear`).

    Parameters
    ----------
    K : int
        Number of cases of the batch [-].
    n : int
        Number of unknowns of each case [-].
    elem : int
        Bytes of one element of the matrices [B].

    Yields
    ------
    tuple of int
        First case and the case after the last one of each chunk. The
        memory check of the batch (:mod:`ventorum.utils.validation`) uses
        the same ranges.
    """
    yield from _chunks(K, n * n * elem * 12)


def vlm_chunks(K: int, n: int, elem: int):
    """Yield the case ranges of the chunks of a vortex-lattice batch (:func:`vlm_solve`).

    The parameters and the values are those of :func:`linear_chunks`.
    """
    yield from _chunks(K, n * n * elem * 3)


def batch_data(conditions: list, wds, grounds: list) -> dict:
    """Return the per-case inputs of a batch on the GPU, in one transfer.

    ``D`` (K, 3) free-stream direction, ``V``, ``rho``, ``alpha`` (K,) speed
    [m/s], density [kg/m^3] and angle of attack [rad], ``WD`` (K, 3) wake
    direction, ``GK`` (K, 3) and ``GO`` (K,) normal and offset [m] of the
    ground plane (zero for a case without ground), and ``omega`` (K, 3) angular
    velocity [rad/s].
    """
    from ventorum.aero.system import freestream_direction

    K = len(conditions)
    buf = np.zeros(16 * K)
    D = buf[:3 * K].reshape(K, 3)
    GK = buf[6 * K:9 * K].reshape(K, 3)
    omega = buf[9 * K:12 * K].reshape(K, 3)
    V, rho, alpha, GO = (buf[(12 + j) * K:(13 + j) * K] for j in range(4))
    for k, c in enumerate(conditions):
        D[k] = freestream_direction(c.alpha, c.beta)
        V[k] = float(c.V_inf)
        rho[k] = float(c.rho)
        alpha[k] = float(c.alpha)
        omega[k, 0] = -float(getattr(c, "p", 0.0))
        omega[k, 1] = float(getattr(c, "q", 0.0))
        omega[k, 2] = -float(getattr(c, "r", 0.0))
    buf[3 * K:6 * K] = np.asarray(wds, dtype=float).reshape(-1)
    for k, g in enumerate(grounds):
        if g is not None:
            GK[k] = g.normal
            GO[k] = g.offset
    dev = _f64(buf)
    out = {
        "D": dev[:3 * K].view(K, 3), "WD": dev[3 * K:6 * K].view(K, 3), "GK": dev[6 * K:9 * K].view(K, 3),
        "omega": dev[9 * K:12 * K].view(K, 3), "has_rates": bool(np.any(omega != 0.0)),
    }
    for j, name in enumerate(("V", "rho", "alpha", "GO")):
        out[name] = dev[(12 + j) * K:(13 + j) * K]
    return out


# --------------------------------------------------------------------------- lifting line
def llt_tensors(dl: DeviceLattice, md: dict, cs: CaseData, k0: int, k1: int, want_v: bool = True):
    """Return the physical force tensor and the section influence along the zero-lift direction [1/m].

    Linear and viscous solves contract the first tensor at the quarter
    chord. The second tensor alone sets the section boundary condition.
    """
    Vt, An = _llt_influence(dl, md, cs, k0, k1, want_v)
    if "section" in md:
        _, An = _llt_influence(dl, md, cs, k0, k1, False, section=True)
    return Vt, An


def _llt_influence(dl, md, cs, k0, k1, want_v=True, *, section=False):
    """Evaluate physical or Weissinger points [m]. Store row i, column j at [k, j, i]."""
    if step_backend("tensor", dl.precision, dl) == "tenuon":
        from ventorum.gpu import kernels_tenuon

        Vt, An = kernels_tenuon.llt_influence(dl, md, cs, k0, k1, want_v, section=section)
        if section:
            pts = md["section"]
            An.diagonal(dim1=1, dim2=2).add_((md["self"] * pts.N).sum(-1))
            if want_v:
                Vt.diagonal(dim1=1, dim2=2).add_(md["self"].T)
        return Vt, An
    k = dl.k
    view = _argument_view(k)
    K, n = k1 - k0, md["n"]
    pts = md["section"] if section else md["pts"]
    fv, fn = dl.fixed(md, want_v=True, section=section)
    sub = cs if (k0 == 0 and k1 == cs.K) else cs.subset(k0, k1)
    Vt = torch.empty((K, n, n, 3) if want_v else (1, 1, 1, 3), dtype=dl.T, device=_dev())
    An = torch.empty((K, n, n), dtype=dl.T, device=_dev())
    st = sub.struct(pts)
    ki = influence_kernels(k, cs)
    fold = fold_cases(n, elem_bytes(Vt, k.vec))
    if fold:
        launch(ki.fold.tensors[2], (K, n, n), [dl.sources, pts.struct, st, md["w_src_of"],
                                              view(fv, k.vec), 1 if want_v else 0, view_fold(Vt, k.vec, True, view),
                                              view_fold(An, k.T, True, view)])
    else:
        launch(ki.tensors[2], (K, n, n), [dl.sources, pts.struct, st, md["w_src_of"],
                                         view(fv, k.vec), 1 if want_v else 0, view(Vt, k.vec),
                                         view(An, k.T)])
    if section:
        # Cayon, Gaunaa and Schmehl (2023), eq. 3. Only the direct
        # diagonal contains the two-dimensional section contribution.
        An.diagonal(dim1=1, dim2=2).add_((md["self"] * pts.N).sum(-1))
        if want_v:
            Vt.diagonal(dim1=1, dim2=2).add_(md["self"].T)
    return Vt, An


def llt_force_velocity(dl, md, cs, g):
    """Contract the physical tensor after a swept Newton solve. Return velocity [m/s]."""
    K, n = g.shape
    view = _argument_view(dl.k)
    Vt, _ = _llt_influence(dl, md, cs, 0, K)
    v = torch.empty((K, n, 3), dtype=_F64, device=_dev())
    fold = fold_cases(n, elem_bytes(Vt, dl.k.vec))
    kern = dl.k.fold.contract if fold else dl.k.contract
    launch(kern, (K, n), [view_fold(Vt, dl.k.vec, fold, view), view(g, wp.float64), view(v, wp.vec3d)])
    return v


def _subset(self: CaseData, k0: int, k1: int) -> CaseData:
    """Return the cases k0..k1 of a batch (views, no copy)."""
    new = CaseData.__new__(CaseData)
    new.dl = self.dl
    new.K = k1 - k0
    new.D = self.D[k0:k1]
    new.D_T = self.D_T[k0:k1]
    new.n_img = self.n_img
    new.GK = self.GK[k0:k1]
    new.GO = self.GO[k0:k1]
    new.pre = self.pre
    new.arr = {name: t[k0:k1] for name, t in self.arr.items()}
    new._views = {}
    k = self.dl.k
    view = new._argument_view = self._argument_view
    new._w = {"D": view(new.D_T, k.vec), "GK": view(new.GK, wp.vec3d), "GO": view(new.GO, wp.float64)}
    new._keep = []
    return new


CaseData.subset = _subset


def llt_terms(dl: DeviceLattice, md: dict, Dfs: torch.Tensor, V: torch.Tensor,
              omega: torch.Tensor | None = None, ref_point=None) -> tuple:
    """Return the diagonal and the right-hand side (K, n), and the free-stream velocity (K, 3) or onset (K, n, 3).

    The terms of :func:`ventorum.solvers.core.solve_llt_linear` (one kernel):
    ``2 / (a0_i c_i)``, ``V u . (n_i - alpha_L0_i a_s,i)`` and ``V u``.

    *omega* is the angular velocity (K, 3) [rad/s] of each case in geometry
    axes, or None for a batch without body rates. The caller decides with
    the host flag ``has_rates`` of :func:`batch_data`, so that no device
    sync is necessary here.
    """
    K, n = Dfs.shape[0], md["n"]
    if "body_wash" in md:
        onset = V[:, None, None] * Dfs[:, None, :] + md["body_wash"]
        if omega is not None:
            rp = _f64(np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float))
            onset = onset - torch.linalg.cross(omega[:, None, :], (md["p34"] - rp)[None])
        diag = (2.0 / (md["a0"] * md["chord"])).expand(K, n).contiguous()
        return diag, (onset * md["zero_lift"]).sum(-1), onset
    view = _argument_view(dl.k)
    diag = torch.empty((K, n), dtype=_F64, device=_dev())
    rhs = torch.empty((K, n), dtype=_F64, device=_dev())
    strip = [cview(md, "zero_lift", wp.vec3d), cview(md, "chord", wp.float64), cview(md, "a0", wp.float64)]
    if omega is not None:
        onset = torch.empty((K, n, 3), dtype=_F64, device=_dev())
        rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
        launch(dl.k.llt_rhs_rates, (K, n), [
            view(Dfs.contiguous(), wp.vec3d), view(V.contiguous(), wp.float64),
            view(omega.contiguous(), wp.vec3d), vec3(dl.k, rp),
            cview(md, "p34", wp.vec3d), *strip, view(diag, wp.float64), view(rhs, wp.float64),
            view(onset, wp.vec3d)])
        return diag, rhs, onset
    vinf = torch.empty((K, 3), dtype=_F64, device=_dev())
    launch(dl.k.llt_rhs, (K, n), [view(Dfs.contiguous(), wp.vec3d), view(V.contiguous(), wp.float64), *strip,
                                  view(diag, wp.float64), view(rhs, wp.float64), view(vinf, wp.vec3d)])
    return diag, rhs, vinf


def llt_linear(dl: DeviceLattice, md: dict, cs: CaseData, Dfs: torch.Tensor, V: torch.Tensor,
               omega: torch.Tensor | None = None, ref_point=None) -> tuple:
    """Solve the linear lifting line of all cases; return ``(g, v, W)``.

    *g* is the unknown circulation (K, n) [m^2/s], *v* the induced velocity
    (K, n, 3) [m/s] at the force points and *W* the local velocity (K, n, 3)
    [m/s] at the section points (:func:`section_speed` gives the speed of the
    profile drag). With section points that are not the force points, the
    section tensor comes first and gives *W*, then the force tensor: the two
    are not alive together.

    The system is that of :func:`ventorum.solvers.core.solve_llt_linear`:
    ``[2 / (a0_i c_i)] G_i - sum_j (v_ij . z_i) G_j = V u . z_i`` with
    ``z_i = n_i - alpha_L0_i a_s,i``. In ground effect, *md* is the result of
    :meth:`DeviceLattice.ground_map`.
    """
    K, n = cs.K, md["n"]
    view = _argument_view(dl.k)
    g_all = torch.empty((K, n), dtype=_F64, device=_dev())
    v_all = torch.empty((K, n, 3), dtype=_F64, device=_dev())
    elem = 8 if dl.T == torch.float64 else 4
    diag, rhs, onset = llt_terms(dl, md, Dfs, V, omega=omega, ref_point=ref_point)
    section = "section" in md
    # The velocity at section points that are not the force points, per chunk and made after its solve.
    w_parts: list = []

    def contract(Vt, g, out):
        fold = fold_cases(n, elem_bytes(Vt, dl.k.vec))
        kern = dl.k.fold.contract if fold else dl.k.contract
        launch(kern, (g.shape[0], n), [view_fold(Vt, dl.k.vec, fold, view), view(g, wp.float64), view(out, wp.vec3d)])

    for k0, k1 in linear_chunks(K, n, elem):
        Vt, An = _llt_influence(dl, md, cs, k0, k1, True, section=section)
        g = batched_solve(An, rhs[k0:k1], diag64=diag[k0:k1], kern=dl.k)
        # The PyTorch kernels copy the velocity tensor to float64 for the sum: give the matrix back before.
        del An
        g_all[k0:k1] = g
        if section:
            w_parts.append(torch.empty((k1 - k0, n, 3), dtype=_F64, device=_dev()))
            contract(Vt, g, w_parts[-1])
        else:
            contract(Vt, g, v_all[k0:k1])
        # The next tensor and the next chunk use the memory of this array again.
        del Vt
        if section:
            Vt, _ = _llt_influence(dl, md, cs, k0, k1, True)
            contract(Vt, g, v_all[k0:k1])
            del Vt, _
    induced = v_all if not section else w_parts[0] if len(w_parts) == 1 else torch.cat(w_parts)
    return g_all, v_all, induced + (onset if onset.dim() == 3 else onset[:, None, :])


def section_speed(md: dict, cs: CaseData, lattice, W: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Return ``|W|`` [m/s] (K, n) of the linear lifting line at its section points (:func:`llt_linear`).

    The image of a ground polar is removed here: the linear line holds it in
    its section line, not in the velocity tensor. *g* is the circulation
    (K, n) [m^2/s].
    """
    images = _polar_images(md, cs, lattice)
    if images is not None:
        W = W - images * g[..., None]
    return torch.linalg.vector_norm(W, dim=-1)


def strip_speeds(lattice, md: dict, speed: torch.Tensor) -> torch.Tensor:
    """Return the speed (K, n_strips) [m/s] of each strip of a lifting line from that of its unknowns (K, n)."""
    out = torch.empty((speed.shape[0], lattice.n_strips), dtype=speed.dtype, device=speed.device)
    out[:, _tensor(np.asarray(lattice.panel_strip, dtype=np.int64))] = speed[:, md["panel_column"]]
    return out


def newton_solve(JT: torch.Tensor, rhs: torch.Tensor, kern, refine: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve the K systems ``J x = rhs`` (Newton steps); return x (float64) and a mask of the singular systems.

    *JT* is the transposed Jacobian, contiguous. LU in float32 and *refine*
    refinement steps with the residual in float64 (the matrix in its own
    type). The default is two steps for a float64 Jacobian (the step of the
    given Jacobian to round-off) and none for a float32 Jacobian: its
    entries have float32 errors of the size of the error of the float32 LU,
    so a refinement does not make the step more accurate. After a manual
    selection of the Tenuon kernels, the Tenuon ``DenseLU`` operator gives
    the factor of each case; a tuned Tenuon choice keeps the LU of PyTorch.
    """
    if refine is None:
        refine = 2 if JT.dtype == torch.float64 else 0
    from ventorum.gpu import linalg_tenuon

    if linalg_tenuon.ready(JT):
        K, n = rhs.shape
        x = torch.empty((K, n), dtype=_F64, device=rhs.device)
        bad = torch.zeros((K,), dtype=torch.bool, device=rhs.device)
        stream = torch.cuda.current_stream(JT.device)
        for k in range(K):
            try:
                factor = linalg_tenuon.factorize(JT[k].transpose(0, 1).to(torch.float32), stream=stream)
            except RuntimeError:
                bad[k] = True
                x[k] = 0.0
                continue
            xk = linalg_tenuon.solve(factor, rhs[k].to(torch.float32), stream=stream).to(_F64)
            for _ in range(refine):
                r = residual(JT[k:k + 1], xk.unsqueeze(0), rhs[k:k + 1], None, kern)
                xk = xk + linalg_tenuon.solve(factor, r.reshape(-1).to(torch.float32), stream=stream).to(_F64)
            x[k] = xk
        bad = bad | ~torch.isfinite(x).all(dim=1)
        return x, bad
    LU, piv, info = _lu_factor_ex(JT.transpose(1, 2).to(torch.float32))
    x = _lu_solve(LU, piv, rhs.to(torch.float32).unsqueeze(-1)).squeeze(-1).to(_F64)
    held: list = []
    for _ in range(refine):
        r = residual(JT, x, rhs, None, kern, held)
        x = x + _lu_solve(LU, piv, r.to(torch.float32).unsqueeze(-1)).squeeze(-1).to(_F64)
    bad = (info != 0) | ~torch.isfinite(x).all(dim=1)
    return x, bad


def _airfoil_token(airfoils: list) -> tuple:
    """Return a value that changes when the list of airfoils or a value of one of them changes, and the objects it uses.

    A linear airfoil gives its four values; a tabulated airfoil gives the
    identity of its prepared tables (a new object after a change of its
    tables). The second return value keeps these objects alive, so that
    their identities are not given to new objects while the value is kept.
    """
    uniq = {id(af): af for af in airfoils}
    state = []
    refs: list = list(uniq.values())
    for i, af in uniq.items():
        if isinstance(af, LinearAirfoil):
            state.append((i, float(af.a0), float(af.alpha_L0), float(af.Cd0), float(af.Cm0)))
        elif isinstance(af, TabulatedAirfoil):
            tables = af.tables()
            refs.append(tables)
            state.append((i, id(tables)))
        else:
            state.append((i, None))
    return (tuple(map(id, airfoils)), tuple(state)), refs


def polar_struct(dl: DeviceLattice, airfoils: list, role=None, *, circulation: bool = False, token=None):
    """Return the Warp struct of the section polars of *airfoils* (one per strip) and its tensors.

    With a *role* (a key of the list, for example ``"all"`` for
    ``lattice.airfoils``) the struct is kept on *dl* and made again only
    when the airfoils or their values change (:func:`_airfoil_token`).
    With *circulation*, use the circulation lift and slope for the
    nonlinear lifting line when the polar supplies them.

    *token* is the result of :func:`_airfoil_token` for *airfoils*, when
    the caller has it from the same solve (see :func:`check_polars`): the
    airfoils are then not read again. Without it the token is made here.
    """
    if role is not None:
        token, refs = _airfoil_token(airfoils) if token is None else token
        key = ("polars", role, circulation)
        hit = dl._cache.get(key)
        if hit is not None and (hit[0] is token or hit[0] == token):
            return hit[2], hit[3]
        st, t = polar_struct(dl, airfoils, circulation=circulation)
        dl._cache[key] = (token, refs, st, t)
        return st, t
    k = dl.k
    n = len(airfoils)
    kind = np.zeros(n, dtype=np.int32)
    tab = np.zeros(n, dtype=np.int32)
    a0 = np.zeros(n)
    aL0 = np.zeros(n)
    cd0 = np.zeros(n)
    cm0 = np.zeros(n)
    tabs: dict[int, int] = {}
    tab_objs = []
    for i, af in enumerate(airfoils):
        if isinstance(af, LinearAirfoil):
            a0[i], aL0[i] = float(af.a0), float(af.alpha_L0)
            cd0[i], cm0[i] = float(af.Cd0), float(af.Cm0)
        elif isinstance(af, TabulatedAirfoil):
            kind[i] = 1
            aL0[i] = float(af.alpha_L0)  # where the strip couple reads its zero-lift moment
            if id(af) not in tabs:
                tabs[id(af)] = len(tab_objs)
                tab_objs.append(af)
            tab[i] = tabs[id(af)]
        else:
            raise TypeError(f"The GPU pipelines support linear and tabulated airfoils, not {type(af).__name__}.")
    n_tab = max(1, len(tab_objs))
    n_max = max([af.tables()[0].size for af in tab_objs] + [2])
    x = np.zeros((n_tab, n_max))
    npts = np.full(n_tab, 2, dtype=np.int32)
    has_cm = np.zeros(n_tab, dtype=np.int32)
    tables = {key: np.zeros((n_tab, n_max - 1, 4)) for key in ("Cl", "dCl", "Cd", "Cm")}
    for t, af in enumerate(tab_objs):
        f = af._pchip()
        if circulation and af.has_circulation_lift:
            # Keep the pressure curve in the shared airfoil interpolator.
            f = {**f, "Cl": f["Clc"], "dCl": f["dClc"]}
        xa = af.tables()[0]
        x[t, :xa.size] = xa
        npts[t] = xa.size
        for key in tables:
            if key in f:
                c = np.asarray(f[key].c)            # (order, pieces), highest power first
                tables[key][t, :c.shape[1], 4 - c.shape[0]:] = c.T
        has_cm[t] = 1 if "Cm" in f else 0
    t = {"kind": _i32(kind), "tab": _i32(tab), "a0": _f64(a0), "aL0": _f64(aL0), "cd0": _f64(cd0),
         "cm0": _f64(cm0), "x": _f64(x), "npts": _i32(npts), "has_cm": _i32(has_cm),
         "ccl": _f64(tables["Cl"]), "cdcl": _f64(tables["dCl"]), "ccd": _f64(tables["Cd"]), "ccm": _f64(tables["Cm"])}
    st = k.Polars()
    for name in ("kind", "tab", "npts", "has_cm"):
        setattr(st, name, view(t[name], wp.int32))
    for name in ("a0", "aL0", "cd0", "cm0", "x", "ccl", "cdcl", "ccd", "ccm"):
        setattr(st, name, view(t[name], wp.float64))
    return st, t


def _project(Vt: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Return the component of a velocity tensor (K, n, n, 3) along one vector (n, 3) per target, contiguous."""
    return torch.einsum("kjic,ic->kji", Vt, direction.to(Vt.dtype)).contiguous()


# Smallest velocity tensor [entries, K n^2] whose two projections use the
# kernel nl_project. PyTorch gives a projection (:func:`_project`) to cuBLAS
# as n products of a (K n, 3) and a (3, 1) matrix. cuBLAS is slow for such thin
# products: on a large tensor each one takes several times the time that the
# reads and the writes need. The kernel makes both projections with one read of
# the tensor. The search of the order (:func:`_projection_order`) costs the host
# about as much as the kernel gains on a smaller tensor.
PROJECTION_KERNEL_ENTRIES = 2 ** 18

# The orders of the three products of an entry that cuBLAS uses, as the
# arguments *second* and *fused* of the kernel nl_project. On the GPU of the
# tests, the projections use one of the first two and other thin products use
# the others. Another GPU can use an order that is not in the list.
_PROJECTION_ORDERS = ((1, 1), (2, 1), (1, 3), (2, 3), (1, 0), (2, 0))
_projection_orders: dict[tuple, tuple[int, int] | None] = {}


def _launch_projections(k, Vt: torch.Tensor, w_normal, w_axis, order: tuple[int, int], An: torch.Tensor,
                        As: torch.Tensor) -> None:
    """Launch the kernel nl_project on *Vt* (K, n, n, 3) with the views of the directions (n,); fill *An* and *As*."""
    fold, view = fold_cases(Vt.shape[1], elem_bytes(Vt, k.vec)), _argument_view(k)
    launch(k.fold.nl_project if fold else k.nl_project, tuple(An.shape), [
        view_fold(Vt, k.vec, fold, view), w_normal, w_axis, *order, view_fold(An, k.T, fold, view),
        view_fold(As, k.T, fold, view)])


def _projection_order(dl: DeviceLattice, K: int, n: int) -> tuple[int, int] | None:
    """Return the order of the operations with which the kernel nl_project gives the bits of :func:`_project`.

    A sum of three products has other last bits in another order, and the
    Newton steps use these bits. cuBLAS selects its order from the size of
    the product, the precision and the GPU, and it does not document the
    rule. The first use of a size therefore finds the order with a tensor of
    random numbers, and the process keeps it. The caller asks for it before
    it makes its velocity tensor, which then takes the same memory.

    Returns
    -------
    tuple of int or None
        The arguments *second* and *fused* of the kernel. None gives the
        projections to PyTorch: a small tensor
        (:data:`PROJECTION_KERNEL_ENTRIES`), the PyTorch kernels, or an
        order that is not in the list.
    """
    k = dl.k
    if K * n * n < PROJECTION_KERNEL_ENTRIES or getattr(k, "backend", "warp") == "torch":
        return None
    key = (DEVICE, dl.precision, K, n)
    if key not in _projection_orders:
        random = torch.Generator(_dev()).manual_seed(0)   # its own state: the generators of the user do not change
        Vt = torch.rand((K, n, n, 3), dtype=dl.T, device=_dev(), generator=random)
        direction = torch.rand((n, 3), dtype=_F64, device=_dev(), generator=random)
        expected, out = _project(Vt, direction), torch.empty((K, n, n), dtype=dl.T, device=_dev())
        w_direction = view(direction, wp.vec3d)

        def same(order: tuple[int, int]) -> bool:
            _launch_projections(k, Vt, w_direction, w_direction, order, out, out)
            return torch.equal(out, expected)

        _projection_orders[key] = next(filter(same, _PROJECTION_ORDERS), None)
    return _projection_orders[key]


def _projections(dl: DeviceLattice, md: dict, Vt: torch.Tensor, order: tuple[int, int] | None) -> tuple:
    """Return the components of the velocity tensor along the normal and the axis of each strip (K, n, n), contiguous.

    *order* is the result of :func:`_projection_order`. The two ways give
    the same bits.
    """
    if order is None:
        return _project(Vt, md["normal"]), _project(Vt, md["axis"])
    An, As = (torch.empty(Vt.shape[:3], dtype=Vt.dtype, device=Vt.device) for _ in range(2))
    _launch_projections(dl.k, Vt, cview(md, "normal", wp.vec3d), cview(md, "axis", wp.vec3d), order, An, As)
    return An, As


def _polar_images(md: dict, cs: CaseData, lattice, airfoils: list | None = None) -> torch.Tensor | None:
    """Return the image velocity of the section polars (K, n, 3) [1/m], or None (``core.polar_image_velocity``).

    *airfoils* are the airfoils of the strips when they are not those of *lattice*.
    """
    from ventorum.core.trust import _llt_weissinger_mask

    strips = md["strip_np"]
    airfoils = lattice.airfoils if airfoils is None else airfoils
    heights = polar_ground_heights([airfoils[s] for s in strips]) if cs.n_img else None
    if heights is None:
        return None
    on = np.isfinite(heights)
    chord = lattice.chord[strips]
    images = image_velocity(md["chord_dir"], md["normal"], cs.GK[:, None, :],
                            _f64(0.5 * chord * _llt_weissinger_mask(lattice)[strips]),
                            _f64(np.where(on, heights, 1.0) * chord), torch)
    return images * _f64(on.astype(float))[:, None]


def llt_nonlinear_prepare(dl: DeviceLattice, md: dict, cs: CaseData, lattice, Dfs: torch.Tensor,
                          V: torch.Tensor, omega: torch.Tensor | None = None, ref_point=None, umap=None) -> dict:
    """Return the data of the Newton solves of a batch: velocity tensor, projections, polars, linear start.

    The projections are those of the section relation
    (:mod:`ventorum.aero.section_speed`): on the strip normal ``n`` and on the
    axis ``a_s``. The start solves its linear form
    ``2 G / (a0 c) = W . (n - alpha_L0 a_s)``, the system of :func:`llt_linear`.

    With the unknown map *umap*, the result also holds the strips of the
    onset-speed rule of each case (:func:`_llt_rule_cases`): ``rule`` (K, n),
    or None when no case has such strips, ``g_rule`` (K, n), the start of the
    solves with the rule, and ``tested`` (K,), False for a case whose strips of
    the rule have too much area.
    """
    K, n = cs.K, md["n"]
    k = dl.k
    order = _projection_order(dl, K, n)
    Vt, Az = _llt_influence(dl, md, cs, 0, K, section="section" in md)
    strips = md["strip_np"]
    images = _polar_images(md, cs, lattice)
    if images is not None:
        # The polars hold this part of the ground images (one diagonal term per strip).
        Vt.diagonal(dim1=1, dim2=2).sub_(images.transpose(1, 2).to(Vt.dtype))
        Az.diagonal(dim1=1, dim2=2).sub_((images * md["zero_lift"]).sum(-1).to(Az.dtype))
    pol, pol_t = polar_struct(dl, [lattice.airfoils[s] for s in strips],
                              role=("unknowns", md["symmetric"]), circulation=True)
    diag, rhs, vinf = llt_terms(dl, md, Dfs, V, omega=omega, ref_point=ref_point)
    onset = vinf if vinf.dim() == 3 else vinf[:, None, :]
    scale = torch.linalg.vector_norm(onset, dim=-1) * md["chord"]
    g_lin = batched_solve(Az, rhs, diag64=diag, kern=k)
    cases = (None if umap is None
             else _llt_rule_cases(dl, md, lattice, umap, Vt, Az, rhs, diag, vinf, g_lin))
    # Free the matrix of the start before the two projections.
    del Az
    An, As = _projections(dl, md, Vt, order)
    prep = {"dl": dl, "md": md, "K": K, "n": n, "Vt": Vt, "An": An, "As": As, "pol": pol, "pol_t": pol_t,
            "Vinf": vinf, "scale": scale, "g_lin": g_lin, "separate_force": "section" in md or images is not None}
    if cases is not None:
        prep["rule"], prep["g_rule"], prep["tested"] = cases
    return prep



def llt_rule_test(md: dict, Vt: torch.Tensor, vinf: torch.Tensor, g: torch.Tensor, kern) -> torch.Tensor:
    """Return the strips (K, n) of the onset-speed rule at the circulation *g* (K, n) [m^2/s].

    The test of :func:`ventorum.aero.section_speed._onset_speed_strips` on the
    velocity tensor *Vt* of the cases and their onset *vinf* [m/s], (K, 3) or
    (K, n, 3).
    """
    K, n = g.shape
    view = _argument_view(kern)
    W = torch.empty((K, n, 3), dtype=_F64, device=_dev())
    fold = fold_cases(n, elem_bytes(Vt, kern.vec))
    contract = kern.fold.contract if fold else kern.contract
    launch(contract, (K, n), [view_fold(Vt, kern.vec, fold, view), view(g.contiguous(), wp.float64),
                             view(W, wp.vec3d)])
    onset = vinf if vinf.dim() == 3 else vinf[:, None, :]
    return _onset_speed_strips(W + onset, onset, md["axis"])


def _llt_rule_cases(dl: DeviceLattice, md: dict, lattice, umap, Vt: torch.Tensor, Az: torch.Tensor,
                    rhs: torch.Tensor, diag: torch.Tensor, vinf: torch.Tensor, g_lin: torch.Tensor) -> tuple:
    """Return the strips of the onset-speed rule of each case, the start with the rule and the tested cases.

    The strips are those of the linear solution *g_lin*
    (:func:`ventorum.solvers.core._llt_onset_speed_strips`). A case whose
    strips have too much area of one surface has no strip, and *tested* (K,)
    is False for it. The start with the rule is the linear solution with the
    onset speed on these strips (:func:`ventorum.solvers.core._llt_rule_start`):
    on a row i of the rule, ``a_s' = 0`` and ``s' = U . a``. The matrix
    *Az* (row i, column j at [k, j, i]) changes on these rows.
    """
    from ventorum.solvers.core import _llt_strip_data, _onset_speed_area_ok

    k = dl.k
    rule = llt_rule_test(md, Vt, vinf, g_lin, k)
    host = rule.cpu().numpy()
    tested = np.ones(host.shape[0], dtype=bool)
    for case in np.flatnonzero(host.any(axis=1)):
        if not _onset_speed_area_ok(lattice, umap, host[case]):
            tested[case] = False
    if not (host.any(axis=1) & tested).any():
        # No case has strips of the rule: the batch keeps no array for them.
        return None, g_lin, tested
    if not tested.all():
        rule[torch.as_tensor(np.flatnonzero(~tested), device=rule.device)] = False
    g_rule = g_lin
    cases = torch.nonzero(rule.any(dim=1)).flatten()
    if cases.numel():
        columns = torch.nonzero(rule[cases].any(dim=0)).flatten()
        zero_lift = _f64(_llt_strip_data(lattice, umap)["alpha_L0"])
        # Without camber on the strips of the rule, the start of the rule is the linear solution.
        if bool(zero_lift[columns].any()):
            onset = vinf if vinf.dim() == 3 else vinf[:, None, :]
            factor = zero_lift[None, columns] * rule[cases][:, columns]
            along = torch.einsum("kjic,ic->kji", Vt.index_select(0, cases).index_select(2, columns).to(Az.dtype),
                                 md["axis"][columns].to(Az.dtype))
            matrix = Az.index_select(0, cases)
            matrix[:, :, columns] += factor[:, None, :].to(Az.dtype) * along
            # On a row of the rule, U . (n - alpha_L0 a_s') - alpha_L0 s' has U . a in place of U . a_s.
            speed = (onset * md["axis"]).sum(-1) - (onset * md["chord_dir"]).sum(-1)
            rhs_rule = rhs[cases] + zero_lift[None, :] * rule[cases] * speed[cases]
            g_rule = g_lin.clone()
            g_rule[cases] = batched_solve(matrix, rhs_rule, diag64=diag[cases], kern=k)
    return rule, g_rule, tested


# The GPU hands the cases that are still not converged after this many Newton
# iterations to the CPU solver (see llt_nonlinear, handover).
HANDOVER_ITERATIONS = 25

# Line search of the Newton steps (the values of solve_llt_nonlinear): the step
# lengths 1, 1/2, ... 1/1024, then the damping factors of the fixed-point fallback.
_LAMBDAS = [0.5 ** i for i in range(11)]
_OMEGAS = [0.5, 0.25, 0.1, 0.05, 0.02]


def _trial_steps() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the step lengths of the trials and their direction (0 Newton step, 1 fixed point) on the GPU."""
    t = _consts.get("trials")
    if t is None:
        t = _consts["trials"] = (_f64(np.array(_LAMBDAS + _OMEGAS)),
                                 _i32(np.array([0] * len(_LAMBDAS) + [1] * len(_OMEGAS))))
    return t


def llt_nonlinear(prep: dict, tol: float, max_iter: int, g_start: torch.Tensor | None = None,
                  active0: torch.Tensor | None = None, handover: int = 0, handover_after: int = 8,
                  rule: torch.Tensor | None = None) -> dict:
    """Solve the nonlinear lifting line of all cases with Newton's method.

    The method of :func:`ventorum.solvers.core.solve_llt_nonlinear` for all
    cases together: the residual ``R_i = 2 G_i - c_i |W_s,i| Cl_i(alpha_i)``
    (:mod:`ventorum.aero.section_speed`), the Jacobian, the backtracking
    line search with the
    sufficient-decrease test (step lengths 1 to 1/1024), and the damped
    fixed-point fallback. The local velocity is linear in the circulation,
    so all trial points of one iteration come from two products with the
    velocity tensor and are evaluated in one kernel; each case then takes
    the first trial that the CPU rules accept. A case stops when it
    converges, when no trial lowers its residual, or after *max_iter*
    iterations.

    Parameters
    ----------
    g_start : (K, n) tensor or None
        Start circulation of the unknowns [m^2/s]; None starts from the
        linear form of the section relation (the same velocity tensor).
    active0 : (K,) bool tensor or None
        The cases to iterate; the others are only evaluated at their start.
    handover, handover_after : int
        After *handover_after* iterations, stop when no more than *handover*
        cases are still iterating; they are returned in ``unresolved``.
    rule : (K, n) bool tensor or None
        The strips of the onset-speed rule of each case: they take the
        chordwise speed of their onset
        (:func:`ventorum.aero.section_speed._onset_speed_relation`). None:
        all strips have the full relation.

    Returns
    -------
    dict
        ``g`` (K, n) circulation of the unknowns, ``alpha`` (K, n) section
        angles [rad], ``W`` (K, n, 3) local velocity [m/s], ``converged``
        (K,), ``iterations`` (K,), ``history`` (list of K lists of floats),
        ``unresolved`` (K,).
    """
    dl, md, K, n = prep["dl"], prep["md"], prep["K"], prep["n"]
    k = dl.k
    view = _argument_view(k)
    dev = _dev()
    i32 = torch.int32
    Vt, An, As, pol = prep["Vt"], prep["An"], prep["As"], prep["pol"]
    Vinf, scale = prep["Vinf"], prep["scale"]
    strip = [cview(md, "chord", wp.float64), cview(md, "normal", wp.vec3d), cview(md, "axis", wp.vec3d)]
    # The strips of the onset-speed rule and their chordwise onset speed U . a [m/s]. Without such strips, the
    # kernels get no array and read none.
    w_rule = [None, None]
    if rule is not None:
        marked = rule.to(i32).contiguous()
        onset = Vinf if Vinf.dim() == 3 else Vinf[:, None, :]
        chord_onset = (onset * md["chord_dir"]).sum(-1).expand(K, n).contiguous()
        w_rule = [view(marked, wp.int32), view(chord_onset, wp.float64)]
    w_scale = view(scale, wp.float64)
    fold = fold_cases(n, elem_bytes(Vt, k.vec))
    w_Vt = view_fold(Vt, k.vec, fold, view)
    w_An = view_fold(An, k.T, fold, view)
    w_As = view_fold(As, k.T, fold, view)
    contract = k.fold.contract if fold else k.contract
    contract2 = k.fold.contract2 if fold else k.contract2
    jacobian = k.fold.nl_jacobian if fold else k.nl_jacobian
    g = (prep["g_lin"] if g_start is None else g_start).clone().contiguous()
    lam, sel = _trial_steps()
    L = lam.shape[0]
    w_lam, w_sel = view(lam, wp.float64), view(sel, wp.int32)
    st = {name: torch.empty((K, n), dtype=_F64, device=dev) for name in ("R", "alpha", "c_n", "c_s", "d2")}
    w_st = {name: view(t, wp.float64) for name, t in st.items()}
    flags = {name: torch.zeros(K, dtype=i32, device=dev) for name in ("accepted", "conv", "active", "has_step", "iters")}
    flags["active0"] = (torch.ones(K, dtype=i32, device=dev) if active0 is None else active0.to(i32).contiguous())
    w_f = {name: view(t, wp.int32) for name, t in flags.items()}
    f0 = torch.empty(K, dtype=_F64, device=dev)
    w_f0 = view(f0, wp.float64)
    step = torch.zeros((K, n), dtype=_F64, device=dev)
    w_step = view(step, wp.float64)
    U1 = torch.empty((K, n, 3), dtype=_F64, device=dev)
    U2 = torch.empty((K, n, 3), dtype=_F64, device=dev)
    w_U1, w_U2 = view(U1, wp.vec3d), view(U2, wp.vec3d)
    mer = torch.empty((K, L), dtype=_F64, device=dev)
    w_mer = view(mer, wp.float64)
    w_rr = view(torch.empty((K, L, n), dtype=_F64, device=dev), wp.float64)

    W = torch.empty((K, n, 3), dtype=_F64, device=dev)
    launch(contract, (K, n), [w_Vt, view(g, wp.float64), view(W, wp.vec3d)])
    W.add_(Vinf if Vinf.dim() == 3 else Vinf[:, None, :])
    w_W, w_g = view(W, wp.vec3d), view(g, wp.float64)

    def state() -> None:
        launch(k.nl_state, (K, n), [w_W, w_g, *strip, pol, *w_rule, w_st["R"], w_st["alpha"], w_st["c_n"],
                                    w_st["c_s"], w_st["d2"]])

    def reduce(first: int) -> torch.Tensor:
        res = torch.empty(K, dtype=_F64, device=dev)
        launch(k.nl_reduce, (K,), [w_st["R"], w_scale, float(tol), first, w_f["accepted"], w_f["active0"],
                                   w_f["conv"], w_f["active"], w_f0, view(res, wp.float64)])
        return res

    state()
    hist = [reduce(1)]
    hist_on = [torch.ones(K, dtype=i32, device=dev)]
    unresolved = torch.zeros(K, dtype=torch.bool, device=dev)
    for it_count in range(int(max_iter)):
        idx = torch.nonzero(flags["active"]).flatten()
        m = int(idx.shape[0])
        if m == 0:
            break
        if handover and ((it_count >= handover_after and m <= handover) or it_count >= HANDOVER_ITERATIONS):
            # A few slow cases, or cases that Newton's method does not bring
            # to the tolerance in HANDOVER_ITERATIONS iterations (it converges
            # in a few iterations when it converges): the CPU solves them with
            # its restarts (one GPU iteration costs the same for one case as
            # for many).
            unresolved = flags["active"] != 0
            break
        # Jacobian of the active cases (transposed) and the Newton step.
        JT = torch.empty((m, n, n), dtype=dl.T, device=dev)
        launch(jacobian, (m, n, n), [view(idx.to(i32), wp.int32), w_An, w_As, w_st["c_n"], w_st["c_s"],
                                    view_fold(JT, k.T, fold, view)])
        step_a, bad = newton_solve(JT, -st["R"][idx], k)
        step.zero_()
        step[idx] = torch.where(bad[:, None], 0.0, step_a)
        flags["has_step"].zero_()
        flags["has_step"][idx] = (~bad).to(i32)
        launch(contract2, (K, n), [w_Vt, w_step, w_st["d2"], w_U1, w_U2])
        launch(k.nl_trials, (K, L, n), [w_W, w_U1, w_U2, w_g, w_step, w_st["d2"], w_lam, w_sel, *strip,
                                        w_scale, pol, *w_rule, w_rr])
        launch(k.nl_merit, (K, L), [w_rr, w_mer])
        # The first accepted trial of each case (the order of the CPU rules)
        # and the new state.
        launch(k.nl_update, (K, n), [w_mer, w_f0, w_lam, w_sel, len(_LAMBDAS), w_f["has_step"], w_f["active"],
                                     w_step, w_st["d2"], w_U1, w_U2, w_g, w_W, w_f["accepted"], w_f["iters"]])
        state()
        hist.append(reduce(0))
        hist_on.append(flags["accepted"].clone())
    H = torch.stack(hist).cpu().numpy()
    Hon = torch.stack(hist_on).cpu().numpy() != 0
    history = [[float(H[t, c]) for t in range(H.shape[0]) if Hon[t, c]] for c in range(K)]
    return {"g": g, "alpha": st["alpha"].clone(), "W": W, "converged": flags["conv"] != 0,
            "iterations": flags["iters"].to(torch.int64), "history": history, "unresolved": unresolved}


def to_panels(lattice, md: dict, g: torch.Tensor, v: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return the circulation (K, n_panels) and the control-point velocity (K, n_panels, 3) of every panel.

    On a symmetric map a left panel gets the circulation of its mirror panel,
    and the mirror image of its velocity.
    """
    G = g[:, md["panel_column"]]
    if v is None:
        return G, None
    K = g.shape[0]
    vp = torch.empty((K, lattice.n_panels, 3), dtype=_F64, device=g.device)
    vp[:, md["unknown_panels"]] = v
    if md["symmetric"]:
        vp[:, md["left"]] = vp[:, md["left_mirror"]] * _const("mirror")
    return G, vp


# --------------------------------------------------------------------------- vortex lattice
def check_section_ground(matrix: torch.Tensor, rows: torch.Tensor, *, rings: bool = False) -> float:
    """Test the strip response of a real ground system [1/m] on its device.

    As in :func:`ventorum.aero.section_slope.check_ground`, use the sum of
    horseshoes or the last ring. Transfer only the reduced matrix for the
    eigenvalue test. Return the feedback margin [-].
    """
    from ventorum.aero.section_slope import check_feedback
    from ventorum.core.errors import ValidityError

    ns, nc = rows.shape
    forcing = rows.new_zeros((ns * nc, ns))
    i = torch.arange(ns * nc, device=rows.device)
    forcing[i, i // nc] = rows.flatten()
    try:
        u = linalg.solve(matrix.to(_F64), forcing).reshape(ns, nc, ns)
    except torch.linalg.LinAlgError as exc:
        raise ValidityError("The ground system is singular before the section slope correction.") from exc
    response = u[:, -1] if rings else u.sum(1)
    return check_feedback(response.cpu().numpy(), torch.finfo(matrix.dtype).eps)


def vlm_system(dl: DeviceLattice, md: dict, cs: CaseData, k0: int, k1: int, lattice=None) -> torch.Tensor:
    """Return the transposed VLM systems [1/m] including the strip correction."""
    matrix = _vlm_influence(dl, md, cs, k0, k1, lattice)
    if lattice is None or not lattice.fixed_control_points:
        return matrix
    from ventorum.aero.section_slope import margin_key, record_margin, steady_rows, stretched_rows

    rows = md.get("slope_rows")
    if rows is None:
        mt = dl.mach_transform
        if mt is None:
            host = steady_rows(lattice)
        else:
            # The stretched section has the incompressible target a0, as
            # in the CPU assembly (ventorum.solvers.core.assemble_vlm).
            host = stretched_rows(lattice.a, lattice.b, lattice.cp, lattice.normal_bc, lattice.control_frac,
                                  lattice.chord, lattice.chord_dir, lattice.normal, lattice.a0, np,
                                  mt.to_s, mt.transform_normal, np.array([mt.beta * mt.beta, 1.0, 1.0]))
        rows = md["slope_rows"] = _f64(host)
    nc = rows.shape[1]
    if cs.n_img:
        # Check the full system, including antisymmetric modes. Transfer
        # only the reduced response to the host for its eigenvalues.
        from ventorum.aero.system import make_unknown_map

        full = dl.unknown_map(lattice, make_unknown_map(lattice, False)) if md["symmetric"] else md
        normals = cs.GK.cpu().numpy()
        offsets = cs.GO.cpu().numpy()
        for j in range(k0, k1):
            raw = _vlm_influence(dl, full, cs, j, j + 1, lattice)[0] if md["symmetric"] else matrix[j - k0]
            value = check_section_ground(raw.T, rows)
            record_margin(lattice, margin_key(normals[j], offsets[j]), value)
    # The kernels store A[i, j] at [j, i]. Each row couples to all
    # strengths of its own strip, once, also on a folded lattice.
    terms = rows.reshape(-1)[md["unknown_panels"]].reshape(-1, nc)
    ids = torch.arange(md["n"], device=rows.device).reshape(-1, nc)
    matrix[:, ids[:, :, None], ids[:, None, :]] += terms[:, None, :].to(matrix.dtype)
    return matrix


def _vlm_influence(dl: DeviceLattice, md: dict, cs: CaseData, k0: int, k1: int, lattice=None) -> torch.Tensor:
    """Return the transposed normal-velocity influence matrices (K, n, n) of the vortex lattice for cases k0..k1.

    The bound vortices and chordwise legs come from the GPU kernel cache;
    each case adds its wake legs and ground images. With more chordwise
    panels than one, the wake legs come from the wake table (one evaluation
    per wake group and point, :func:`_wake_groups`).
    """
    if step_backend("influence", dl.precision, dl) == "tenuon":
        from ventorum.gpu import kernels_tenuon

        return kernels_tenuon.vlm_influence(dl, md, cs, k0, k1)
    k = dl.k
    view = _argument_view(k)
    K, n = k1 - k0, md["n"]
    _, fn = dl.fixed(md, want_v=False)
    sub = cs if (k0 == 0 and k1 == cs.K) else cs.subset(k0, k1)
    st = sub.struct(md["pts"])
    An = torch.empty((K, n, n), dtype=dl.T, device=_dev())
    wg = _wake_groups(dl, lattice) if lattice is not None else None
    ki = influence_kernels(k, cs)
    elem = 8 if dl.T == torch.float64 else 4
    fold = fold_cases(n, elem) or (wg is not None and fold_cases(wg["n"], elem))
    if wg is None or wg["n"] * 2 > lattice.n_panels:
        if fold:
            launch(ki.fold.normals[2], (K, n, n), [dl.sources, md["pts"].struct, st, md["w_src_of"], view(fn, k.T),
                                                  view_fold(An, k.T, True, view)])
        else:
            launch(ki.normals[2], (K, n, n), [dl.sources, md["pts"].struct, st, md["w_src_of"], view(fn, k.T),
                                             view(An, k.T)])
        return An
    nw = wg["n"]
    table = torch.empty((K, nw, n), dtype=dl.T, device=_dev())
    table_kern = ki.fold.wake_table if fold else ki.wake_table
    launch(table_kern, (K, nw, n), [dl.sources, md["pts"].struct, st, view(wg["rep"], wp.int32), 0,
                                   view_fold(table, k.T, fold, view)])
    table_img = table
    if cs.n_img:
        table_img = torch.empty((K, nw, n), dtype=dl.T, device=_dev())
        launch(table_kern, (K, nw, n), [dl.sources, md["pts"].struct, st, view(wg["rep"], wp.int32), 1,
                                       view_fold(table_img, k.T, fold, view)])
    wgroup = wg.get("panel_group32")
    if wgroup is None:
        wgroup = wg["panel_group32"] = wg["inverse"].to(torch.int32).contiguous()
    kern = ki.fold.normal_from_table if fold else ki.normal_from_table
    launch(kern, (K, n, n), [dl.sources, md["pts"].struct, st, md["w_src_of"], view(wgroup, wp.int32),
                            view(fn, k.T), view_fold(table, k.T, fold, view), view_fold(table_img, k.T, fold, view),
                            view_fold(An, k.T, fold, view)])
    return An


def vlm_solve(dl: DeviceLattice, md: dict, cs: CaseData, lattice, Dfs: torch.Tensor, V: torch.Tensor,
              omega: torch.Tensor | None = None, ref_point=None) -> torch.Tensor:
    """Solve the vortex lattice of all cases; return the circulation of the unknowns (K, n) [m^2/s].

    The system is that of :func:`ventorum.solvers.core.solve_vlm`: flow
    tangency ``(V_inf + v) . n_bc = 0`` at the control points.

    *omega* is the angular velocity (K, 3) [rad/s] of each case in geometry
    axes, or None for a batch without body rates. The caller decides with
    the host flag ``has_rates`` of :func:`batch_data`, so that no device
    sync is necessary here.
    """
    K, n = cs.K, md["n"]
    nbc = md.get("nbc64")
    if nbc is None:
        nbc = md["nbc64"] = _f64(lattice.normal_bc[md["unknown_panels"].cpu().numpy()])
    rhs = -V[:, None] * (Dfs @ nbc.T)
    if omega is not None:
        rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
        cp = md.get("cp")
        if cp is None:
            cp = md["cp"] = _f64(lattice.cp[md["unknown_panels"].cpu().numpy()])
        rel = cp - _f64(rp)
        w_rot = -torch.linalg.cross(omega[:, None, :], rel[None, :, :])
        rhs = rhs - torch.sum(nbc[None, :, :] * w_rot, dim=-1)
    if "body_wash" in md:
        rhs = rhs - (nbc * md["body_wash"]).sum(-1)
    g_all = torch.empty((K, n), dtype=_F64, device=_dev())
    elem = 8 if dl.T == torch.float64 else 4
    for k0, k1 in vlm_chunks(K, n, elem):
        An = vlm_system(dl, md, cs, k0, k1, lattice)
        g_all[k0:k1] = batched_solve(An, rhs[k0:k1], kern=dl.k)
        del An   # The next chunk uses this memory again.
    return g_all


def load_points(dl: DeviceLattice, lattice, fold: bool) -> dict:
    """Return the evaluation points of the vortex-lattice loads on the GPU (cached per fold flag).

    The point sets are those of :func:`ventorum.aero.loads.compute_loads_batch`:
    the force points and the two leg mid-points of every panel. With *fold*
    only the panels of the right half are evaluated; a left panel gets the
    mirror image of the point set ``swap[k]`` of its mirror panel.
    """
    from ventorum.aero.loads import _symmetric_fold, leg_segments

    key = ("load_points", fold)
    data = dl._cache.get(key)
    if data is None:
        mid = lattice.force_points
        start, end = leg_segments(lattice)
        # One point set per leg segment set (two, or four with hinge nodes).
        points = [mid] + list((0.5 * (start + end)).reshape(-1, lattice.n_panels, 3))
        if dl.mach_transform is not None:
            points = [dl.mach_transform.to_s(pk) for pk in points]
        swap = [0, 2, 1] if len(points) == 3 else [0, 2, 1, 4, 3]
        geo = _symmetric_fold(lattice, np.ones(lattice.n_panels), points, swap, leg_forces=True) if fold else None
        eval_panels = np.arange(lattice.n_panels) if geo is None else geo[0]
        P = np.vstack([pk[eval_panels] for pk in points])
        tg = panel_targets(lattice, np.tile(eval_panels, len(points)), section_rows=False)
        data = {"pts": PointSet(dl, P, None, tg.group, tg.rc, dl.use_tg), "n_e": int(eval_panels.size),
                "eval": _tensor(eval_panels), "swap": swap, "folded": geo is not None}
        if geo is not None:
            left = geo[1]
            data["left"] = _tensor(left)
            data["left_mirror"] = _tensor(lattice.panel_mirror[left])
        dl._cache[key] = data
    return data


def _leave_out_joint_legs(dl: DeviceLattice, lattice, cs: CaseData, G: torch.Tensor, out: torch.Tensor,
                          lp: dict) -> None:
    """Apply the rule of the legs at the joints of two surfaces to the load velocities *out* [m/s], in place.

    The rule and its data are those of :mod:`ventorum.aero.joint_legs`. The
    part of the bound vortices and of the legs is a constant tensor per
    lattice. The part of the wake legs uses the wake direction of each case.
    *out* has the points of :func:`load_points`, shape (K, m, 3), in the axes
    of the solver, and *G* the circulations [m^2/s], shape (K, n_panels).
    """
    key = ("joint_legs", lp["folded"])
    data = dl._cache.get(key)
    if data is None:
        from ventorum.aero.joint_legs import joint_legs

        mt = dl.mach_transform
        legs = joint_legs(lattice, None if mt is None else mt.to_s)
        data = []
        position = np.full(dl.n_panels, -1)
        position[lp["eval"].cpu().numpy()] = np.arange(lp["n_e"])
        for k in range(0 if legs is None else len(legs.pairs)):
            sets, panels = np.divmod(legs.rows[k], dl.n_panels)
            used = np.flatnonzero(position[panels] >= 0)
            if not used.size:
                continue   # the mirror image of an evaluated edge
            half = legs.rows[k].size
            source = legs.panels[k]
            side = int(legs.pairs[k, 3])
            data.append({
                "rows": _tensor((1 + sets[used]) * lp["n_e"] + position[panels[used]]),
                "panels": source,
                "fixed": _f64(legs.tensors[k][used]),
                "points": _f64(legs.points[k][np.concatenate([used, half + used])]),
                "start": _f64(legs.aft[side][source]),
                "rc2": _f64(np.asarray(legs.rc[source]) ** 2),
                "sign": 1.0 if side else -1.0,
            })
        dl._cache[key] = data
    if not data:
        return
    from ventorum.sensitivity.reference import ray_vel

    n_c = lattice.n_chord
    for pair in data:
        m = pair["fixed"].shape[0]
        for k0, k1 in _chunks(G.shape[0], 2 * m * n_c * 8 * 64):
            n = k1 - k0
            g = G[k0:k1, pair["panels"]]
            v = torch.einsum("rjx,kj->krx", pair["fixed"], g)
            wake = ray_vel(pair["points"], pair["start"].repeat(n, 1), cs.D[k0:k1].repeat_interleave(n_c, dim=0),
                           pair["rc2"].repeat(n)).reshape(2 * m, n, n_c, 3)
            v += pair["sign"] * torch.einsum("rkjx,kj->krx", wake[:m] - wake[m:], g)
            out[k0:k1, pair["rows"]] -= v


# Largest cached tensor of the fixed legs at the load points [bytes] (float64).
FIXED_POINTS_BYTES = 768 * 1024 ** 2


def _wake_groups(dl: DeviceLattice, lattice) -> dict:
    """Return the wake groups of the panels: one per strip and core radius (the panels that share their wake legs)."""
    data = dl._cache.get("wake_groups")
    if data is None:
        key = np.stack([lattice.panel_strip.astype(float), np.asarray(lattice.rc, dtype=float)], axis=1)
        uniq, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        data = {"rep": _i32(first), "inverse": _tensor(inverse.ravel().astype(np.int64)),
                "n": int(uniq.shape[0])}
        dl._cache["wake_groups"] = data
    return data


def _fixed_points(dl: DeviceLattice, lattice, lp: dict, fold: bool) -> torch.Tensor | None:
    """Return the cached fixed-leg velocity matrix (m * 3, n_cols) at the load points, or None if it is too large.

    The columns are the panels, or with *fold* the right panels with their
    mirror panels added (the circulation of a symmetric case is the same on
    both). Computed once per lattice (the GPU kernel cache of the loads).
    """
    key = ("fixed_points", fold)
    if key in dl._cache:
        return dl._cache[key]
    pts = lp["pts"]
    n_p = lattice.n_panels
    if fold:
        right = lp["eval"].cpu().numpy()
        cols = np.stack([right, lattice.panel_mirror[right]], axis=1)
    else:
        cols = np.arange(n_p)[:, None]
    n_cols = cols.shape[0]
    if pts.m * 3 * n_cols * 8 > FIXED_POINTS_BYTES:
        dl._cache[key] = None
        return None
    out = torch.empty((pts.m, 3, n_cols), dtype=_F64, device=_dev())
    cs = CaseData(dl, torch.zeros((1, 3), dtype=_F64, device=_dev()), [None])
    launch(dl.k.fixed_points, (pts.m, n_cols), [dl.sources, pts.struct, cs.struct(pts), view(_i32(cols), wp.int32),
                                                view(out, wp.float64)])
    T = out.reshape(pts.m * 3, n_cols)
    dl._cache[key] = (T, _tensor(cols[:, 0]))
    return dl._cache[key]


def vlm_load_velocities(dl: DeviceLattice, lattice, cs: CaseData, G: torch.Tensor, fold: bool) -> list:
    """Return the induced velocity (K, n_panels, 3) [m/s] at the force points and at the two leg mid-points.

    Three parts, the same sum as :func:`ventorum.aero.vortex.induced_velocity`:

    * the bound vortices and chordwise legs: a product of the cached
      fixed-leg matrix (:func:`_fixed_points`) with the circulation, in
      float64;
    * the wake legs: per wake group (:func:`_wake_groups`) with the summed
      circulation of its panels;
    * the ground images (bound vortices and chordwise legs) per panel.

    Without the cache (too large), one kernel computes all parts per panel.
    The legs at the joints of two surfaces act on each other as one vortex
    (:func:`_leave_out_joint_legs`).
    """
    k = dl.k
    ki = influence_kernels(k, cs)
    view = _argument_view(k)
    lp = load_points(dl, lattice, fold)
    pts = lp["pts"]
    K = G.shape[0]
    out = torch.empty((K, pts.m, 3), dtype=_F64, device=_dev())
    if step_backend("induced", dl.precision, dl) == "tenuon":
        from ventorum.gpu import kernels_tenuon

        out = kernels_tenuon.load_velocities(dl, cs, G, lp)
    else:
        fixed = _fixed_points(dl, lattice, lp, lp["folded"])
        elem = 8 if dl.T == torch.float64 else 4
        if fixed is not None:
            T, col0 = fixed
            out.copy_((T @ G[:, col0].T).T.reshape(K, pts.m, 3))
            wg = _wake_groups(dl, lattice)
            Gw = torch.zeros((K, wg["n"]), dtype=_F64, device=_dev())
            Gw.index_add_(1, wg["inverse"], G)
            for k0, k1 in _chunks(K, pts.m * elem * 64):
                sub = cs if (k0 == 0 and k1 == cs.K) else cs.subset(k0, k1)
                st = sub.struct(pts)
                o = out[k0:k1]
                launch(ki.induced_wakes, (k1 - k0, pts.m), [dl.sources, pts.struct, st, view(wg["rep"], wp.int32),
                                                            view(Gw[k0:k1].contiguous(), wp.float64), view(o, wp.vec3d)])
                if cs.n_img:
                    launch(k.induced_img_fixed, (k1 - k0, pts.m), [dl.sources, pts.struct, st,
                                                                  view(G[k0:k1].contiguous(), wp.float64),
                                                                  view(o, wp.vec3d)])
        else:
            for k0, k1 in _chunks(K, pts.m * elem * 64):
                sub = cs if (k0 == 0 and k1 == cs.K) else cs.subset(k0, k1)
                o = out[k0:k1]
                launch(ki.induced, (k1 - k0, pts.m), [dl.sources, pts.struct, sub.struct(pts),
                                                     view(G[k0:k1].contiguous(), wp.float64), view(o, wp.vec3d)])
    _leave_out_joint_legs(dl, lattice, cs, G, out, lp)
    n_e, n_p = lp["n_e"], lattice.n_panels
    sets = []
    for j in range(len(lp["swap"])):
        v = torch.empty((K, n_p, 3), dtype=_F64, device=_dev())
        v[:, lp["eval"]] = out[:, j * n_e:(j + 1) * n_e]
        sets.append(v)
    if lp["folded"]:
        mirror = _const("mirror")
        for j, sw in enumerate(lp["swap"]):
            sets[j][:, lp["left"]] = sets[sw][:, lp["left_mirror"]] * mirror
    if dl.mach_transform is not None:
        R_dev = _f64(dl.mach_transform.R)
        beta_val = dl.mach_transform.beta
        for j in range(len(sets)):
            sets[j][..., 0] /= beta_val
            sets[j] = sets[j] @ R_dev
    return sets


# --------------------------------------------------------------------------- Trefftz plane
def trefftz(dl: DeviceLattice, lattice, strip_gamma: torch.Tensor, WD: torch.Tensor, grounds: list,
            symmetric: bool = False, GK: torch.Tensor | None = None, GO: torch.Tensor | None = None) -> tuple:
    """Return the Trefftz-plane normal wash (K, n_strips) [m/s] and the projected strip lengths (K, n_strips) [m].

    The geometry is that of :func:`ventorum.aero.loads.trefftz_induced_drag_batch`:
    the trailing-edge points projected on the plane normal to the wake
    direction, the evaluation points at the span fraction of the control
    points, and the ground images of the trailing-edge points (one kernel,
    ``trefftz_prep``). With *symmetric* (all cases symmetric about the x-z
    plane, on a lattice that can fold), the normal wash is evaluated on the
    right strips only; a left strip gets the value of its mirror strip.
    *GK* and *GO* are the ground planes of the cases on the GPU (made from
    *grounds* when not given).
    """
    from ventorum.aero.loads import _trefftz_core_data

    k = dl.k
    view = _argument_view(k)
    K, n_s = strip_gamma.shape
    with_img = all(g is not None for g in grounds) and K > 0
    key = ("trefftz", with_img)
    tc = dl._cache.get(key)
    if tc is None:
        rc2_arr, src_group, tg_group, tg_rc2, use_tg = _trefftz_core_data(lattice, with_img)
        tc = {
            "rc2": _f64(np.asarray(rc2_arr, dtype=float)).to(dl.T).contiguous(),
            "sgroup": _i32(src_group), "tgroup": _i32(tg_group),
            "trc2": _f64(np.asarray(tg_rc2, dtype=float)).to(dl.T).contiguous(),
            "use_tg": 1 if use_tg else 0,
            "eval_all": _i32(np.arange(n_s)),
        }
        right = np.flatnonzero(lattice.strip_is_right)
        left = np.flatnonzero(~lattice.strip_is_right)
        if right.size and lattice.can_fold_symmetry():
            pos = np.full(n_s, -1, dtype=np.int64)
            pos[right] = np.arange(right.size)
            index = pos.copy()
            index[left] = pos[lattice.strip_mirror[left]]
            tc["n_right"] = int(right.size)
            tc["eval_right"] = _i32(pos)
            tc["wn_index"] = _tensor(index)
            tc["tgroup_r"] = _i32(np.asarray(tg_group)[right])
            tc["trc2_r"] = _f64(np.asarray(tg_rc2, dtype=float)[right]).to(dl.T).contiguous()
        dl._cache[key] = tc
    lt = dl.lat
    half = symmetric and "eval_right" in tc
    m = tc["n_right"] if half else n_s
    if with_img and GK is None:
        GK = _f64(np.array([g.normal for g in grounds]).reshape(K, 3))
        GO = _f64(np.array([g.offset for g in grounds]).reshape(K))
    if GK is None:
        GK, GO = _const("gk1"), _const("go1")
    if step_backend("trefftz", dl.precision, dl) == "tenuon":
        from ventorum.gpu import kernels_tenuon

        return kernels_tenuon.trefftz_wash(dl, lattice, tc, strip_gamma, WD, GK, GO, with_img, half)
    nv = (4 if with_img else 2) * n_s
    dev = _dev()
    f32 = torch.float32
    pre = dl.T != _F64
    Q = torch.empty((K, m, 3), dtype=_F64, device=dev)
    QN = torch.empty((K, m, 3), dtype=dl.T, device=dev)
    seg_len = torch.empty((K, n_s), dtype=_F64, device=dev)
    PV = torch.empty((K, nv, 3), dtype=_F64, device=dev)
    GV = torch.empty((K, nv), dtype=_F64, device=dev)
    Dn = torch.empty((K, 3), dtype=dl.T, device=dev)
    if pre:
        Qh, Ql = (torch.empty((K, m, 3), dtype=f32, device=dev) for _ in range(2))
        PVh, PVl = (torch.empty((K, nv, 3), dtype=f32, device=dev) for _ in range(2))
    else:
        Qh = Ql = PVh = PVl = _const("z2v")
    # Both kernels use the same arrays. Keep their views for both launches.
    q, qh, ql, qn = view(Q, wp.vec3d), view(Qh, wp.vec3f), view(Ql, wp.vec3f), view(QN, k.vec)
    pv, pvh, pvl = view(PV, wp.vec3d), view(PVh, wp.vec3f), view(PVl, wp.vec3f)
    gv, dn = view(GV, wp.float64), view(Dn, k.vec)
    launch(k.trefftz_prep, (K, n_s), [
        view(WD.contiguous(), wp.vec3d), cview(lt, "wake_left", wp.vec3d), cview(lt, "wake_right", wp.vec3d),
        cview(lt, "cp_frac", wp.float64), view(GK, wp.vec3d), view(GO, wp.float64), 1 if with_img else 0,
        view(strip_gamma.contiguous(), wp.float64), cview(tc, "eval_right" if half else "eval_all", wp.int32),
        q, qh, ql, qn, view(seg_len, wp.float64), pv, pvh, pvl, gv, dn])
    tgroup, trc2 = ("tgroup_r", "trc2_r") if half else ("tgroup", "trc2")
    out = torch.empty((K, m), dtype=_F64, device=dev)
    launch(k.trefftz, (K, m), [qh, ql, q, qn, pvh, pvl, pv, gv, dn,
                               cview(tc, "rc2", k.T), cview(tc, "sgroup", wp.int32), cview(tc, tgroup, wp.int32),
                               cview(tc, trc2, k.T), tc["use_tg"], view(out, wp.float64)])
    if half:
        out = out[:, tc["wn_index"]]
    return out, seg_len


# --------------------------------------------------------------------------- section polars
def check_polars(dl: DeviceLattice, lattice) -> tuple:
    """Raise TypeError if an airfoil of *lattice* is not supported by the GPU pipelines (linear or tabulated).

    This is the first call of a solve. It reads the airfoils once, and the
    token of their values goes to the polar tables of *dl*. The next solve
    reads the airfoils again, so a change of an airfoil between two solves
    reaches the polar tables.

    Returns
    -------
    tuple
        ``(airfoils, token)``: the list ``lattice.airfoils`` that was read
        and its token (the result of :func:`_airfoil_token`). The caller
        keeps it for the solve and gives it as *polar_token* to
        :func:`loads`, which then does not read the airfoils again. Nothing
        else keeps it: it ends with the solve, also when the solve aborts.
    """
    airfoils = lattice.airfoils
    token = _airfoil_token(airfoils)
    polar_struct(dl, airfoils, role="all", token=token)
    return airfoils, token


# --------------------------------------------------------------------------- loads
def _drag_points(dl: DeviceLattice, lattice, half: bool) -> dict:
    """Return the section points of the profile drag and their lifting line on the GPU.

    The lifting line and the points are those of
    :func:`ventorum.aero.drag_speed.drag_speed`. With *half* only the strips
    of the right half are evaluated, and a left strip gets the value of its
    mirror strip. A vortex lattice keeps them in the cache of its device
    lattice: they hold a second device lattice, whose Warp views are made
    once. A lifting line has its own device lattice, and only the small point
    set is made for each call, so the device caches of its solves stay those
    of the records (:mod:`ventorum.utils.gpu_peak_records`).
    """
    key = ("drag_points", half)
    data = dl._cache.get(key)
    if data is None:
        line = section_lattice(lattice)
        dl_line = dl if line is lattice else DeviceLattice(line, dl.precision)
        umap = make_unknown_map(line, half)
        up = umap.unknown_panels
        points, aft, own = section_points(line)
        tg = panel_targets(line, up, section_rows=False)
        strips = np.asarray(line.panel_strip, dtype=np.int64)
        data = {
            "dl": dl_line, "line": line, "pts": PointSet(dl_line, points[up], None, tg.group, tg.rc, dl_line.use_tg),
            "strip": _tensor(strips), "up": _tensor(np.asarray(up, dtype=np.int64)), "strip_np": strips[up],
            "column": _tensor(np.asarray(umap.panel_column, dtype=np.int64)), "aft": _f64(aft[up]),
            "own": None if own is None else _f64(own[up]),
            "chord_dir": _f64(line.chord_dir[strips[up]]), "normal": _f64(line.normal[strips[up]]),
        }
        if line is not lattice:
            dl._cache[key] = data
    return data


def drag_pressure(dl: DeviceLattice, lattice, G: torch.Tensor, V: torch.Tensor, Dfs: torch.Tensor,
                  rho: torch.Tensor, WD: torch.Tensor, grounds: list, GK: torch.Tensor | None = None,
                  GO: torch.Tensor | None = None, omega: torch.Tensor | None = None, ref_point=None,
                  body_flow=None, symmetric: bool = False) -> torch.Tensor:
    """Return the dynamic pressure ``1/2 rho |W|^2`` [Pa] of the profile drag of each strip, shape (K, n_strips).

    It is that of :func:`ventorum.aero.drag_speed.drag_speed`: the velocity
    that the horseshoes of the section lifting line induce at its section
    points (the induced-velocity kernel of the loads), without the own term
    and the image of a ground polar, plus the onset. Without a profile drag
    coefficient on any strip the result is zero. *G* is the panel circulation
    (K, n_panels) [m^2/s]; *V* [m/s], *rho* [kg/m^3], *Dfs*, *WD*, *omega*
    [rad/s] and *ref_point* [m] are those of :func:`loads`. The vortex lattice
    calls it before it computes the load velocities, so that its device
    memory is not at its peak.
    """
    K, n_s, n_c = G.shape[0], lattice.n_strips, lattice.n_chord
    if all(type(af) is LinearAirfoil and af.Cd0 == 0.0 for af in lattice.airfoils):
        return torch.zeros((K, n_s), dtype=_F64, device=_dev())
    strip_gamma = G.reshape(K, n_s, n_c).sum(dim=2) if n_c > 1 else G
    data = _drag_points(dl, lattice, bool(symmetric and lattice.can_fold_symmetry()))
    dl_line, pts, strips, up = data["dl"], data["pts"], data["strip"], data["up"]
    k = dl_line.k
    cs = CaseData(dl_line, WD, grounds, GK=GK, GO=GO)
    g = strip_gamma.to(_F64)[:, strips].contiguous()
    v = torch.empty((K, pts.m, 3), dtype=_F64, device=_dev())
    if step_backend("induced", dl_line.precision, dl_line) == "tenuon":
        from ventorum.gpu import kernels_tenuon

        v = kernels_tenuon.load_velocities(dl_line, cs, g, data)
    else:
        ki = influence_kernels(k, cs)
        view = _argument_view(k)
        elem = 8 if dl_line.T == torch.float64 else 4
        for k0, k1 in _chunks(K, pts.m * elem * 64):
            sub = cs if (k0 == 0 and k1 == cs.K) else cs.subset(k0, k1)
            launch(ki.induced, (k1 - k0, pts.m), [dl_line.sources, pts.struct, sub.struct(pts),
                                                 view(g[k0:k1].contiguous(), wp.float64), view(v[k0:k1], wp.vec3d)])
    if data["own"] is not None:
        v = v + data["own"] * g[:, up, None]
    # The airfoils of this call: a viscous coupling gives each case its own polars.
    images = _polar_images(data, cs, data["line"], lattice.airfoils)
    if images is not None:
        v = v - images * g[:, up, None]
    aft = data["aft"]
    onset = V[:, None, None] * Dfs[:, None, :]
    if omega is not None:
        rp = _f64(np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float))
        onset = onset - torch.linalg.cross(omega[:, None, :], (aft - rp)[None])
    if body_flow is not None and body_flow.model.tail.any():
        onset = onset + body_flow.wash(aft, data["strip_np"])
    speed = torch.linalg.vector_norm(onset + v, dim=-1)
    out = torch.empty((K, n_s), dtype=_F64, device=_dev())
    out[:, strips] = speed[:, data["column"]]
    return 0.5 * rho[:, None] * out * out


def _line_angle(dl: DeviceLattice, U: torch.Tensor, speed: torch.Tensor, G: torch.Tensor,
                pg_beta: float) -> torch.Tensor:
    """Return the section angle [rad] of each strip of the linear lifting line, shape (K, n_strips).

    The angle is that of the section relation of the solver, as in the CPU
    loads: ``alpha_L0 + 2 G / (a0 c |U_s|)`` with the onset ``U_s`` in the
    section plane (:mod:`ventorum.aero.section_speed`). *U* [m/s] is the onset
    and *speed* its length, for each strip (body rates) or with one strip
    (K, 1). The Warp kernels give the bits of the PyTorch operations with one
    launch; the kernel of the loads has the case of the free stream.
    """
    lt, k = dl.lat, dl.k
    if getattr(k, "backend", "warp") == "torch":
        slope = lt["a0"] * section_speed_ratio(U, lt["chord_dir"], lt["dl"], torch)
        return lt["alpha_L0"] + 2.0 * G / (speed * lt["chord"]) / (slope.clamp_min(1e-9) / pg_beta)
    alpha = torch.empty(G.shape, dtype=_F64, device=G.device)
    view, v3, f64 = _argument_view(k), wp.vec3d, wp.float64
    launch(k.llt_angle, tuple(G.shape), [
        view(U.contiguous(), v3), view(speed.contiguous(), f64), view(G.contiguous(), f64), cview(lt, "dl", v3),
        cview(lt, "chord_dir", v3), cview(lt, "a0", f64), cview(lt, "alpha_L0", f64), cview(lt, "chord", f64),
        float(pg_beta), view(alpha, f64)])
    return alpha


def _near_field_forces(lattice, G: torch.Tensor, GL: torch.Tensor, v_points: list[torch.Tensor], Dfs: torch.Tensor,
                       V: torch.Tensor, rho: torch.Tensor, omega: torch.Tensor | None, rp: np.ndarray,
                       body_flow, geo: dict) -> dict:
    """Return the forces [N] of the near-field check of the trust score, shape (K, n_strips, 3) each.

    These are the forces that :func:`ventorum.aero.loads.compute_loads_batch`
    gives to :func:`ventorum.aero.loads.near_field_shares`: the force of the
    circulation at the onset velocity, and the induced force of the legs on
    the mixed edges. *v_points* are the induced velocities without a body
    wash, *GL* the circulations of the leg segments and *body_flow* the body
    model when it washes the lattice, else None.
    """
    from ventorum.aero.loads import mixed_edge_leg_rows

    n_p = lattice.n_panels
    K = G.shape[0]
    onset = (V[:, None, None] * Dfs[:, None, :]).expand(K, n_p, 3)
    if omega is not None:
        arm = _f64(lattice.force_points - rp)[None].expand(K, n_p, 3)
        onset = onset - torch.linalg.cross(omega[:, None, :].expand(K, n_p, 3), arm, dim=-1)
    if body_flow is not None:
        onset = onset + body_flow.wash(lattice.force_points, lattice.panel_strip)
    span = _f64((lattice.wake_right - lattice.wake_left)[lattice.panel_strip])[None].expand(K, n_p, 3)
    g = G.to(_F64)
    n_s, n_c = lattice.n_strips, lattice.n_chord
    circulation = rho[:, None, None] * g[:, :, None] * torch.linalg.cross(onset, span, dim=-1)
    out = {"circulation_force": circulation.reshape(K, n_s, n_c, 3).sum(dim=2)}
    rows = mixed_edge_leg_rows(lattice)
    if rows.size:
        force = torch.zeros((K, n_s, 3), dtype=_F64, device=_dev())
        for k, c in enumerate("abcd"[:geo["n_sets"]]):
            panels = torch.as_tensor(rows[rows // n_p == k] % n_p, dtype=torch.int64, device=_dev())
            if not panels.numel():
                continue
            normal = geo["nleg" + c][panels]
            v = v_points[1 + k][:, panels]
            v = v - (v * normal).sum(dim=-1, keepdim=True) * normal
            legs = geo["leg" + c][panels][None].expand_as(v)
            force.index_add_(1, panels // n_c, GL.to(_F64)[:, panels, None] * torch.linalg.cross(v, legs, dim=-1))
        out["mixed_edge_force"] = rho[:, None, None] * force
    return out


def loads(dl: DeviceLattice, lattice, G: torch.Tensor, v_points: list[torch.Tensor], Dfs: torch.Tensor,
          V: torch.Tensor, rho: torch.Tensor, alpha: torch.Tensor, WD: torch.Tensor, grounds: list,
          S_ref: float, b_ref: float, c_ref: float, ref_point, alpha_eff: torch.Tensor | None,
          use_leg: bool, extra: dict | None = None, symmetric: bool = False, GK: torch.Tensor | None = None,
          GO: torch.Tensor | None = None, omega: torch.Tensor | None = None, pg_beta: float = 1.0,
          body_flow=None, polar_token: tuple | None = None, q_drag: torch.Tensor | None = None) -> dict:
    """Return all loads of the batch as host arrays (the equations of :func:`ventorum.aero.loads.compute_loads_batch`).

    Two kernels compute them: one per strip (forces, moments, section
    values, profile drag and section moment, Trefftz-plane drag) and one per
    case (the sums and the coefficients, and the statistics of the trust
    score). One transfer brings everything to the host.

    Parameters
    ----------
    G : (K, n_panels) tensor
        Circulation of every panel [m^2/s].
    v_points : list of (K, n_panels, 3) tensors
        Induced velocity [m/s] at the force points (and at the two leg
        mid-points with leg forces).
    Dfs, V, rho, alpha : tensors
        Free-stream direction (K, 3), speed [m/s], density [kg/m^3] and
        angle of attack [rad] of each case.
    WD : (K, 3) tensor
        Wake direction of each case.
    alpha_eff : (K, n_strips) tensor or None
        Effective section angle from the solver [rad]. None gives the angle
        of the strip lift. On a lifting line it uses the onset speed in the
        section plane (:func:`ventorum.aero.section_speed.section_speed_ratio`).
    use_leg : bool
        Forces on the chordwise legs (vortex lattice).
    extra : dict of (K, ...) tensors, optional
        More arrays to bring to the host in the same transfer.
    symmetric : bool
        All cases are symmetric about the x-z plane (see :func:`trefftz`).
    GK, GO : tensors, optional
        Ground planes of the cases on the GPU (see :func:`batch_data`).
    omega : (K, 3) tensor or None
        Angular velocity of each case in geometry axes [rad/s], or None for a
        batch without body rates (the host flag ``has_rates`` of
        :func:`batch_data` decides; no device sync here).
    pg_beta : float
        Prandtl-Glauert factor ``sqrt(1 - M^2)`` [-] of the batch (all cases
        of a GPU group have the same Mach number), 1.0 without a Mach number.
        The section slope is ``a0 / pg_beta`` and the ``Cm0`` of a linear
        airfoil scales by ``1 / pg_beta``, as in the CPU loads.
    body_flow : BodyFlow or None
        Body loads and tail wash [m/s] for the group.
    polar_token : tuple or None
        The result of :func:`check_polars` of this solve. When it is for
        ``lattice.airfoils`` (the same list object), the airfoils are not
        read again. Without it, or for another list, they are read here.
    q_drag : (K, n_strips) tensor or None
        The dynamic pressure [Pa] of the profile drag (:func:`drag_pressure`).
        None computes it here.

    Returns
    -------
    dict
        Host arrays: ``totals`` (K, 12), ``F_total`` and ``M`` (K, 3),
        ``span`` (K, 8, n_strips), ``strip_force`` (K, n_strips, 3),
        ``w_n`` (K, n_strips), ``stats`` (K, 4) (finite, the maximum of abs(Cl),
        the maximum of abs(alpha_eff) [deg], the longest run of sign changes
        of the circulation step), and the arrays of *extra* (2-D, (K, -1)).
    """
    k = dl.k
    view = _argument_view(k)
    lt = dl.lat
    K = G.shape[0]
    n_s, n_c = lattice.n_strips, lattice.n_chord
    dev = _dev()
    geo = dl._cache.get("loads_geo")
    if geo is None:
        from ventorum.aero.loads import leg_force_rules, leg_segments

        n_p = lattice.n_panels
        leg_n, leg_s, _ = leg_force_rules(lattice)
        start, end = leg_segments(lattice)
        # A kink leg carries no force: its vector is zero (see leg_force_rules).
        leg_v = (end - start) * leg_s[:, None]
        leg_mid = 0.5 * (start + end)
        geo = {
            "surf0": _i32([sf.strips.start for sf in lattice.surfaces]),
            "surf1": _i32([sf.strips.stop for sf in lattice.surfaces]),
            # Steps near a control edge (no sign in the saw-tooth measure).
            "edge": _i32(np.zeros(n_s, dtype=np.int32) if getattr(lattice, "control_edge_step", None) is None
                         else lattice.control_edge_step.astype(np.int32)),
            "n_sets": start.shape[0] // n_p,
        }
        for j, c in enumerate("abcd"[:geo["n_sets"]]):
            rows = slice(j * n_p, (j + 1) * n_p)
            geo["leg" + c] = _f64(leg_v[rows])
            geo["nleg" + c] = _f64(leg_n[rows])
            geo["lmid" + c] = _f64(leg_mid[rows])
        # The strip couples of the section polars (ventorum.aero.section_couple): the span axis
        # and 1 - cos of the mid-chord sweep.
        couple = couple_geometry(lattice)
        geo["couple_e"] = _f64(np.array(couple.axis))
        geo["couple_kc"] = _f64(1.0 - couple.cos_mid)
        dl._cache["loads_geo"] = geo
    airfoils = lattice.airfoils
    solve_token = polar_token[1] if polar_token is not None and polar_token[0] is airfoils else None
    airfoil_token = solve_token
    geometric = lattice.geometric_camber
    # The flap term of the couple, without the strips on a mean line.
    key = ("couple_kf", None if geometric is None else geometric.tobytes())
    if key not in geo:
        couple = couple_geometry(lattice)
        flap = (couple.cos_hinge - couple.cos_mid) * couple.flap_cm
        geo[key] = _f64(flap if geometric is None else np.where(geometric, 0.0, flap))
    if geometric is not None and np.any(geometric):
        # CPU loads exclude the polar moment on the mean surface. Keep the
        # solve polars and any fallback strip that shares a polar unchanged.
        token, refs = _airfoil_token(airfoils) if solve_token is None else solve_token
        key = (token, geometric.tobytes())
        hit = dl._cache.get("camber_load_airfoils")
        if hit is None or hit[0] != key:
            copies = {}
            masked = []
            for af, on_mean_line in zip(airfoils, geometric):
                if on_mean_line:
                    if id(af) not in copies:
                        copy = af.clone()
                        if isinstance(copy, LinearAirfoil):
                            copy.Cm0 = 0.0
                        else:
                            copy.Cm_data = None
                        copies[id(af)] = copy
                    af = copies[id(af)]
                masked.append(af)
            # The masked list is made here and changes only with the key, so
            # its token is made once with it.
            hit = (key, refs, masked, _airfoil_token(masked))
            dl._cache["camber_load_airfoils"] = hit
        airfoils = hit[2]
        airfoil_token = hit[3]
    pol, _ = polar_struct(dl, airfoils, role="camber_loads" if airfoils is not lattice.airfoils else "all",
                          token=airfoil_token)
    rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
    strip_gamma = G.reshape(K, n_s, n_c).sum(dim=2) if n_c > 1 else G
    w_n, seg_len = trefftz(dl, lattice, strip_gamma, WD, grounds, symmetric=symmetric, GK=GK, GO=GO)
    washed = body_flow is not None and body_flow.model.tail.any()
    induced = v_points  # the induced velocities, before a body wash [m/s]
    if q_drag is None:
        q_drag = drag_pressure(dl, lattice, G, V, Dfs, rho, WD, grounds, GK, GO, omega, ref_point, body_flow,
                               symmetric)
    if washed:
        from ventorum.aero.loads import leg_segments

        mid_wash = body_flow.wash(lattice.force_points, lattice.panel_strip)
        v_points = [v_points[0] + mid_wash, *v_points[1:]]
        if use_leg:
            start, end = leg_segments(lattice)
            strips = np.tile(lattice.panel_strip, geo["n_sets"])
            legs = body_flow.wash(0.5 * (start + end), strips)
            for j, wash in enumerate(legs.split(lattice.n_panels, dim=1), start=1):
                v_points[j] = v_points[j] + wash
        qc_wash = body_flow.wash(lattice.qc_mid)
        p34 = lattice.qc_mid + 0.5 * lattice.chord[:, None] * lattice.chord_dir
        aft_wash = body_flow.wash(p34)
        omega = body_flow.omega
        onset = (V[:, None, None] * Dfs[:, None, :]
                 - torch.linalg.cross(omega[:, None, :], (lt["qc_mid"] - _f64(rp))[None]) + qc_wash)
        extra = {**(extra or {}), "body_speed": torch.linalg.vector_norm(onset, dim=-1)}
    v3 = wp.vec3d
    vm = v_points[0].contiguous()
    vla = v_points[1].contiguous() if use_leg else vm
    vlb = v_points[2].contiguous() if use_leg else vm
    # Aft segments of the legs with hinge nodes (four leg sets); without them
    # the kernels get the forward-leg arrays and do not read them.
    use_aft = 1 if (use_leg and geo["n_sets"] == 4) else 0
    vlc = v_points[3].contiguous() if use_aft else vla
    vld = v_points[4].contiguous() if use_aft else vlb
    c_aft, d_aft = ("c", "d") if use_aft else ("a", "b")
    aft_args = [use_aft, view(vlc, v3), view(vld, v3),
                cview(geo, "leg" + c_aft, v3), cview(geo, "leg" + d_aft, v3),
                cview(geo, "nleg" + c_aft, v3), cview(geo, "nleg" + d_aft, v3),
                cview(geo, "lmid" + c_aft, v3), cview(geo, "lmid" + d_aft, v3)]
    GL = G
    if dl.leg_next is not None:
        # Circulation of the own leg segments: the sum over the panels
        # before them on their chain (ventorum.aero.loads.leg_strength).
        from ventorum.aero.vortex import chain_position

        pos = chain_position(dl.leg_next)
        GL = G.clone()
        for t in range(1, int(pos.max()) + 1):
            j = torch.as_tensor(np.flatnonzero(pos == t), device=dev)
            GL[:, j] = G[:, j] + GL[:, j - 1]
    aft_args.append(view(GL.contiguous(), wp.float64))
    aft_args.append(view(q_drag.contiguous(), wp.float64))
    if use_leg:
        extra = {**(extra or {}), **_near_field_forces(lattice, G, GL, induced, Dfs, V, rho, omega, rp,
                                                      body_flow if washed else None, geo)}
    line = lattice.collocation == "llt"
    # 0: the kernel finds the angle of a lattice strip. 1 and 2: given angles
    # of a lattice and of a lifting line (another chord axis of alpha_i). 3: the
    # kernel finds the angle of the linear lifting line in the free stream.
    has_ae = 0 if alpha_eff is None else (2 if line else 1)
    if line and alpha_eff is None:
        # The angle of the linear lifting line, as in the CPU loads.
        if omega is None and getattr(k, "backend", "warp") != "torch":
            has_ae = 3
        else:
            U_qc, speed = V[:, None, None] * Dfs[:, None, :], V[:, None]
            if omega is not None:
                U_qc = U_qc - torch.linalg.cross(omega[:, None, :], (lt["qc_mid"] - _f64(rp))[None])
                if washed:
                    U_qc = U_qc + qc_wash
                speed = torch.linalg.vector_norm(U_qc, dim=-1)
            alpha_eff = _line_angle(dl, U_qc, speed, strip_gamma, pg_beta)
            has_ae = 2
    ae = alpha_eff.contiguous() if alpha_eff is not None else w_n
    span = torch.empty((K, 8, n_s), dtype=_F64, device=dev)
    sforce = torch.empty((K, n_s, 3), dtype=_F64, device=dev)
    part = torch.empty((K, n_s, 12), dtype=_F64, device=dev)
    w_D = view(Dfs.contiguous(), v3)
    w_V = view(V.contiguous(), wp.float64)
    w_rho = view(rho.contiguous(), wp.float64)
    w_span = view(span, wp.float64)
    w_part = view(part, wp.float64)
    couple_args = [cview(geo, "couple_e", v3), cview(geo, "couple_kc", wp.float64),
                   cview(geo, ("couple_kf", None if geometric is None else geometric.tobytes()), wp.float64)]
    has_rates = omega is not None
    if has_rates:
        wash_args = [int(washed), view(qc_wash if washed else vm, v3), view(aft_wash if washed else vm, v3)]
        launch(k.loads_strip_rates, (K, n_s), [
            view(G.contiguous(), wp.float64), view(vm, v3), view(vla, v3), view(vlb, v3), 1 if use_leg else 0,
            w_D, w_V, w_rho, view(omega.contiguous(), wp.vec3d), vec3(k, rp),
            cview(lt, "l_vec", v3), cview(lt, "mid", v3), cview(geo, "lega", v3), cview(geo, "legb", v3),
            cview(geo, "nlega", v3), cview(geo, "nlegb", v3),
            cview(geo, "lmida", v3), cview(geo, "lmidb", v3), int(n_c),
            cview(lt, "chord", wp.float64), cview(lt, "width", wp.float64), cview(lt, "normal", v3),
            cview(lt, "chord_dir", v3), cview(lt, "dl", v3), cview(lt, "qc_mid", v3), cview(lt, "a0", wp.float64),
            cview(lt, "alpha_L0", wp.float64), view(ae, wp.float64), has_ae, pol, float(pg_beta),
            view(w_n.contiguous(), wp.float64), view(seg_len.contiguous(), wp.float64),
            w_span, view(sforce, v3), w_part] + aft_args + wash_args + couple_args)
    else:
        launch(k.loads_strip, (K, n_s), [
            view(G.contiguous(), wp.float64), view(vm, v3), view(vla, v3), view(vlb, v3), 1 if use_leg else 0,
            w_D, w_V, w_rho, vec3(k, rp),
            cview(lt, "l_vec", v3), cview(lt, "mid", v3), cview(geo, "lega", v3), cview(geo, "legb", v3),
            cview(geo, "nlega", v3), cview(geo, "nlegb", v3),
            cview(geo, "lmida", v3), cview(geo, "lmidb", v3), int(n_c),
            cview(lt, "chord", wp.float64), cview(lt, "width", wp.float64), cview(lt, "normal", v3),
            cview(lt, "chord_dir", v3), cview(lt, "dl", v3), cview(lt, "qc_mid", v3), cview(lt, "a0", wp.float64),
            cview(lt, "alpha_L0", wp.float64), view(ae, wp.float64), has_ae, pol, float(pg_beta),
            view(w_n.contiguous(), wp.float64), view(seg_len.contiguous(), wp.float64),
            w_span, view(sforce, v3), w_part] + aft_args + couple_args)
    tot = torch.empty((K, 22), dtype=_F64, device=dev)
    launch(k.loads_totals, (K,), [w_part, w_D, w_V, w_rho, view(alpha.contiguous(), wp.float64), float(S_ref),
                                  float(b_ref), float(c_ref), w_span, cview(geo, "surf0", wp.int32),
                                  cview(geo, "surf1", wp.int32), cview(geo, "edge", wp.int32),
                                  view(tot, wp.float64)])
    if body_flow is not None:
        # Add the Munk loads after the surface efficiency and drag calculation.
        force, moment = body_flow.loads(rho)
        lift = torch.stack((-torch.sin(alpha), torch.zeros_like(alpha), torch.cos(alpha)), dim=1)
        side = torch.linalg.cross(lift, Dfs)
        scale = (0.5 * rho * V.square() * S_ref)[:, None]
        coefficients = torch.stack(((force * lift[:, None]).sum(-1) / scale,
                                    (force * side[:, None]).sum(-1) / scale,
                                    -moment[..., 0] / (scale * b_ref),
                                    moment[..., 1] / (scale * c_ref),
                                    -moment[..., 2] / (scale * b_ref)), dim=-1)
        tot[:, [0, 8, 5, 6, 7]] += coefficients.sum(1)
        tot[:, 12:15] += force.sum(1)
        tot[:, 15:18] += moment.sum(1)
        # The load of the bodies in the field of the surfaces. For a wing that
        # crosses the body it is a pitching moment only.
        induced, pitch = body_flow.induced_loads(G, rho, lift)
        tot[:, 6] += (pitch / (scale * c_ref)).sum(1)
        tot[:, 16] += pitch.sum(1)
        if body_flow.has_force:
            tot[:, 0] += (induced / scale).sum(1)
            tot[:, 12:15] += induced.sum(1)[:, None] * lift
        extra = {**(extra or {}), "body_loads": torch.cat((force, moment, coefficients), dim=-1),
                 "body_induced_loads": torch.stack((induced, pitch), dim=-1)}
    parts = [tot, span.reshape(K, -1), sforce.reshape(K, -1), w_n]
    names = [("tot", 22), ("span", 8 * n_s), ("strip_force", 3 * n_s), ("w_n", n_s)]
    for name, t in (extra or {}).items():
        parts.append(t.reshape(K, -1).to(_F64))
        names.append((name, int(t.reshape(K, -1).shape[1])))
    host = torch.cat(parts, dim=1).cpu().numpy()
    o = 0
    out = {}
    for name, size in names:
        out[name] = host[:, o:o + size]
        o += size
    tot_h = out.pop("tot")
    out["totals"] = tot_h[:, :12]
    out["F_total"] = tot_h[:, 12:15]
    out["M"] = tot_h[:, 15:18]
    out["stats"] = tot_h[:, 18:22]
    out["span"] = out["span"].reshape(K, 8, n_s)
    out["strip_force"] = out["strip_force"].reshape(K, n_s, 3)
    for name in ("circulation_force", "mixed_edge_force"):
        if name in out:
            out[name] = out[name].reshape(K, n_s, 3)
    return out
