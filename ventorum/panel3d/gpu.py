# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU solve path of the 3D source-doublet panel method.

This module runs the dense linear algebra of :mod:`ventorum.panel3d.solver`
on a GPU of PyTorch (CUDA or ROCm). The influence matrices come from the
kernels of the backend that :func:`ventorum.gpu.kernel_backend` selects for
the ``"panel3d"`` family: the NVIDIA Warp kernels of
:mod:`ventorum.panel3d.kernels_warp` (one thread per target-panel pair) or
the PyTorch kernels of :mod:`ventorum.panel3d.kernels_torch` (blocks of
target rows).
The factorization uses ``torch.linalg.lu_factor`` on the device, or Tenuon
``DenseLU`` after a manual selection of the Tenuon kernel backend (a tuned
Tenuon choice does not switch the 3D panel method; float64 matrices of
256 rows or more use the mixed-precision mode: a float32 factor refined in
float64). Each
``lu_solve`` call solves all unit onset columns together. In float32,
the solver reuses the factors for one correction with a float64 residual.
The influence matrices are assembled in float64 (the on-plane self terms
need float64 coordinates); the factorization, the solve and the array
post-processing run in the requested dtype. The solver assembles only the
systems that it factorizes: the pair kernels give the parity matrix
``C_a + sign * C_b`` of a panel set and its mirror (or image) in one pass,
rounded to the solve dtype block by block, and the source right-hand
sides ``(B_a + sign * B_b) @ sigma`` in float64 without the source matrix. Array work of the
post-processing (superposition of the unit solutions, surface velocity
and pressure coefficient) runs on the device with PyTorch. Results
return to the host as numpy arrays. Warp and PyTorch are imported lazily
inside the functions, so importing this module never loads them.

The precision follows the Ventorum device and precision selection (see
:mod:`ventorum.gpu`): ``dtype=None`` uses :func:`ventorum.gpu.get_precision`
(float32 on consumer GPUs is accepted, no forced float64). The dense matrix
must fit in the free device memory; otherwise the check raises
:class:`ventorum.gpu.memory.DeviceMemoryShort`, and the solve falls back to
the CPU with one warning (the owner decided that a case that needs more
memory than is available is not refused; see :mod:`ventorum.gpu.memory`).

Published sources
-----------------
* Hess, J. L. and Smith, A. M. O., 1967, Calculation of potential flow
  about arbitrary bodies, Progress in Aeronautical Sciences, Vol. 8,
  pp. 1-138.
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 10.4 and chapter 12.
* Newman, J. N., 1986, Distributions of sources and normal dipoles over a
  quadrilateral panel, Journal of Engineering Mathematics, Vol. 20,
  pp. 113-126.
* van Oosterom, A. and Strackee, J., 1983, The solid angle of a plane
  triangle, IEEE Transactions on Biomedical Engineering, Vol. 30,
  pp. 125-126.

Conventions
-----------
* Geometry axes: x aft [m], y right [m], z up [m].
* Doublet strengths in [m^2/s]. Source strengths in [m/s].
* Pressure coefficient [-].
"""

from __future__ import annotations

import numpy as np

from ventorum.gpu.memory import DeviceMemoryShort

__all__ = [
    "add_wake_influence",
    "check_device_memory",
    "doublet_pair_matrix_device",
    "doublet_pair_matvec_device",
    "doublet_potential_device",
    "evaluate_condition_on_device",
    "factorize_solve",
    "free_device_bytes",
    "influence_matrices_device",
    "lu_factor_device",
    "lu_solve_device",
    "pair_system_device",
    "required_bytes",
    "resolve_device",
    "resolve_dtype",
    "strip_sum",
]

#: Number of unit onset right-hand sides solved together (u, v, w, p, q, r).
N_ONSETS = 6


def _kernel_module():
    """Return (module, suffix) of the panel kernels of the selected backend.

    The suffix is ``"_warp"`` or ``"_torch"`` (the end of the function
    names of the module). Without a selected backend (no GPU) the Warp
    module is returned, as before the PyTorch kernels.
    """
    from ventorum import gpu

    selected = gpu.kernel_backend("panel3d")
    if selected == "torch":
        from ventorum.panel3d import kernels_torch as mod

        return mod, "_torch"
    if selected == "tenuon":
        from ventorum.panel3d import kernels_tenuon as mod

        return mod, "_tenuon"
    from ventorum.panel3d import kernels_warp as mod

    return mod, "_warp"


def _kernel(name: str):
    """Return the panel kernel function *name* (without the suffix) of the selected backend."""
    mod, suffix = _kernel_module()
    return getattr(mod, name + suffix)


def _precision_name(dtype) -> str:
    """Return 'float32' or 'float64' for a torch, numpy or string dtype."""
    if dtype is None:
        raise ValueError("A dtype is needed to name the precision.")
    try:
        import torch

        if isinstance(dtype, torch.dtype):
            if dtype == torch.float32:
                return "float32"
            if dtype == torch.float64:
                return "float64"
            raise ValueError(
                f"The gpu panel backend uses float32 or float64, not {dtype}."
            )
    except ImportError:
        pass
    key = str(dtype).strip().lower()
    if key in ("float32", "float64"):
        return key
    try:
        resolved = np.dtype(dtype)
    except TypeError:
        raise ValueError(
            f"The gpu panel backend uses float32 or float64, not {dtype!r}."
        ) from None
    if resolved == np.dtype(np.float32):
        return "float32"
    if resolved == np.dtype(np.float64):
        return "float64"
    raise ValueError(
        f"The gpu panel backend uses float32 or float64, not {dtype!r}."
    )


def required_bytes(
    n_panels: int,
    dtype,
    n_systems: int = 1,
    *,
    half: bool | None = None,
    ground: bool = False,
    body_cached: bool = False,
    assembly: str = "parts",
) -> int:
    """Return the device bytes that one configuration of the solver allocates.

    The estimate is the peak of the new allocations while the solver
    assembles and factorizes the systems of one configuration (free air,
    or one attitude and height in ground effect), without the optional
    kept float64 blocks (see below). Let ``N`` be the number
    of solved panels and ``s`` the bytes of the solve dtype (4 or 8).

    For both assemblies the PyTorch kernels also need one block of
    float64 work tensors. Count ``PAIR_VALUES`` per target and source
    panel up to ``WORK_BYTES``. A fused half mesh includes the mirror
    sources in the same block.

    With ``assembly="fused"`` (the assembly of
    :class:`ventorum.panel3d.solver.PanelSolver`) the pair kernels give
    only the systems that are factorized. The terms are:

    * the parity matrices of the body that the solver keeps for later
      configurations, ``n_systems N^2 s`` (only when they are not on the
      device yet, see *body_cached*);
    * the image parity matrix in ground effect, ``N^2 s``;
    * the system matrix that is factorized and its LU factors,
      ``2 N^2 s``, plus the LU factors that stay from the other systems
      of the configuration, ``(n_systems - 1) N^2 s``;
    * one float64 block of rows of the doublet pair kernel,
      ``min(BLOCK_BYTES, 8 N^2)``, when the solve dtype is float32;
    * the float64 partial sums of the source kernel,
      ``8 N 6 ceil(N / RHS_CHUNK)``, and the right-hand sides and
      solutions, ``2 N 6 s`` per system.

    Kept blocks: in a solve call of the solver the float32 Warp assembly
    can also keep float64 copies of the assembled blocks, ``8 N^2`` per
    matrix, for the float64 residual products (see
    :mod:`ventorum.panel3d.kernels_warp`). They are optional and not in
    this estimate, so the check never refuses a solve for them: the solver
    keeps them only in the
    device memory that is free beyond the estimate when it checks a
    configuration, at most ``MATRIX_CACHE_BYTES`` of that module, and
    drops them before a check that does not fit and at the end of the
    call. So the estimate and the kept blocks fit together in the memory
    that the check measured.

    With ``assembly="parts"`` (the default; separate source and doublet
    matrices B and C of the body, ``n_body`` of them: two for a full mesh
    and four for a half mesh with the mirror pair) the terms are:

    * the float64 assembly pair of one kernel launch, ``2 N^2 8`` (the
      on-plane self terms need float64 coordinates);
    * the kept body matrices, ``n_body N^2 s`` (only for the first
      configuration, see *body_cached*);
    * the ground image matrices in ground effect, ``n_body N^2 s``;
    * the two summed matrices of the self and mirror parts on a half mesh,
      ``2 N^2 s``;
    * the system matrix, the source matrix and the LU factors of the system
      that is factorized, ``3 N^2 s``, plus the LU factors that stay from
      the other systems of the configuration, ``(n_systems - 1) N^2 s``;
    * the right-hand sides and solutions, ``2 N 6 s`` per system.

    Parameters
    ----------
    n_panels : int
        Number of solved body panels [-].
    dtype
        Arithmetic of the factorization and solve (torch, numpy or string
        dtype).
    n_systems : int, default=1
        Number of dense systems of the configuration [-] (2 for the
        symmetric and antisymmetric half mesh systems).
    half : bool or None, optional
        True for a half mesh (mirror matrices). None takes
        ``n_systems == 2``.
    ground : bool, default=False
        True in ground effect (image matrices).
    body_cached : bool, default=False
        True when the body matrices are already on the device.
    assembly : str, default="parts"
        ``"fused"`` for the parity systems of the pair kernels, or
        ``"parts"`` for separate B and C matrices of the body.

    Returns
    -------
    int
        Required device memory in bytes.

    Raises
    ------
    ValueError
        If *assembly* is not ``"parts"`` or ``"fused"``.
    """
    if assembly not in ("parts", "fused"):
        raise ValueError(f"Unknown assembly {assembly!r}; use 'parts' or 'fused'.")
    n = int(n_panels)
    n_sys = int(n_systems)
    if n <= 0 or n_sys <= 0:
        return 0
    s = 4 if _precision_name(dtype) == "float32" else 8
    nn = n * n
    is_half = (n_sys == 2) if half is None else bool(half)
    kmod, suffix = _kernel_module()
    work = 0
    if suffix == "_torch":
        pairs = 2 * nn if is_half and assembly == "fused" else nn
        work = min(kmod.WORK_BYTES, 8 * pairs * kmod.PAIR_VALUES)
    if assembly == "fused":
        block_bytes, rhs_chunk = kmod.BLOCK_BYTES, kmod.RHS_CHUNK

        total = 0 if body_cached else n_sys * nn * s
        if ground:
            total += nn * s
        total += 2 * nn * s + (n_sys - 1) * nn * s
        if s != 8:
            total += min(block_bytes, 8 * nn)
        total += 8 * n * N_ONSETS * (-(-n // rhs_chunk))
        total += n_sys * 2 * n * N_ONSETS * s
        return int(total + work)
    n_body = 4 if is_half else 2
    total = 2 * nn * 8
    if not body_cached:
        total += n_body * nn * s
    if ground:
        total += n_body * nn * s
    if is_half:
        total += 2 * nn * s
    total += 3 * nn * s + (n_sys - 1) * nn * s
    total += n_sys * 2 * n * N_ONSETS * s
    return int(total + work)


def resolve_device(device=None):
    """Return the CUDA device of the gpu panel backend.

    Parameters
    ----------
    device : optional
        CUDA device (for example ``"cuda:0"``). None selects the current
        CUDA device.

    Returns
    -------
    torch.device
        The selected CUDA device.

    Raises
    ------
    RuntimeError
        If no CUDA GPU is available, or if *device* is not a CUDA device.
    """
    import torch

    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The gpu panel backend needs a CUDA GPU, but PyTorch finds "
                "none. Check the CUDA driver, or solve with backend 'numpy'."
            )
        return torch.device("cuda", torch.cuda.current_device())
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(
            f"The gpu panel backend runs on a CUDA device, not on {dev}."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The gpu panel backend needs a CUDA GPU, but PyTorch finds "
            "none. Check the CUDA driver, or solve with backend 'numpy'."
        )
    return dev


def resolve_dtype(dtype=None):
    """Return the torch dtype of the gpu panel backend.

    Parameters
    ----------
    dtype : optional
        Requested arithmetic (torch, numpy or string dtype). None follows
        the Ventorum precision selection
        (:func:`ventorum.gpu.get_precision`).

    Returns
    -------
    torch.dtype
        ``torch.float32`` or ``torch.float64``.
    """
    import torch

    if dtype is None:
        from ventorum import gpu as gpu_sel

        selected = gpu_sel.get_precision()
        return torch.float32 if str(selected) == "float32" else torch.float64
    name = _precision_name(dtype)
    return torch.float32 if name == "float32" else torch.float64


def _release_kept() -> bool:
    """Drop the kept float64 matrices of the solve call in work; return True when some were kept."""
    import sys

    kmod = sys.modules.get("ventorum.panel3d.kernels_warp")
    return kmod is not None and kmod.release_kept_matrices() > 0


def _usable_bytes(dev, need: int) -> int:
    """Return the usable device memory [bytes]; drop the kept float64 matrices first when *need* does not fit."""
    free = free_device_bytes(dev)
    if need > free and _release_kept():
        free = free_device_bytes(dev)
    return free


def free_device_bytes(device=None) -> int:
    """Return the device bytes that PyTorch can still use.

    The value is the free memory of the driver plus the memory that the
    PyTorch caching allocator holds but does not use. One driver query
    gives the free memory. When PyTorch has started CUDA and the caching
    allocator is active, one nested statistics read gives the reserved and
    allocated counters: the flat dictionaries of ``memory_reserved`` and
    ``memory_allocated`` are not built.

    Parameters
    ----------
    device : optional
        CUDA device. None selects the current CUDA device.

    Returns
    -------
    int
        Usable device memory in bytes.
    """
    import os

    import torch

    dev = resolve_device(device)
    # Read the allocator state before mem_get_info, which can start CUDA.
    caching = (torch.cuda.is_initialized()
               and os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", "").strip() in ("", "0"))
    free, _ = torch.cuda.mem_get_info(dev)
    cached = 0
    if caching:
        stats = torch.cuda.memory_stats_as_nested_dict(dev)
        reserved = int(stats.get("reserved_bytes", {}).get("all", {}).get("current", 0))
        allocated = int(stats.get("allocated_bytes", {}).get("all", {}).get("current", 0))
        cached = reserved - allocated
    return int(free) + max(cached, 0)


def _largest_panels_that_fit(free: int, n_panels: int, dtype, **options) -> int:
    """Return the largest panel count whose estimate fits *free* bytes [B].

    The estimate grows with the square of the count, so the first guess
    scales the count of the solve by ``sqrt(free / need)``. A few steps
    correct the linear terms of the estimate. When *free* is above the
    estimate of *n_panels*, the result is above *n_panels*: the caller uses
    it only when the estimate does not fit (see :func:`check_device_memory`).
    """
    need = required_bytes(n_panels, dtype, **options)
    if need <= 0:
        return int(n_panels)
    n = int(int(n_panels) * (max(int(free), 0) / need) ** 0.5)
    while n > 0 and required_bytes(n, dtype, **options) > free:
        n = int(n * 0.98)
    while required_bytes(n + 1, dtype, **options) <= free:
        n += 1
    return n


def check_device_memory(
    n_panels: int,
    dtype,
    device=None,
    n_systems: int = 1,
    *,
    half: bool | None = None,
    ground: bool = False,
    body_cached: bool = False,
    assembly: str = "parts",
) -> None:
    """Check that the dense systems fit in free memory; raise when they do not.

    Parameters
    ----------
    n_panels : int
        Number of solved body panels [-].
    dtype
        Arithmetic of the solve (torch, numpy or string dtype).
    device : optional
        CUDA device. None selects the current CUDA device.
    n_systems : int, default=1
        Number of dense systems of the configuration [-].
    half : bool or None, optional
        True for a half mesh (see :func:`required_bytes`).
    ground : bool, default=False
        True in ground effect.
    body_cached : bool, default=False
        True when the body matrices are already on the device.
    assembly : str, default="parts"
        Storage layout of the estimate (see :func:`required_bytes`).

    Raises
    ------
    RuntimeError
        If no CUDA GPU is available.
    DeviceMemoryShort
        If the dense systems do not fit in the free device memory. The
        message reports the required size, the free size and the largest
        system that fits. It is a ``MemoryError``: the caller falls back to
        the CPU with one warning.
    """
    dev = resolve_device(device)
    need = required_bytes(
        n_panels,
        dtype,
        n_systems=n_systems,
        half=half,
        ground=ground,
        body_cached=body_cached,
        assembly=assembly,
    )
    # The kept float64 matrices of the residuals give way to a new system.
    free = _usable_bytes(dev, need)
    if need > int(free):
        largest = _largest_panels_that_fit(int(free), n_panels, dtype, n_systems=n_systems, half=half,
                                          ground=ground, body_cached=body_cached, assembly=assembly)
        raise DeviceMemoryShort(
            f"The gpu panel backend for the dense {int(n_panels)} x {int(n_panels)} system",
            need, free, dev,
            hint=(f"The largest system that fits is about {largest} x {largest} panels. "
                  "Use a coarser mesh or a GPU with more memory."),
        )


def influence_matrices_device(
    collocation,
    panels,
    *,
    device=None,
    dtype=None,
    far_ratio: float = 5.0,
):
    """Compute B and C on the device with the kernels of the selected backend.

    Same results as :func:`ventorum.panel3d.kernels.influence_matrices`:
    ``B`` holds the source potentials and ``C`` the doublet potentials.

    Parameters
    ----------
    collocation : numpy.ndarray
        Collocation point coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Arithmetic of the kernels. None follows the Ventorum precision
        selection.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.

    Returns
    -------
    tuple of torch.Tensor
        (B, C) on the CUDA device with shapes (P, M).
    """
    influence_matrices_k = _kernel("influence_matrices")

    dev = resolve_device(device)
    torch_dtype = resolve_dtype(dtype)
    n_targets = int(np.asarray(collocation).shape[0])
    n_sources = int(np.asarray(panels).shape[0])
    item = 4 if _precision_name(torch_dtype) == "float32" else 8
    need = 2 * n_targets * n_sources * item
    free = free_device_bytes(dev)
    if need > free:
        raise DeviceMemoryShort(
            f"The gpu panel backend influence matrices ({n_targets} x {n_sources})",
            need, free, dev,
            hint="Use a coarser mesh or a GPU with more memory.",
        )
    return influence_matrices_k(
        collocation, panels, far_ratio=far_ratio, device=dev, dtype=torch_dtype
    )


def doublet_potential_device(
    points,
    panels,
    *,
    device=None,
    dtype=None,
    far_ratio: float = 5.0,
):
    """Compute the doublet potentials C on the device with the kernels of the selected backend.

    Same results as :func:`ventorum.panel3d.kernels.doublet_potential`.
    The doublet pair kernel runs with one panel set, so no source
    potential is computed.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Arithmetic of the kernels. None follows the Ventorum precision
        selection.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.

    Returns
    -------
    torch.Tensor
        Doublet potentials on the CUDA device with shape (P, M).
    """
    torch_dtype = resolve_dtype(dtype)
    return doublet_pair_matrix_device(
        points, panels, None, device=device, dtype=torch_dtype, assembly_dtype=torch_dtype,
        far_ratio=far_ratio,
    )


def _check_pair_memory(dev, n_targets: int, n_sources: int, item: int, item_assembly: int) -> None:
    """Refuse a pair kernel call whose output does not fit in free device memory."""
    kmod = _kernel_module()[0]

    need = n_targets * n_sources * item
    if item_assembly != item:
        need += min(kmod.BLOCK_BYTES, n_targets * n_sources * item_assembly)
    need += 8 * n_targets * N_ONSETS * (-(-n_sources // kmod.RHS_CHUNK))
    free = _usable_bytes(dev, need)
    if need > free:
        raise DeviceMemoryShort(
            f"The gpu panel backend pair matrix ({n_targets} x {n_sources})",
            need, free, dev,
            hint="Use a coarser mesh or a GPU with more memory.",
        )


def doublet_pair_matrix_device(
    points,
    panels_a,
    panels_b,
    sign: float = 1.0,
    *,
    device=None,
    dtype=None,
    assembly_dtype=None,
    far_ratio: float = 5.0,
):
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` on the device.

    Same results as :func:`ventorum.panel3d.kernels.doublet_pair_matrix`.
    The kernel runs in the assembly precision (float64 by default)
    and the output is rounded to *dtype* block by block, so the device
    never holds the full matrix in both precisions.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float, default=1.0
        Factor of the second panel set [-] (+1 or -1).
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Dtype of the output. None follows the Ventorum precision selection.
    assembly_dtype : optional
        Arithmetic of the kernel. None gives float64.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.

    Returns
    -------
    torch.Tensor
        Doublet potential sum [-] on the CUDA device with shape (P, M).
    """
    import torch

    doublet_pair_matrix_k = _kernel("doublet_pair_matrix")

    dev = resolve_device(device)
    torch_dtype = resolve_dtype(dtype)
    kernel_dtype = torch.float64 if assembly_dtype is None else resolve_dtype(assembly_dtype)
    item = 4 if torch_dtype == torch.float32 else 8
    item_k = 4 if kernel_dtype == torch.float32 else 8
    _check_pair_memory(dev, int(np.asarray(points).shape[0]), int(np.asarray(panels_a).shape[0]),
                       item, item_k)
    return doublet_pair_matrix_k(
        points, panels_a, panels_b, sign, far_ratio=far_ratio, device=dev, dtype=kernel_dtype,
        out_dtype=torch_dtype,
    )


def pair_system_device(
    points,
    panels_a,
    panels_b,
    sign: float,
    sigma,
    *,
    device=None,
    dtype=None,
    far_ratio: float = 5.0,
):
    """Compute one parity system on the device: the doublet pair matrix and the source sums.

    The kernels run in float64 (the on-plane self terms need float64
    coordinates). The doublet matrix ``C_a + sign * C_b`` is rounded to
    *dtype* block by block; the source sums ``(B_a + sign * B_b) @ sigma``
    stay in float64. The source matrix is never stored.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    sigma : numpy.ndarray
        Source strengths with shape (M, K), K at most 6, in m/s.
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Dtype of the doublet matrix. None follows the Ventorum precision
        selection.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.

    Returns
    -------
    tuple of torch.Tensor
        (C, R) on the CUDA device: C with shape (P, M) [-] in *dtype* and
        R with shape (P, K) in m^2/s in float64.
    """
    import torch

    pair_system_k = _kernel("pair_system")

    dev = resolve_device(device)
    torch_dtype = resolve_dtype(dtype)
    item = 4 if torch_dtype == torch.float32 else 8
    _check_pair_memory(dev, int(np.asarray(points).shape[0]), int(np.asarray(panels_a).shape[0]),
                       item, 8)
    return pair_system_k(
        points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio, device=dev,
        dtype=torch.float64, out_dtype=torch_dtype,
    )


def doublet_pair_matvec_device(
    points,
    panels_a,
    panels_b,
    sign: float,
    x,
    *,
    device=None,
    far_ratio: float = 5.0,
):
    """Compute ``(C_a + sign * C_b) @ x`` in float64 on the device, one block of rows at a time.

    The doublet pair kernel runs in float64, as in the assembly.
    Each block of rows is multiplied by *x* and released, so the full
    float64 matrix is never stored. The cost is one more pass of the
    doublet pair kernel over the matrix.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    x : torch.Tensor
        Doublet strengths with shape (M, K) or (M,) in m^2/s on the
        device. K can be any column count.
    device : optional
        CUDA device. None selects the current CUDA device.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.

    Returns
    -------
    torch.Tensor
        Product with shape (P, K) in float64 on the device, in m^2/s.
    """
    kmod = _kernel_module()[0]
    doublet_pair_matvec_k = _kernel("doublet_pair_matvec")

    dev = resolve_device(device)
    n_targets = int(np.asarray(points).shape[0])
    n_sources = int(np.asarray(panels_a).shape[0])
    # The product and the float64 copy of x have K columns each (any K).
    n_cols = 1 if x.ndim == 1 else int(x.shape[1])
    need = min(kmod.BLOCK_BYTES, 8 * n_targets * n_sources) + 8 * (n_targets + n_sources) * n_cols
    free = _usable_bytes(dev, need)
    if need > free:
        raise DeviceMemoryShort(
            f"The gpu panel backend float64 residual of the {n_targets} x {n_sources} pair matrix",
            need, free, dev,
        )
    return doublet_pair_matvec_k(points, panels_a, panels_b, sign, x, far_ratio=far_ratio, device=dev)


def add_wake_influence(
    mat_a,
    mat_cw,
    wake_up,
    wake_lo,
    strip_panel_indices,
    sign: float = 1.0,
):
    """Add wake strip doublet influences to matrix A on the device.

    Each wake strip enters the solved system through the doublet jump of
    its trailing-edge pair: the summed wake potentials are added to the
    upper panel column and subtracted from the lower panel column.

    Parameters
    ----------
    mat_a : torch.Tensor
        Doublet system matrix with shape (N, N).
    mat_cw : torch.Tensor
        Doublet potentials of the wake panels with shape (N, Nw).
    wake_up : array_like
        Upper trailing-edge panel indices with shape (Ns,).
    wake_lo : array_like
        Lower trailing-edge panel indices with shape (Ns,).
    strip_panel_indices : list of list of int
        Wake panel indices of each strip.
    sign : float, default=1.0
        Sign of the image contribution (always 1.0; images go through the
        same kernels with preserved outward normals).

    Returns
    -------
    torch.Tensor
        The same matrix *mat_a*, updated in place.
    """
    import torch

    up_idx = torch.as_tensor(np.asarray(wake_up, dtype=np.int64), device=mat_a.device)
    lo_idx = torch.as_tensor(np.asarray(wake_lo, dtype=np.int64), device=mat_a.device)
    cs = strip_sum(mat_cw, strip_panel_indices) * float(sign)
    # Accumulate repeated panel indices, including upper/lower overlap.
    mat_a.index_add_(1, up_idx, cs)
    mat_a.index_add_(1, lo_idx, -cs)
    return mat_a


def strip_sum(mat_cw, strip_panel_indices):
    """Sum wake panel potentials into one column per wake strip on the device.

    Parameters
    ----------
    mat_cw : torch.Tensor
        Doublet potentials of the wake panels with shape (N, Nw).
    strip_panel_indices : list of list of int
        Wake panel indices of each strip.

    Returns
    -------
    torch.Tensor
        Strip influence matrix with shape (N, Ns) on the same device.
    """
    import torch

    n_targets = int(mat_cw.shape[0])
    n_strips = len(strip_panel_indices)
    out = torch.zeros(
        (n_targets, n_strips), dtype=mat_cw.dtype, device=mat_cw.device
    )
    lengths = np.fromiter(map(len, strip_panel_indices), dtype=np.int64, count=n_strips)
    if not np.any(lengths):
        return out
    # Deterministic segment sums: index_add_ on the GPU uses atomic additions,
    # whose order (and so the float result) can change from run to run.
    if np.all(lengths == lengths[0]):
        cols = torch.as_tensor(
            np.concatenate(strip_panel_indices).astype(np.int64, copy=False), device=mat_cw.device
        )
        gathered = mat_cw.index_select(1, cols)
        return gathered.reshape(n_targets, n_strips, int(lengths[0])).sum(dim=2)
    for s, cols in enumerate(strip_panel_indices):
        if len(cols):
            col_idx = torch.as_tensor(np.asarray(cols, dtype=np.int64), device=mat_cw.device)
            out[:, s] = mat_cw.index_select(1, col_idx).sum(dim=1)
    return out


def _strip_sums(mat_cw, strip_panel_indices, n_sets: int) -> list:
    """Apply :func:`strip_sum` to each of *n_sets* equal column blocks of *mat_cw*.

    The column blocks hold the potentials of panel sets with the same wake
    strips (for example a wake, its mirror and their ground images). Each
    block gets the operations of :func:`strip_sum` on a matrix of its own,
    so each result has the same bits; the column indices go to the device
    once for all blocks.

    Parameters
    ----------
    mat_cw : torch.Tensor
        Doublet potentials of the joined wake panels with shape
        (N, n_sets * Nw) [-].
    strip_panel_indices : list of list of int
        Wake panel indices of each strip, in one block.
    n_sets : int
        Number of column blocks [-].

    Returns
    -------
    list of torch.Tensor
        Strip influence matrices with shape (N, Ns) [-], one per block.
    """
    import torch

    n_targets = int(mat_cw.shape[0])
    n_w = int(mat_cw.shape[1]) // n_sets
    blocks = [mat_cw.narrow(1, k * n_w, n_w) for k in range(n_sets)]
    n_strips = len(strip_panel_indices)
    lengths = np.fromiter(map(len, strip_panel_indices), dtype=np.int64, count=n_strips)
    if n_strips == 0 or not np.any(lengths) or not np.all(lengths == lengths[0]):
        return [strip_sum(block, strip_panel_indices) for block in blocks]
    cols = torch.as_tensor(
        np.concatenate(strip_panel_indices).astype(np.int64, copy=False), device=mat_cw.device
    )
    # The gathered columns of each block are a contiguous matrix, as in strip_sum.
    return [block.index_select(1, cols).reshape(n_targets, n_strips, int(lengths[0])).sum(dim=2)
            for block in blocks]


def lu_factor_device(mat_a):
    """Return the LU factors of A on the device.

    After a manual selection of the Tenuon kernel backend, a CUDA float32 or
    float64 matrix is factorized with the Tenuon ``DenseLU`` operator (a
    :class:`ventorum.gpu.linalg_tenuon.TenuonFactor`; the caller's matrix is
    not changed). For float64 matrices of
    :data:`ventorum.gpu.linalg_tenuon.MIXED_MIN_SIZE` (256) rows or more the
    operator uses the mixed-precision mode: a float32 factor and refinement in
    float64. Float32 matrices and smaller float64 matrices use the plain
    float64 or float32 LU. Otherwise the torch factors are returned.

    Parameters
    ----------
    mat_a : torch.Tensor
        System matrix with shape (N, N) on the CUDA device.

    Returns
    -------
    tuple or ventorum.gpu.linalg_tenuon.TenuonFactor
        ``(LU, piv)`` of ``torch.linalg.lu_factor``, or the Tenuon
        factorization.
    """
    import torch
    from ventorum.gpu import linalg, linalg_tenuon

    if linalg_tenuon.ready(mat_a, "panel3d"):
        return linalg_tenuon.factorize(mat_a, stream=torch.cuda.current_stream(mat_a.device))
    return linalg.lu_factor(mat_a)


def lu_solve_device(lu_info, rhs):
    """Solve A x = rhs with the LU factors of :func:`lu_factor_device`.

    Parameters
    ----------
    lu_info : tuple or ventorum.gpu.linalg_tenuon.TenuonFactor
        ``(LU, piv)`` on the CUDA device, or the Tenuon factorization.
    rhs : torch.Tensor
        Right-hand sides with shape (N, K) on the same device.

    Returns
    -------
    torch.Tensor
        Solution with shape (N, K). One ``lu_solve`` call solves all
        columns.
    """
    import torch
    from ventorum.gpu import linalg, linalg_tenuon

    if linalg_tenuon.is_factor(lu_info):
        return linalg_tenuon.solve(lu_info, rhs, stream=torch.cuda.current_stream(lu_info.device))
    lu, piv = lu_info
    return linalg.lu_solve(lu, piv, rhs)


def factorize_solve(mat_a, rhs):
    """Factorize A on the device and solve all right-hand sides at once.

    Parameters
    ----------
    mat_a : torch.Tensor
        System matrix with shape (N, N) on the CUDA device.
    rhs : torch.Tensor
        Right-hand sides with shape (N, K) on the same device.

    Returns
    -------
    tuple
        (solution, factors): the solution with shape (N, K) and the
        factorization for reuse (for example pressure Kutta sensitivities):
        ``(LU, piv)`` of :func:`lu_factor_device`, or its Tenuon
        factorization. One ``lu_solve`` call solves all K columns.
    """
    lu_info = lu_factor_device(mat_a)
    return lu_solve_device(lu_info, rhs), lu_info


def evaluate_condition_on_device(
    unit_mu,
    unit_sigma,
    unit_grad,
    coeffs,
    v_onset,
    normals,
    v_inf: float,
    rates: bool = False,
):
    """Superpose the unit solutions and the surface Cp on the device.

    The doublet strengths, the source strengths and the surface gradient
    field are linear in the six unit onset weights, so one matrix product
    per field combines them. The surface velocity and the pressure
    coefficient follow the same equations as
    :func:`ventorum.panel3d.post.compute_surface_velocity_and_cp`.

    Parameters
    ----------
    unit_mu : torch.Tensor
        Unit onset doublet strengths with shape (N, 6) in m^2/s.
    unit_sigma : torch.Tensor
        Unit onset source strengths with shape (N, 6) in m/s.
    unit_grad : torch.Tensor
        Unit onset surface gradients on the full mesh with shape (Nf, 6, 3)
        in m/s per unit onset.
    coeffs : array_like
        Six unit onset weights (u, v, w in m/s, p, q, r in rad/s).
    v_onset : array_like
        Onset velocity at the full mesh centroids with shape (Nf, 3) in m/s.
    normals : array_like
        Full mesh unit normals with shape (Nf, 3).
    v_inf : float
        Free-stream speed in m/s. At or below 1e-12 m/s, Cp is set to zero.
    rates : bool, default=False
        True when the condition has a body rate. Cp then includes the
        kinematic term of the rotating body,
        ``Cp = (|V_onset|^2 - |V_surf|^2) / V_inf^2``.

    Returns
    -------
    tuple of numpy.ndarray
        (mu, sigma, grad, velocity, cp): body doublets (N,) in m^2/s,
        body sources (N,) in m/s, full surface gradient (Nf, 3) in m/s,
        full surface velocity (Nf, 3) in m/s, full pressure coefficients
        (Nf,) [-], all in float64 on the host.
    """
    import torch

    dev = unit_mu.device
    dt = unit_mu.dtype
    c = torch.as_tensor(np.asarray(coeffs, dtype=np.float64), dtype=dt, device=dev)
    mu_t = unit_mu @ c
    sigma_t = unit_sigma @ c
    grad_t = torch.einsum("k,nkd->nd", c, unit_grad)

    def _host_copy(a):
        arr = np.ascontiguousarray(a, dtype=np.float64)
        return arr if arr.flags.writeable else arr.copy()

    von_t = torch.as_tensor(_host_copy(v_onset), dtype=dt, device=dev)
    nrm_t = torch.as_tensor(_host_copy(normals), dtype=dt, device=dev)
    v_norm = (von_t * nrm_t).sum(dim=-1, keepdim=True)
    v_surf_t = (von_t - v_norm * nrm_t) - grad_t
    v_inf_f = float(v_inf)
    if not v_inf_f > 1.0e-12:
        cp_t = torch.zeros(
            (int(nrm_t.shape[0]),), dtype=dt, device=dev
        )
    elif rates:
        cp_t = ((von_t**2).sum(dim=-1) - (v_surf_t**2).sum(dim=-1)) / (v_inf_f**2)
    else:
        cp_t = 1.0 - (v_surf_t**2).sum(dim=-1) / (v_inf_f**2)
    def _to_host(t):
        return t.to(torch.float64).cpu().numpy()

    return (
        _to_host(mu_t),
        _to_host(sigma_t),
        _to_host(grad_t),
        _to_host(v_surf_t),
        _to_host(cp_t),
    )


def _sum_batch_axis(values, axis):
    """Sum an axis with a fixed binary tree; output units equal input units.

    The addition order does not depend on the other dimensions, including
    the condition count. This keeps mesh-error reports bit-identical for
    scalar and batched studies.
    """
    import torch

    work = values.movedim(axis, -1)
    while work.shape[-1] > 1:
        count = work.shape[-1]
        paired = count - count % 2
        reduced = work[..., :paired:2] + work[..., 1:paired:2]
        work = torch.cat([reduced, work[..., -1:]], dim=-1) if count % 2 else reduced
    return work[..., 0]


def _trefftz_gamma(mu, c64, geometry, up, lo):
    """Return the wake strip strengths of the full wake [m^2/s] (float64).

    On a half mesh, both halves come from the same float64 unit doublets
    ``geometry["unit_mu"]`` and the float64 coefficients *c64* (K, 6). The
    device mu of the solve precision must not supply the right half: in
    float32 the two halves of a symmetric case would then differ by
    rounding. On a full mesh, *mu* (K, N) [m^2/s] gives the strengths.
    """
    import torch

    if not geometry["half"]:
        mu_full = mu.to(torch.float64)
    else:
        host_mu = geometry["unit_mu"]
        right = torch.zeros((c64.shape[0], host_mu.shape[0]), dtype=torch.float64, device=c64.device)
        symmetric = torch.zeros_like(right)
        asymmetric = torch.zeros_like(right)
        for k in range(N_ONSETS):
            right = torch.addcmul(right, c64[:, None, k], host_mu[None, :, k])
        for k in (0, 2, 4):
            symmetric = torch.addcmul(symmetric, c64[:, None, k], host_mu[None, :, k])
        for k in (1, 3, 5):
            asymmetric = torch.addcmul(asymmetric, c64[:, None, k], host_mu[None, :, k])
        mu_full = torch.cat([right, symmetric - asymmetric], dim=1)
    return mu_full[:, up] - mu_full[:, lo]


def _evaluate_conditions_on_device(
    unit_mu, unit_sigma, unit_grad, coeffs, speed, rho, geometry, trefftz,
):
    """Evaluate a chunk on the device and copy the required outputs to the host.

    Unit fields have the units of :func:`evaluate_condition_on_device`.
    Coeffs has shape (K, 6), with translations in m/s and rates in rad/s.
    Speed and rho have shape (K,) in m/s and kg/m^3. Geometry holds cached
    full-mesh normals [-], areas [m^2], collocation points and area centroids
    relative to the reference point [m] ("arm", "moment_arm") and the host
    unit doublets [m^2/s per unit onset] as device tensors. Trefftz holds
    velocity factors [1/m], strip normals [-], lengths [m], panel indices
    and the reference area [m^2], or None for a body without a wake.
    Cp is zero for a speed at or below 1e-12 m/s. A condition with a body rate
    gets the Cp of the rotating body, ``(|V_onset|^2 - |V_surf|^2) / V_inf^2``.

    Return host float64 arrays: mu (K, N) [m^2/s], sigma (K, N) [m/s],
    velocity (K, Nf, 3) [m/s], Cp (K, Nf) [-], total force (K, 3) [N],
    total moment (K, 3) [N m], Trefftz drag (K,) [-] and the Trefftz strip
    terms ``Gamma_s w_n,s l_s`` (K, Ns) [m^3/s^2] and the strip
    circulations ``Gamma_s`` (K, Ns) [m^2/s] (zero columns for a body
    without a wake; the host gives the Trefftz yawing moment and side force
    from them).
    Pressure loads and Trefftz drag use float64, as in the old host
    post-processing.
    """
    import torch

    dev, dt = unit_mu.device, unit_mu.dtype
    c64 = torch.as_tensor(coeffs, dtype=torch.float64, device=dev)
    c = c64.to(dt)
    speeds = torch.as_tensor(speed, dtype=torch.float64, device=dev)
    densities = torch.as_tensor(rho, dtype=torch.float64, device=dev)
    # Keep the six-term multiply-add order of the old device matvec.
    # Loop over unit onsets, with all conditions and panels in each step.
    mu = torch.zeros((len(coeffs), unit_mu.shape[0]), dtype=dt, device=dev)
    sigma = torch.zeros_like(mu)
    for k in range(N_ONSETS):
        mu = torch.addcmul(mu, c[:, None, k], unit_mu[None, :, k])
        sigma = torch.addcmul(sigma, c[:, None, k], unit_sigma[None, :, k])
    if dt == torch.float32:
        # Match the reference contraction: four terms, then the two-term
        # tail. Round each multiply-add once to float32. Float64 holds
        # each float32 product and sum before this rounding step.
        gradient = torch.zeros((len(coeffs), unit_grad.shape[0], 3), dtype=dt, device=dev)
        for first, stop in ((0, 4), (4, N_ONSETS)):
            partial = torch.zeros_like(gradient)
            for k in range(first, stop):
                partial = (partial.to(torch.float64)
                           + c[:, None, None, k].to(torch.float64)
                           * unit_grad[None, :, k, :].to(torch.float64)).to(dt)
            gradient = gradient + partial
    else:
        gradient = torch.zeros((len(coeffs), unit_grad.shape[0], 3), dtype=dt, device=dev)
        for k in range(N_ONSETS):
            gradient = torch.addcmul(gradient, c[:, None, None, k], unit_grad[None, :, k, :])
    # Compute the onset in float64 before conversion, as in the old helper.
    omega = c64[:, 3:] * torch.tensor([-1.0, 1.0, -1.0], device=dev)
    onset = (c64[:, None, :3] - torch.linalg.cross(
        omega[:, None, :], geometry["arm"][None, :, :], dim=-1,
    )).to(dt)
    normals = geometry["normal"].to(dt)
    velocity = (onset - (onset * normals).sum(dim=-1, keepdim=True) * normals) - gradient
    valid = speeds > 1e-12
    # Tensor/scalar division in the reference uses a rounded reciprocal.
    # Tensor/tensor division rounds differently on CUDA.
    inverse_speed_sq = np.divide(
        1.0, speed**2, out=np.zeros_like(speed), where=speed > 1e-12,
    )
    inverse_speed_sq = torch.as_tensor(inverse_speed_sq, dtype=dt, device=dev)
    speed_sq = (velocity**2).sum(dim=-1)
    cp = torch.where(valid[:, None], 1.0 - speed_sq * inverse_speed_sq[:, None], 0.0)
    rates = np.any(np.asarray(coeffs)[:, 3:] != 0.0, axis=1) & (np.asarray(speed) > 1e-12)
    if np.any(rates):
        # Body rates: Cp = (|V_onset|^2 - |V_surf|^2) / V_inf^2, the
        # kinematic term of the rotating body (see
        # ventorum.panel3d.post.compute_surface_velocity_and_cp).
        rotating = torch.as_tensor(rates, device=dev)
        kinematic = ((onset**2).sum(dim=-1) - speed_sq) * inverse_speed_sq[:, None]
        cp = torch.where(rotating[:, None], kinematic, cp)
    q = 0.5 * densities * speeds**2
    force = -cp.to(torch.float64)[..., None] * geometry["area"][:, None]
    force = force * geometry["normal"] * q[:, None, None]
    # The force of a constant Cp acts at the area centroid of the panel.
    moment = torch.linalg.cross(geometry["moment_arm"][None, :, :], force, dim=-1)
    cdi = torch.zeros_like(speeds)
    strip = torch.zeros((len(coeffs), 0), dtype=torch.float64, device=dev)
    gamma = strip
    if trefftz is not None:
        factors, up, lo, s_ref, ground = trefftz
        gamma = _trefftz_gamma(mu, c64, geometry, up, lo)
        gv = torch.cat([gamma, -gamma], dim=1)
        if ground:
            gv = torch.cat([gv, -gv], dim=1)
        vy, vz, ny, nz, length = factors
        wash = (_sum_batch_axis(gv[:, None, :] * vy[None], -1) * ny
                + _sum_batch_axis(gv[:, None, :] * vz[None], -1) * nz)
        strip = gamma * wash * length
        drag = -0.5 * densities * _sum_batch_axis(strip, 1)
        if s_ref > 1e-12:
            cdi = torch.where(valid, drag / (q * s_ref), 0.0)
    return tuple(t.to(torch.float64).cpu().numpy() for t in (
        mu, sigma, velocity, cp, _sum_batch_axis(force, 1), _sum_batch_axis(moment, 1), cdi, strip, gamma,
    ))
