# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU pipelines of the lattice solvers (optional).

The GPU pipelines solve one flight condition, or a batch of flight
conditions on the same lattice (the angles of a sweep), on a GPU that
PyTorch can use: an NVIDIA GPU (CUDA) or an AMD GPU (ROCm). All cases of a
batch go through each step together:

1. fused vortex kernels give the system matrices or the velocity tensors
   of all cases (NVIDIA Warp, :mod:`ventorum.gpu.kernels`, or PyTorch,
   :mod:`ventorum.gpu.kernels_torch`; see *Kernel backends*);
2. batched dense solves (PyTorch) give the circulation;
3. the induced velocities for the loads and the Trefftz-plane normal wash
   come from the same kernels;
4. the post-processing of the loads and the result objects are the same
   code as on the CPU.

The method and the results are those of the CPU solvers (see
:mod:`ventorum.solvers`). Only the arithmetic changes (see *precision*).

Selection
---------
* :func:`set_device` (or the environment variable ``VENTORUM_DEVICE``):
  ``"auto"`` (default) runs a solve on the GPU when the GPU is available and
  the work of the solve is large enough to gain from it. ``"gpu"`` requests
  the GPU for every supported solve. If the GPU is unavailable,
  ``VENTORUM_DEVICE=gpu`` gives one warning at the first fallback to the CPU.
  ``"cpu"`` selects the CPU for these pipelines. Three choices are independent
  of it. An explicit ``panel_backend="gpu"`` selects the panel GPU backend.
  ``solve_viscous_batch`` defaults to CUDA when available. The ``torch``
  vortex kernel backend follows ``VENTORUM_TORCH_DEVICE``.
* :func:`set_precision` (or ``VENTORUM_GPU_PRECISION``): ``"float64"`` gives
  the results of the CPU solvers to round-off; ``"float32"`` is faster on
  most GPUs. Its results agree with the float64 results of the CPU within the
  parity tolerance of the GPU tests, 2e-5 relative; the GPU guide gives the
  measured differences and their cases. ``"auto"`` is the precision that the
  tuner stored in the machine profile (key ``"gpu"``, ``"precision"``: the
  precision of the tuning run), or ``"float32"`` when the profile has no
  valid value (see :func:`get_precision`).

An unknown value of ``VENTORUM_DEVICE`` or ``VENTORUM_GPU_PRECISION`` gives
one warning with the accepted values, and ``"auto"`` is used.

Kernel backends
---------------
:func:`kernel_backend` gives the kernels of a family: ``"warp"`` (NVIDIA
Warp, CUDA only) or ``"torch"`` (PyTorch tensor code, any PyTorch GPU).
:func:`set_kernel_backend` (or the environment variable
``VENTORUM_GPU_KERNELS``) selects ``"auto"`` (default), ``"warp"``,
``"torch"`` or ``"tenuon"``. A manual ``"tenuon"`` selection through the
environment variable runs the parity check on first use, as
:func:`set_kernel_backend` does. With ``"auto"``, the backend is the one
that the tuner stored in the machine profile for the current precision
(key ``"gpu"``, ``"kernels"``, one entry per precision) when it can run,
else Warp when Warp has a CUDA device, else PyTorch. A tuned float32 entry
never selects Tenuon, and a tuned Tenuon entry applies to the families of
:data:`TUNED_TENUON_FAMILIES` only: the 3D panel method and the dense LU
solves use Tenuon only after a manual selection. A family that has no
kernels in the selected backend uses the other backend, and a family that
has no kernels in a backend that can run stays on the CPU (see
:data:`TORCH_FAMILIES` and :func:`has_kernels`).

The Warp build must also run on the GPU: the CUDA 13 build of PyPI needs
sm_75 or higher, so it cannot run on a Pascal or Volta GPU. Install the
CUDA 12 build of Warp there. When the build cannot run, :func:`warp_available`
is False, the PyTorch kernels are used where the family has them, and
:func:`info` gives the reason.

Memory
------
The GPU data of the cached lattices (lattice arrays and the GPU kernel
cache) have a byte limit: by default a quarter of the total GPU memory,
changed with :func:`set_cache_limit` or the environment variable
``VENTORUM_GPU_CACHE_BYTES``. After each GPU batch the least recently used
lattices above the limit lose their GPU data (the CPU lattice stays
cached). :func:`release` frees the GPU data of all cached lattices and the
cached blocks of the PyTorch memory pool. A GPU solve whose memory estimate
is above the free memory, or that runs out of memory, releases the GPU data
and tries once more. A second memory problem gives one warning, and the CPU
solves the cases (the reason is in ``details["dispatch"]["reason"]`` and in a
note of the result). See :mod:`ventorum.gpu.memory`.

The GPU pipelines need the package ``torch`` with a GPU (CUDA or ROCm).
The package ``warp-lang`` is optional: it adds the Warp kernels on NVIDIA
GPUs. Without a PyTorch GPU, all solves run on the CPU.

Before it imports PyTorch, Ventorum looks for the CUDA or ROCm driver
library (Windows and Linux). When it finds none, the GPU pipelines are
unavailable with that reason, and PyTorch is not imported: its import is
the largest part of a first solve. ``VENTORUM_DEVICE=gpu`` still imports
PyTorch, and ``VENTORUM_GPU_PROBE=0`` turns the check off (for a driver in
an unusual place).
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import threading
import warnings
from functools import lru_cache

from ventorum.gpu.memory import cache_bytes, get_cache_limit, release, set_cache_limit  # noqa: F401 - public API
from ventorum.gpu.tenuon_support import tenuon_available

DEVICES = ("auto", "cpu", "gpu")
PRECISIONS = ("auto", "float32", "float64")
KERNEL_BACKENDS = ("auto", "warp", "torch", "tenuon")

# Kernel families (see kernel_backend): the lattice pipelines
# (ventorum.gpu.kernels), the vortex-ring solvers of ventorum.unsteady
# (ventorum.gpu.ring_kernels), the vector-Jacobian products of the
# sensitivities (ventorum.gpu.vjp_kernels) and the 3D panel method
# (ventorum.panel3d.kernels_warp).
KERNEL_FAMILIES = ("lattice", "ring", "vjp", "panel3d")
# The kernel families that have PyTorch kernels.
TORCH_FAMILIES = frozenset({"lattice", "ring", "vjp", "panel3d"})
# The kernel families that have Tenuon kernels (the ring family has none).
TENUON_FAMILIES = frozenset({"lattice", "vjp", "panel3d"})
# The families that a tuned Tenuon choice of the machine profile may switch.
# The tuner times Tenuon for these families only. The panel3d family, the 2D
# panel and body paths and the dense LU solves (ventorum.gpu.linalg_tenuon) use
# Tenuon only after a manual selection.
TUNED_TENUON_FAMILIES = frozenset({"lattice", "vjp"})
# Kernel family of each solver family of use_gpu.
_KERNEL_FAMILY = {"vlm": "lattice", "linear": "lattice", "nonlinear": "lattice", "panel3d": "panel3d"}

# Precision of "auto" on the GPU when the machine profile has no valid
# "gpu" "precision" value: float32, which the owner accepts for the GPU
# paths. With a valid profile value, "auto" is that value.
AUTO_PRECISION = "float32"

# Built-in rule of the "auto" device, per solver family (the solver names),
# for a machine without a tuned cost model: a solve runs on the GPU when its
# work (horseshoe evaluations of the system, all cases of the batch, see
# ventorum.gpu.pipeline.work_estimate) is at least DEFAULT_MIN_WORK, or when
# the batch has at least DEFAULT_MIN_CASES cases (each case has a fixed cost
# on the CPU, so a large batch gains on the GPU also for a small lattice). A
# vortex-lattice case costs much more on the CPU per unit of work than a
# linear lifting-line case (chordwise panels, three load point sets), and a
# nonlinear case repeats its solves, so their values are lower. The tuner
# replaces the rule with a cost model of the machine (key "gpu", "model").
DEFAULT_MIN_WORK = {"vlm": 5.0e4, "linear": 3.0e5, "nonlinear": 3.0e5}
DEFAULT_MIN_CASES = {"vlm": 24, "linear": 20, "nonlinear": 12}
# Cost of the body terms of a ground-effect solve on each device: a fixed
# time [s] and a time per body pair evaluation [s] (see
# ventorum.gpu.pipeline.body_work_estimate). The cost model of the machine
# covers the lattice only, so the "auto" device adds this time to both of its
# estimates when a body case is in ground effect. The body terms are float64
# on both devices. Measured on the reference machine (GTX 1660 SUPER) with
# alternating body and no-body solves of a wing + tail + hull at h = 2.5 m,
# 320 to 800 panels: the CPU cost grows with the pairs, and the GPU cost is
# dominated by its launch and sync overhead (about 45 ms). The tuner does not
# measure them.
BODY_SECONDS = {"cpu": (9.0e-3, 1.1e-7), "gpu": (2.4e-2, 4.8e-8)}
# Panel count of the body-ground crossover of the built-in rule (no cost
# model): below it the CPU is faster, above it the GPU. Measured on the
# reference machine with the same case: the CPU wins clearly at 320 and 400
# panels, and the GPU wins from 480 panels (the devices are within 10 % of
# each other from 400 to 560).
BODY_GROUND_CROSSOVER = 480
# Panel kernels do much more work per unknown than vortex kernels. Keep
# small meshes on the CPU to avoid device launch and transfer costs; above
# the medium mesh size, dense assembly and LU justify a GPU trial. This is
# a conservative fallback, not a measured crossover of the current machine.
DEFAULT_PANEL3D_CROSSOVER = 2000
PANEL3D_MIN_GAIN = 0.05
# Dispatch reason of every solve that the device setting "cpu" keeps on the CPU.
_REASON_DEVICE_CPU = "device setting is cpu"
# Reason of _check when the driver check finds no CUDA or ROCm driver library.
_REASON_NO_DRIVER = "No CUDA or ROCm driver library was found; PyTorch was not imported."
# Environment variable that turns the driver check off (0, false, no or off).
PROBE_ENV = "VENTORUM_GPU_PROBE"
# Driver library names to try first, per platform: CUDA, then ROCm.
_DRIVER_NAMES = {
    "win32": ("nvcuda.dll", "amdhip64.dll"),
    "linux": ("libcuda.so.1", "libcuda.so", "libamdhip64.so"),
}
# Versioned driver library names, searched in the folders of _driver_folders.
_DRIVER_PATTERNS = {
    "win32": ("amdhip64*.dll", "nvcuda*.dll"),
    "linux": ("libcuda.so*", "libamdhip64.so*"),
}
# Folders with a driver library that the loader does not search by default:
# the CUDA driver of WSL, the driver mount of containers, the ROCm install.
_DRIVER_FOLDERS = {
    "linux": ("/usr/lib/wsl/lib", "/usr/local/nvidia/lib64", "/opt/rocm/lib"),
}
# Lattice families use work and batch thresholds. The panel family uses a
# separate panel-count crossover and one cold solve per configuration.
FAMILIES = ("vlm", "linear", "nonlinear")


def _env(name: str, allowed: tuple[str, ...], default: str) -> str:
    """Return the value of the environment variable *name*, or *default*.

    An unknown value gives one warning (with the value and the accepted
    values), and *default* is used.
    """
    raw = os.environ.get(name, default)
    value = raw.strip().lower()
    if value in allowed:
        return value
    warnings.warn(f"Unknown value {raw!r} of the environment variable {name}; the accepted values are "
                  f"{allowed}. Ventorum uses {default!r}.", RuntimeWarning, stacklevel=2)
    return default


_device = _env("VENTORUM_DEVICE", DEVICES, "auto")
_precision = _env("VENTORUM_GPU_PRECISION", PRECISIONS, "auto")
_kernels = _env("VENTORUM_GPU_KERNELS", KERNEL_BACKENDS, "auto")
_lock = threading.Lock()
_status: tuple[bool, str | None] | None = None
# (Warp can run, reason) of this process; None before the test.
_warp_status: tuple[bool, str | None] | None = None
# Keys of the warnings already given (one warning per key and process).
_warned: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    """Give *message* as a RuntimeWarning, once per *key* in this process."""
    with _lock:
        if key in _warned:
            return
        _warned.add(key)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _driver_probe_enabled() -> bool:
    """Return True if the driver check can run (``VENTORUM_GPU_PROBE`` is not off)."""
    value = os.environ.get(PROBE_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def _load_library(name: str):
    """Load the shared library *name* (a name or a path); return it, or None if it cannot load."""
    import ctypes

    try:
        return ctypes.WinDLL(name) if sys.platform == "win32" else ctypes.CDLL(name)
    except OSError:
        return None


def _rocm_folders() -> list[str]:
    """Return the library folders of the ROCm installs, the newest install first."""
    import glob
    import re

    installs = []
    for path in glob.glob("/opt/rocm*/lib"):
        match = re.search(r"rocm-(\d+(?:\.\d+)*)", path)
        version = tuple(int(part) for part in match.group(1).split(".")) if match else ()
        installs.append((version, path))
    return [path for _, path in sorted(installs, reverse=True)]


def _driver_folders() -> list[str]:
    """Return the folders to search for a driver library, besides the loader path."""
    folders = list(_DRIVER_FOLDERS.get(sys.platform, ()))
    if sys.platform == "linux":
        # A ROCm install without the /opt/rocm link is still a driver.
        folders.extend(path for path in _rocm_folders() if path not in folders)
    for variable in ("HIP_PATH", "ROCM_PATH"):
        value = os.environ.get(variable)
        if value:
            folders.extend((value, os.path.join(value, "bin"), os.path.join(value, "lib")))
    if sys.platform == "win32":
        import glob

        system = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
        if system:
            folders.append(os.path.join(system, "System32"))
        program_files = os.environ.get("ProgramFiles")
        if program_files:
            # The default install folder of the HIP SDK.
            folders.extend(sorted(glob.glob(os.path.join(program_files, "AMD", "ROCm", "*", "bin"))))
    path = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        # A PyTorch wheel can bundle its driver runtime next to its package.
        folders.append(os.path.join(os.path.dirname(spec.origin), "lib"))
    folders.extend(os.environ.get(path, "").split(os.pathsep))
    return [folder for folder in folders if folder]


def _driver_library() -> str | None:
    """Return a CUDA or ROCm driver library that can be loaded, or None.

    The check tries the usual names of the CUDA driver and of the ROCm HIP
    runtime first, then the versioned names in the folders of
    :data:`_DRIVER_FOLDERS` (the WSL CUDA driver is in
    ``/usr/lib/wsl/lib``), in the ROCm and HIP install folders and on the
    loader path. It loads each library, so a file that exists but cannot
    load (a missing dependency) does not count. A platform without known
    names returns None; :func:`_driver_check_needed` does not use the result
    there.
    """
    import glob

    names = _DRIVER_NAMES.get(sys.platform)
    if names is None:
        return None
    for name in names:
        if _load_library(name) is not None:
            return name
    for folder in _driver_folders():
        for pattern in _DRIVER_PATTERNS[sys.platform]:
            for path in sorted(glob.glob(os.path.join(folder, pattern))):
                if _load_library(path) is not None:
                    return path
    return None


def _driver_check_needed() -> bool:
    """Return True if the driver check can decide before the PyTorch import.

    It can on Windows and Linux, with the check enabled (see
    :data:`PROBE_ENV`), when PyTorch is not imported yet, and when the device
    setting is not an explicit ``"gpu"`` request. macOS keeps its PyTorch
    answer: MPS is not a GPU pipeline of Ventorum.
    """
    return (
        sys.platform in _DRIVER_NAMES
        and _device != "gpu"
        and "torch" not in sys.modules
        and _driver_probe_enabled()
    )


def _auto_decision_imports_torch() -> bool:
    """Return True if the automatic device decision of a new process imports PyTorch.

    The decision asks PyTorch for the GPU (:func:`_check`), also on a
    machine whose GPU PyTorch cannot use. It does not import PyTorch only
    when the driver check runs (Windows and Linux, not turned off) and finds
    no CUDA or ROCm driver library. The answer does not depend on the state
    of this process. The tuner uses it for the cost of a PyTorch LU.
    """
    return not (sys.platform in _DRIVER_NAMES and _driver_probe_enabled() and _driver_library() is None)


def _arch_entry(name: str) -> tuple[str, int, int, bool] | None:
    """Return (kind, major, minor, exact) of a PyTorch architecture entry, or None.

    Entries are ``"sm_XY"`` (a binary kernel image), ``"sm_XYa"`` (an
    architecture-specific image) and ``"compute_XY"`` (PTX).
    """
    for kind in ("sm", "compute"):
        prefix = kind + "_"
        if name.startswith(prefix):
            digits = name[len(prefix):]
            exact = digits.endswith("a")
            if exact:
                digits = digits[:-1]
            if len(digits) >= 2 and digits.isdigit():
                return kind, int(digits[:-1]), int(digits[-1]), exact
    return None


def _arch_reason(torch) -> str | None:
    """Return why the PyTorch build has no kernel for the GPU architecture, or None.

    The architecture list of a build holds binary images (``sm_XY``) and PTX
    (``compute_XY``). A binary image runs on a card of the same major
    capability with an equal or higher minor one; a PTX entry runs on a card
    with an equal or higher capability (the driver compiles it). An
    architecture-specific image (``sm_XYa``) runs only on that exact card.
    A ROCm build is compiled for the card's architecture. When PyTorch
    cannot give the list or the capability, the check gives no reason.
    """
    if getattr(getattr(torch, "version", None), "hip", None) is not None:
        return None
    get_archs = getattr(torch.cuda, "get_arch_list", None)
    get_capability = getattr(torch.cuda, "get_device_capability", None)
    if get_archs is None or get_capability is None:
        return None
    try:
        archs = list(get_archs())
        capability = get_capability()
    except Exception:  # noqa: BLE001 - an old PyTorch, or no device
        return None
    if not archs:
        return None
    major, minor = int(capability[0]), int(capability[1])
    for name in archs:
        entry = _arch_entry(str(name))
        if entry is None:
            continue
        kind, ma, mi, exact = entry
        if exact:
            if (ma, mi) == (major, minor):
                return None
        elif kind == "sm":
            if ma == major and mi <= minor:
                return None
        elif (ma, mi) <= (major, minor):
            return None
    return (f"PyTorch has no kernel for this GPU (compute capability {major}.{minor}); "
            f"its architecture list is {', '.join(archs)}. The cases run on the CPU.")


def _check(force: bool = False) -> tuple[bool, str | None]:
    """Return (available, reason) for the GPU pipelines; the test runs once per process.

    The pipelines can run when PyTorch has a GPU (CUDA or ROCm) with a kernel
    image for its architecture (see :func:`_arch_reason`). Warp is
    not necessary (see :func:`warp_available`).

    Before the PyTorch import (slow), the driver check looks for a CUDA or
    ROCm driver library (see :func:`_driver_library`). With no driver
    library the pipelines cannot run, and PyTorch is not imported. *force*
    turns the driver check off: an explicit GPU request gets the answer of
    PyTorch (see :func:`set_device`).
    """
    global _status
    with _lock:
        # A driver reason is provisional: an explicit request, a turned-off check,
        # an imported PyTorch or a gpu device setting must get the PyTorch answer.
        if _status is not None and not (_status[1] == _REASON_NO_DRIVER
                                        and (force or not _driver_check_needed())):
            return _status
        reason = None
        if importlib.util.find_spec("torch") is None:
            reason = "PyTorch is not installed."
        elif not force and _driver_check_needed() and _driver_library() is None:
            reason = _REASON_NO_DRIVER
        else:
            try:
                import torch

                if not torch.cuda.is_available():
                    reason = "PyTorch finds no GPU (CUDA or ROCm)."
                else:
                    reason = _arch_reason(torch)
            except Exception as exc:  # noqa: BLE001 - a broken installation
                reason = f"PyTorch cannot be imported ({type(exc).__name__})."
        _status = (reason is None, reason)
        return _status


def _warp_toolkit(wp) -> tuple[int, int] | None:
    """Return the CUDA toolkit version [major, minor] of the Warp build, or None."""
    get_version = getattr(wp, "get_cuda_toolkit_version", None)
    if get_version is None:
        return None
    try:
        version = get_version()
        if not version:
            return None
        return int(version[0]), int(version[1])
    except Exception:  # noqa: BLE001 - an old or broken Warp
        return None


def _warp_build(wp) -> str:
    """Return the name of the Warp build: its version and its CUDA toolkit."""
    version = getattr(wp, "__version__", None)
    name = f"NVIDIA Warp {version}" if version else "the NVIDIA Warp build"
    toolkit = _warp_toolkit(wp)
    if toolkit is None:
        return name
    return f"{name} (CUDA {toolkit[0]}.{toolkit[1]})"


def _warp_capability(wp) -> tuple[int, int] | None:
    """Return the compute capability (major, minor) of the CUDA device, or None."""
    get_device = getattr(wp, "get_cuda_device", None)
    arch = None
    if get_device is not None:
        try:
            arch = getattr(get_device(), "arch", None)
        except Exception:  # noqa: BLE001 - no CUDA context
            arch = None
    if isinstance(arch, int) and not isinstance(arch, bool) and arch > 0:
        return divmod(arch, 10)
    try:
        import torch

        capability = torch.cuda.get_device_capability()
        return int(capability[0]), int(capability[1])
    except Exception:  # noqa: BLE001 - no device, or an old PyTorch
        return None


def _warp_archs(wp) -> list[int]:
    """Return the compute capabilities that the Warp build supports, lowest first."""
    get_archs = getattr(wp, "get_cuda_supported_archs", None)
    archs = []
    if get_archs is not None:
        try:
            values = get_archs()
        except Exception:  # noqa: BLE001 - an old or broken Warp
            values = ()
        for value in values or ():
            try:
                arch = int(value)
            except (TypeError, ValueError):
                continue
            if arch > 0:
                archs.append(arch)
    if archs:
        return sorted(set(archs))
    # No architecture list: CUDA 13 needs sm_75 or higher (its release notes).
    toolkit = _warp_toolkit(wp)
    return [75] if toolkit is not None and toolkit[0] >= 13 else []


def _warp_cu12_advice(arch: int | None = None) -> str:
    """Return what to install when the Warp build cannot run on a GPU below *arch* (compute capability, or None)."""
    below = f" for GPUs below sm_{arch}" if arch is not None else ""
    return ("Install the CUDA 12 build of Warp (a +cu12 wheel) from the NVIDIA release page "
            f"(https://github.com/NVIDIA/warp/releases){below}.")


def _warp_capability_name(capability: tuple[int, int]) -> str:
    """Return the plain name of a compute capability: ``compute capability 6.1 (sm_61)``."""
    major, minor = capability
    return f"compute capability {major}.{minor} (sm_{major}{minor})"


def _exception_summary(exc: BaseException) -> str:
    """Return the type and the first message line of *exc*, without absolute paths."""
    text = str(exc).strip()
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    # Remove absolute paths (Windows drive paths, UNC paths and POSIX paths).
    line = re.sub(r"[A-Za-z]:[\\/][^\s'\"()]*", "", line)
    line = re.sub(r"\\\\[^\s'\"()]+", "", line)
    line = re.sub(r"(?<![\w.])/[^\s'\"()]+", "", line)
    line = " ".join(line.split())
    if len(line) > 200:
        line = line[:197].rstrip() + "..."
    name = type(exc).__name__
    return f"{name}: {line}" if line else name


def _warp_arch_check(wp) -> tuple[bool | None, str | None]:
    """Return (Warp can run, reason) from the architecture list of the Warp build.

    Warp compiles its kernels for the architectures of
    ``wp.get_cuda_supported_archs()``. A device at or above the lowest one can
    run them; a device below it cannot (a CUDA 13 build needs sm_75 or
    higher). Without a list or without the device architecture the answer is
    (None, None): the caller launches one tiny kernel instead.
    """
    archs = _warp_archs(wp)
    capability = _warp_capability(wp)
    if not archs or capability is None:
        return None, None
    if capability[0] * 10 + capability[1] >= archs[0]:
        return True, None
    reason = (f"NVIDIA Warp cannot run on this GPU: {_warp_capability_name(capability)} is below "
              f"sm_{archs[0]}, the lowest architecture of {_warp_build(wp)}. {_warp_cu12_advice(archs[0])}")
    return False, reason


def _warp_launch_check(wp) -> str | None:
    """Launch one tiny Warp kernel; return a reason if it fails, or None if it runs.

    This is the fallback when the architecture list does not decide. The
    result is cached with the other Warp answers (see :func:`_check_warp`).
    """
    try:
        @wp.kernel
        def check(x: wp.array(dtype=wp.int32)):
            i = wp.tid()
            x[i] = i

        get_device = getattr(wp, "get_cuda_device", None)
        device = get_device() if get_device is not None else "cuda:0"
        array = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(check, dim=1, inputs=[array], device=device)
        wp.synchronize_device(device)
    except Exception as exc:  # noqa: BLE001 - the launch is the check
        capability = _warp_capability(wp)
        where = f" on {_warp_capability_name(capability)}" if capability is not None else ""
        archs = _warp_archs(wp)
        advice = _warp_cu12_advice(archs[0] if archs else None)
        return (f"NVIDIA Warp cannot run{where}: the first kernel launch failed "
                f"({_exception_summary(exc)}). The build is {_warp_build(wp)}. {advice}")
    return None


def _check_warp() -> tuple[bool, str | None]:
    """Return (available, reason) for the Warp kernels; the test runs once per process.

    Warp is available when it has a CUDA device and its build can run on it.
    The build must support the compute capability of the device (see
    :func:`_warp_arch_check`): the PyPI CUDA 13 build needs sm_75 or higher,
    so it cannot run on a Pascal or Volta GPU. When the architecture list does
    not decide, one tiny kernel launch does (see :func:`_warp_launch_check`).
    The reason names the device, the build and what to install.
    """
    global _warp_status
    ok, reason = _check()
    if not ok:
        return False, reason
    with _lock:
        if _warp_status is not None:
            return _warp_status
        import torch

        if torch.version.hip is not None:
            reason = "NVIDIA Warp needs CUDA, and PyTorch uses ROCm."
        elif importlib.util.find_spec("warp") is None:
            reason = "NVIDIA Warp is not installed (pip install warp-lang)."
        else:
            try:
                import warp as wp

                wp.config.log_level = getattr(wp, "LOG_WARNING", wp.config.log_level)
                wp.init()
                if not wp.is_cuda_available():
                    reason = "NVIDIA Warp finds no CUDA device."
                else:
                    can_run, reason = _warp_arch_check(wp)
                    if can_run is None:
                        reason = _warp_launch_check(wp)
            except Exception as exc:  # noqa: BLE001 - a broken installation
                reason = f"NVIDIA Warp cannot be initialised ({type(exc).__name__})."
        _warp_status = (reason is None, reason)
        return _warp_status


def warp_available() -> bool:
    """Return True if the Warp kernels can run on this machine.

    Warp needs NVIDIA Warp with a CUDA device and a Warp build that can run
    on the compute capability of the device (see :func:`_check_warp`).
    """
    return _check_warp()[0]


def _tenuon_record_current(record) -> bool:
    """Return True when *record* has the capability set, GPU, Ventorum version and check suite of this process."""
    from ventorum.gpu import tenuon_support
    from ventorum.gpu.tenuon_parity import CHECK_SUITE_VERSION
    from ventorum.utils.tenuon_parity_store import ventorum_version

    return (isinstance(record, dict)
            and record.get("capabilities") == tenuon_support.tenuon_capabilities()
            and record.get("gpu") == tenuon_support.tenuon_metadata().get("gpu")
            and record.get("ventorum_version") == ventorum_version()
            and record.get("check_suite") == CHECK_SUITE_VERSION)


def _tenuon_record() -> dict | None:
    """Return the Tenuon GPU parity record that applies in this process, or None.

    The newest record applies. The record of the last check of this process
    (in its memory) is newer than the profile that the process loaded, also
    when the write of the profile failed. Then comes the record of the active
    machine profile when it has the keys of this process (see
    :func:`_tenuon_record_current`), and then a matching record in
    ``tenuon_parity.json``. If there is no matching record, the stale record
    of the profile is returned.
    """
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import profile as prof

    newest = tenuon_parity.record_from_parity_file(memory_only=True)
    if newest is not None:
        return newest
    record = prof.tuned_setting("gpu", "tenuon", default=None)
    if _tenuon_record_current(record):
        return record
    other = tenuon_parity.record_from_parity_file()
    if isinstance(other, dict):
        return other
    return record if isinstance(record, dict) else None


def _tenuon_record_state() -> tuple[str, str | None, dict | None]:
    """Return (state, reason, record) of the Tenuon parity record of this machine.

    The states are ``"ok"`` (a valid ok record), ``"missing"`` (no record),
    ``"stale"`` (another capability set, GPU, Ventorum version or check
    suite, or a record without the last two keys), ``"failed"`` (a recorded
    failed parity check) and ``"unavailable"`` (Tenuon cannot run).
    """
    from ventorum.gpu import tenuon_support

    ok, reason = tenuon_available()
    if not ok:
        return "unavailable", f"Tenuon cannot run: {reason}", None
    record = _tenuon_record()
    if record is None:
        return ("missing", "Tenuon is not chosen: there is no Tenuon parity record of this machine and GPU "
                "(in the machine profile or in tenuon_parity.json).", None)
    meta = tenuon_support.tenuon_metadata()
    if record.get("capabilities") != tenuon_support.tenuon_capabilities():
        return "stale", "Tenuon is not chosen: the parity record is for another Tenuon capability set.", record
    if record.get("gpu") != meta.get("gpu"):
        return "stale", "Tenuon is not chosen: the parity record is for another GPU.", record
    from ventorum.gpu.tenuon_parity import CHECK_SUITE_VERSION, FAMILIES
    from ventorum.utils.tenuon_parity_store import ventorum_version

    if record.get("ventorum_version") != ventorum_version() or record.get("check_suite") != CHECK_SUITE_VERSION:
        return ("stale", "Tenuon is not chosen: the parity record is from another Ventorum version or "
                "parity check suite.", record)
    families = record.get("families")
    if not isinstance(families, dict) or not all(families.get(name) is True for name in FAMILIES):
        return "failed", "Tenuon is not chosen: the parity check of this machine is incomplete or failed.", record
    if record.get("parity") != "ok":
        return "failed", "Tenuon is not chosen: the parity check of this machine failed.", record
    return "ok", None, record


def _tenuon_record_status() -> tuple[bool, str | None, dict | None]:
    """Return (valid, reason, record) of the GPU parity record for the installed Tenuon."""
    state, reason, record = _tenuon_record_state()
    return state == "ok", reason, record


def _tenuon_failure_detail(record: dict | None) -> str:
    """Return the measured errors of a failed Tenuon parity record, or an empty string."""
    if not isinstance(record, dict):
        return ""
    errors = record.get("errors")
    if isinstance(errors, list) and errors:
        return "; ".join(str(e) for e in errors[:5])
    worst = record.get("worst")
    if isinstance(worst, dict) and worst:
        parts = []
        for family, item in list(worst.items())[:5]:
            if isinstance(item, dict) and "rel" in item:
                parts.append(f"{family} {item.get('case', '')}: relative error {item['rel']:.3e} "
                             f"over tolerance {item.get('tolerance', 1.0):.1e}")
        return "; ".join(parts)
    return ""


def _tenuon_record_place(record: dict | None) -> tuple[str, str]:
    """Return (place of the GPU parity record *record*, how to check again) for a refusal text."""
    from ventorum.hardware import profile as prof
    from ventorum.utils import tenuon_parity_store as store

    if isinstance(record, dict) and prof.tuned_setting("gpu", "tenuon", default=None) == record:
        return store.place_text("profile")
    return store.place_text(store.entry_place("gpu", record))


def check_tenuon_parity(families=None, device=None, record: bool = True) -> dict:
    """Run the fixed Tenuon parity check on the GPU and record its result in the machine profile.

    Parameters
    ----------
    families : sequence of str or None, optional
        Kernel families to check (subset of :data:`ventorum.gpu.tenuon_parity.FAMILIES`);
        None checks all families. A partial check that passes is not
        recorded: a complete record stays as it is. A partial check that
        fails is recorded, and Tenuon stops.
    device : str, torch.device or None, optional
        PyTorch device of the cases. None uses the GPU of the lattice
        pipelines (``"cuda:0"``), also when another CUDA device is current.
        A check on another GPU is not recorded: the record belongs to the
        GPU of the lattice pipelines, and its name is a key of the record.
    record : bool, optional
        If True (default), write the parity record to ``settings.gpu.tenuon``
        of the active machine profile, or to ``tenuon_parity.json`` in the
        configuration folder when no profile is active.

    Returns
    -------
    dict
        The parity report (``ok``, ``worst``, ``errors``, ``tolerances``,
        ``version``, ``device``, ``gpu``, ``capabilities`` and the case
        details).
    """
    from ventorum.gpu import tenuon_parity

    report = tenuon_parity.check_tenuon_parity(families=families, device=device)
    if record:
        tenuon_parity.record_tenuon_parity(report)
    return report


def _ensure_manual_tenuon_selection() -> None:
    """Check a manual Tenuon selection and run the parity check when the record is missing or stale.

    Raises
    ------
    ValueError
        If Tenuon cannot run or its parity check fails. The message gives
        the reason or the measured errors. For a failed check it also names
        the place of the record and how to run the check again.
    """
    ok, reason = tenuon_available()
    if not ok:
        raise ValueError(f"The Tenuon kernels cannot run: {reason}")
    state, reason, record = _tenuon_record_state()
    checked = False
    if state in ("missing", "stale"):
        from ventorum.utils.tenuon_parity_store import check_lock

        with check_lock:
            # Another thread can have run the check while this thread waited.
            state, reason, record = _tenuon_record_state()
            if state in ("missing", "stale"):
                check_tenuon_parity(record=True)
                checked = True
                state, reason, record = _tenuon_record_state()
    if state == "failed":
        # Only a check that failed gets the failure text with the errors of its record.
        detail = _tenuon_failure_detail(record)
        if detail:
            place, how = _tenuon_record_place(record)
            if checked:
                raise ValueError(f"The Tenuon parity check failed: {detail}. The result is saved {place}; "
                                 f"a later selection is refused without a new check. To check again, {how}.")
            date = record.get("date") or "an unknown date"
            raise ValueError(f"The Tenuon parity check failed on {date} (a saved record of this machine and GPU "
                             f"{place}; no new check ran): {detail}. To check again, {how}.")
    if state != "ok":
        raise ValueError(reason or "The Tenuon kernels cannot be used.")


def set_kernel_backend(name: str) -> None:
    """Select the kernel backend of the GPU pipelines: ``"auto"``, ``"warp"``, ``"torch"`` or ``"tenuon"``.

    Tenuon is an optional GPU kernel set. A manual ``"tenuon"`` selection
    (also through ``VENTORUM_GPU_KERNELS=tenuon``, which runs the check on
    first use) runs the parity check once when there is no valid parity
    record for the installed Tenuon capability set and this GPU, records the
    result in the active profile or in ``tenuon_parity.json``, and refuses
    with the measured errors when the check fails. A matching failed record
    is reused: the refusal then gives the date of the record, its place and
    how to run the check again.

    Raises
    ------
    ValueError
        If *name* is not known, if it is ``"warp"`` and Warp cannot run, or
        if it is ``"tenuon"`` and Tenuon cannot run or its parity check fails.
    """
    global _kernels
    key = str(name).strip().lower()
    if key not in KERNEL_BACKENDS:
        raise ValueError(f"Unknown kernel backend {name!r}; use one of {KERNEL_BACKENDS}.")
    if key == "warp" and not warp_available():
        raise ValueError(f"The Warp kernels cannot run: {_check_warp()[1]}")
    if key == "tenuon":
        _ensure_manual_tenuon_selection()
    _kernels = key


def get_kernel_backend() -> str:
    """Return the kernel backend setting: ``"auto"``, ``"warp"``, ``"torch"`` or ``"tenuon"``."""
    return _kernels


def _preferred_backend() -> str | None:
    """Return the selected backend (``"auto"`` resolved), or None without a GPU."""
    if not _check()[0]:
        return None
    if _kernels == "tenuon":
        # A manual selection through set_kernel_backend or VENTORUM_GPU_KERNELS
        # runs the parity check on first use and refuses when the check fails.
        _ensure_manual_tenuon_selection()
        return "tenuon"
    if _kernels != "auto":
        if _kernels == "warp" and not warp_available():
            return "torch"
        return _kernels
    from ventorum.hardware.profile import tuned_gpu_kernels, tuned_setting

    tuned = tuned_gpu_kernels(get_precision(), tuned_setting("gpu", "kernels", default=None))
    if tuned == "tenuon":
        ok, _, _ = _tenuon_record_status()
        if ok:
            return "tenuon"
        return "warp" if warp_available() else "torch"
    if tuned == "torch" or (tuned == "warp" and warp_available()):
        return tuned
    return "warp" if warp_available() else "torch"


def kernel_backend(family: str = "lattice") -> str | None:
    """Return the backend of the kernels of *family*: ``"warp"``, ``"torch"``, ``"tenuon"`` or None.

    *family* is one of :data:`KERNEL_FAMILIES`. The result is the selected
    backend (see :func:`set_kernel_backend`) when *family* has kernels in
    it; else the other backend when it can run and *family* has kernels in
    it; else None (the family runs on the CPU). Tenuon has kernels in the
    families of :data:`TENUON_FAMILIES`; the ring family uses Warp or
    PyTorch when Tenuon is selected. A Tenuon choice of the tuner applies to
    the families of :data:`TUNED_TENUON_FAMILIES`; the panel3d family uses
    Tenuon only after a manual selection.
    """
    if family not in KERNEL_FAMILIES:
        raise ValueError(f"Unknown kernel family {family!r}; use one of {KERNEL_FAMILIES}.")
    first = _preferred_backend()
    if first is None:
        return None
    if first == "tenuon":
        if family in (TENUON_FAMILIES if _kernels == "tenuon" else TUNED_TENUON_FAMILIES):
            return "tenuon"
        first = "warp" if warp_available() else "torch"
    for name in (first, "warp" if first == "torch" else "torch"):
        if name == "torch" and family in TORCH_FAMILIES:
            return name
        if name == "warp" and warp_available():
            return name
    return None


def available() -> bool:
    """Return True if the GPU pipelines can run on this machine (PyTorch has a GPU)."""
    return _check()[0]


def unavailable_reason() -> str | None:
    """Return why the GPU pipelines cannot run, or None if they can."""
    return _check()[1]


def has_kernels(family: str) -> bool:
    """Return False if a GPU can run and no backend that can run has the kernels of *family*.

    *family* is one of :data:`KERNEL_FAMILIES`. Without a GPU the result is
    True: :func:`available` gives the answer then. A family runs on the GPU
    when ``available() and has_kernels(family)``.
    """
    if family not in KERNEL_FAMILIES:
        raise ValueError(f"Unknown kernel family {family!r}; use one of {KERNEL_FAMILIES}.")
    if family in TORCH_FAMILIES or not _check()[0]:
        return True
    return warp_available()


def kernels_reason(family: str) -> str | None:
    """Return why the kernels of *family* cannot run (see :func:`has_kernels`), or None if they can."""
    if has_kernels(family):
        return None
    return f"The {family} kernels need NVIDIA Warp ({_check_warp()[1]}); this family has no PyTorch kernels."


def set_device(name: str) -> None:
    """Select where the lattice solvers run: ``"auto"``, ``"cpu"`` or ``"gpu"``.

    Raises
    ------
    ValueError
        If *name* is not known, or if it is ``"gpu"`` and the GPU pipelines
        cannot run (the message gives the reason).
    """
    global _device
    key = str(name).strip().lower()
    if key not in DEVICES:
        raise ValueError(f"Unknown device {name!r}; use one of {DEVICES}.")
    if key == "gpu":
        ok, reason = _check(force=True)
        if not ok:
            raise ValueError(f"The GPU pipelines cannot run: {reason}")
    _device = key


def get_device() -> str:
    """Return the device setting: ``"auto"``, ``"cpu"`` or ``"gpu"``."""
    return _device


def set_precision(name: str) -> None:
    """Select the arithmetic of the GPU pipelines: ``"auto"``, ``"float32"`` or ``"float64"``."""
    global _precision
    key = str(name).strip().lower()
    if key not in PRECISIONS:
        raise ValueError(f"Unknown precision {name!r}; use one of {PRECISIONS}.")
    _precision = key


def get_precision() -> str:
    """Return the precision of the GPU pipelines: ``"float32"`` or ``"float64"`` (``"auto"`` resolved).

    With ``"auto"``, the result is the precision stored in the machine
    profile (key ``"gpu"``, ``"precision"``; the tuner stores the precision
    of its run), or :data:`AUTO_PRECISION` (``"float32"``) when the profile
    has no valid value. A profile tuned with ``VENTORUM_GPU_PRECISION``
    float64 therefore makes ``"auto"`` float64.
    """
    if _precision != "auto":
        return _precision
    from ventorum.hardware.profile import tuned_setting

    tuned = tuned_setting("gpu", "precision", default=None)
    return tuned if tuned in ("float32", "float64") else AUTO_PRECISION


def min_work(family: str = "vlm") -> float:
    """Return the smallest work (horseshoe evaluations) for which ``"auto"`` uses the GPU.

    *family* is the solver: ``"vlm"``, ``"linear"`` or ``"nonlinear"``.
    """
    from ventorum.hardware.profile import tuned_setting

    if family not in FAMILIES:
        raise ValueError(f"Unknown solver family {family!r}; use one of {FAMILIES}.")
    tuned = tuned_setting("gpu", "min_work", default=None)
    value = tuned.get(family) if isinstance(tuned, dict) else None
    if value is None:
        return DEFAULT_MIN_WORK[family]
    try:
        work = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        work = math.nan
    if not math.isfinite(work):
        _warn_once(f"min_work.{family}", f"The machine profile value gpu.min_work.{family} = {value!r} is not "
                   f"a finite number; Ventorum uses the default {DEFAULT_MIN_WORK[family]:g}.")
        return DEFAULT_MIN_WORK[family]
    return work


def min_cases(family: str = "vlm") -> int:
    """Return the smallest batch (cases) for which ``"auto"`` uses the GPU without a cost model."""
    from ventorum.hardware.profile import tuned_setting

    if family not in FAMILIES:
        raise ValueError(f"Unknown solver family {family!r}; use one of {FAMILIES}.")
    tuned = tuned_setting("gpu", "min_cases", default=None)
    value = tuned.get(family) if isinstance(tuned, dict) else None
    if value is None:
        return DEFAULT_MIN_CASES[family]
    try:
        cases = None if isinstance(value, bool) else int(value)
    except (TypeError, ValueError, OverflowError):
        cases = None
    if cases is None:
        _warn_once(f"min_cases.{family}", f"The machine profile value gpu.min_cases.{family} = {value!r} is not "
                   f"a finite number; Ventorum uses the default {DEFAULT_MIN_CASES[family]}.")
        return DEFAULT_MIN_CASES[family]
    return cases


def _interp_loglog(xs, ys, x: float) -> float:
    """Return the power-law interpolation of the table (xs, ys) at x (end slopes outside the table)."""
    import math

    pts = sorted(zip(xs, ys))
    if len(pts) == 1:
        return float(pts[0][1])
    lx = math.log(max(float(x), 1.0))
    for i in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        if lx <= math.log(x1) or i == len(pts) - 2:
            a0, a1 = math.log(x0), math.log(x1)
            b0, b1 = math.log(max(y0, 1e-12)), math.log(max(y1, 1e-12))
            return math.exp(b0 + (b1 - b0) * (lx - a0) / (a1 - a0))
    return float(pts[-1][1])


def _valid_times(table, n_rows: int) -> bool:
    """Return True if *table* is a valid time table of a cost model (see :func:`cost_model`)."""
    if not isinstance(table, dict):
        return False
    ks, ts = table.get("k"), table.get("t")
    if not isinstance(ks, list) or len(ks) < 2 or not isinstance(ts, list) or len(ts) != n_rows:
        return False
    try:
        if any(not math.isfinite(float(k)) for k in ks):
            return False
        if int(ks[0]) != 1 or any(float(b) <= float(a) for a, b in zip(ks, ks[1:])):
            return False
        return all(isinstance(row, list) and len(row) == len(ks)
                   and all(math.isfinite(float(t)) and float(t) > 0.0 for t in row)
                   for row in ts)
    except (TypeError, ValueError, OverflowError):
        return False


@lru_cache(maxsize=1)
def _check_model_gpu(name: str) -> None:
    """Check the GPU name at first use of a cost model for this device."""
    import torch

    current = torch.cuda.get_device_name(0)
    if name != current:
        _warn_once("model.gpu_name",
                   f"The profile cost model is for {name}, but the current GPU is {current}. "
                   "Ventorum still uses the model. Run ventorum-tune again.")


def cost_model(family: str):
    """Return the tuned cost model of *family* for the GPU precision, or None.

    The tuner writes the model to the machine profile (key ``"gpu"``,
    ``"model"``, family, precision): ``"n"`` is a list of panel counts, and
    ``"cpu"`` and ``"gpu"`` each hold ``"k"`` (batch sizes, cases, the first
    one 1) and ``"t"`` (``t[i][j]``: the time [s] of a batch of ``k[j]``
    cases on the lattice of ``n[i]`` panels). An entry that does not have
    this form is ignored. The ``"panel3d"`` family instead reads
    ``gpu.panel3d.<precision>``. Its ``cpu`` and ``gpu`` lists contain cold
    single-configuration times [s] at each count in ``n``. It also stores
    ``winner`` per size and ``crossover_panels`` (None if the CPU wins).
    """
    from ventorum.hardware.profile import tuned_setting

    precision = get_precision()
    if family == "panel3d":
        model = tuned_setting("gpu", "panel3d", precision, default=None)
        if not _valid_panel3d_model(model):
            return None
    else:
        model = tuned_setting("gpu", "model", family, precision, default=None)
    if model is None:
        return None
    if family != "panel3d" and not _valid_lattice_model(model):
        # A model that the dispatch cannot use (for example a repeated panel
        # count, which divides by zero in the interpolation) is ignored: the
        # dispatch uses the built-in rule.
        _warn_once(f"model.{family}.{precision}",
                   f"The GPU cost model gpu.model.{family}.{precision} of the machine profile is not valid "
                   "(it needs finite, strictly increasing panel counts n >= 1 and finite, positive times); "
                   "Ventorum ignores it and uses the built-in dispatch rule. Run ventorum-tune again.")
        return None
    name = tuned_setting("gpu", "name", default=None)
    # The name check needs PyTorch. It runs when PyTorch is loaded, and the
    # device decision loads it only for a GPU decision: a CPU decision must
    # not pay the import (see use_gpu).
    if isinstance(name, str) and name and "torch" in sys.modules and available():
        _check_model_gpu(name)
    return model


def _valid_lattice_model(model) -> bool:
    """Return True for a lattice cost model with finite, strictly increasing ``n`` and valid time tables."""
    if not isinstance(model, dict) or not isinstance(model.get("n"), list) or not model["n"]:
        return False
    ns = model["n"]
    try:
        if any(isinstance(n, bool) or not math.isfinite(float(n)) or float(n) < 1.0 for n in ns):
            return False
        if any(float(b) <= float(a) for a, b in zip(ns, ns[1:])):
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    return all(_valid_times(model.get(dev), len(ns)) for dev in ("cpu", "gpu"))


def _valid_panel3d_model(model) -> bool:
    """Return True for a finite, ordered panel timing table in seconds."""
    if not isinstance(model, dict) or not isinstance(model.get("n"), list) or not model["n"]:
        return False
    ns = model["n"]
    try:
        if any(not math.isfinite(float(n)) or float(n) < 1.0 for n in ns):
            return False
        if any(float(b) <= float(a) for a, b in zip(ns, ns[1:])):
            return False
        for dev in ("cpu", "gpu"):
            ts = model.get(dev)
            if not isinstance(ts, list) or len(ts) != len(ns):
                return False
            if any(not math.isfinite(float(t)) or float(t) <= 0.0 for t in ts):
                return False
        winners = model.get("winner")
        if not isinstance(winners, list) or len(winners) != len(ns) or any(w not in ("cpu", "gpu") for w in winners):
            return False
        cross = model.get("crossover_panels")
        return cross is None or (math.isfinite(float(cross)) and float(cross) >= 1.0)
    except (TypeError, ValueError, OverflowError):
        return False

def cpu_lu() -> str:
    """Return the tuned CPU LU backend: "scipy" or "torch".

    Reads from the profile key "panel3d.cpu_lu" (or "gpu.panel3d.cpu_lu").
    If PyTorch is not available, or without a matching profile entry,
    returns "scipy".

    Returns
    -------
    str
        "scipy" or "torch".
    """
    from ventorum.hardware.profile import tuned_setting

    choice = tuned_setting("panel3d", "cpu_lu", default=None)
    if choice is None:
        choice = tuned_setting("gpu", "panel3d", "cpu_lu", default=None)
    if choice == "torch":
        if importlib.util.find_spec("torch") is None:
            return "scipy"
        return "torch"
    return "scipy"



def estimate_time(model: dict, device: str, n_panels: int, n_cases: int) -> float:
    """Return the estimated time [s] of a batch of *n_cases* on a lattice of *n_panels* panels on *device*.

    A power law in the panel count between the panel counts of the model,
    and linear in the cases between its batch sizes. Outside the model, the
    end slopes continue. Panel tables contain single-configuration times:
    each configuration counts one assembly, factorization and evaluation.
    """
    table = model[device]
    if isinstance(table, list):
        return _interp_loglog(model["n"], table, n_panels) * max(int(n_cases), 1)
    ks = [float(k) for k in table["k"]]
    ts = [_interp_loglog(model["n"], [float(row[j]) for row in table["t"]], n_panels) for j in range(len(ks))]
    K = max(float(n_cases), 1.0)
    j = 0
    while j < len(ks) - 2 and K > ks[j + 1]:
        j += 1
    slope = max((ts[j + 1] - ts[j]) / (ks[j + 1] - ks[j]), 0.0)
    return ts[j] + slope * (K - ks[j])


def _use_gpu_panel3d(work: float, n_configs: int, n_panels: int | None, return_reason: bool):
    """Select the panel device from its profile or its fixed panel crossover."""
    import math

    configs = max(int(n_configs), 1)
    n = int(n_panels) if n_panels is not None else math.sqrt(max(work, 0.0) / configs)
    model = cost_model("panel3d")
    if model is not None:
        t_gpu = estimate_time(model, "gpu", n, configs)
        t_cpu = estimate_time(model, "cpu", n, configs)
        decision = t_gpu * (1.0 + PANEL3D_MIN_GAIN) < t_cpu
        if not return_reason:
            return decision
        return decision, (f"auto: profile gpu.panel3d.{get_precision()}, {configs} configuration(s): "
                          f"GPU {t_gpu * 1e3:.1f} ms, CPU {t_cpu * 1e3:.1f} ms; "
                          f"GPU {'passes' if decision else 'fails'} the 5 % gain gate")
    decision = n >= DEFAULT_PANEL3D_CROSSOVER
    if not return_reason:
        return decision
    return decision, (f"auto: panel3d default, {n:g} panels {'>=' if decision else '<'} "
                      f"crossover {DEFAULT_PANEL3D_CROSSOVER} panels")


def _body_seconds(body_work: float) -> tuple[float, float]:
    """Return the CPU and GPU time [s] of *body_work* body pair evaluations (see :data:`BODY_SECONDS`)."""
    return (BODY_SECONDS["cpu"][0] + BODY_SECONDS["cpu"][1] * body_work,
            BODY_SECONDS["gpu"][0] + BODY_SECONDS["gpu"][1] * body_work)


def use_gpu(
    work: float,
    family: str = "vlm",
    n_cases: int = 1,
    n_panels: int | None = None,
    return_reason: bool = False,
    *,
    body_work: float = 0.0,
) -> bool | tuple[bool, str]:
    """Return True if a solve of the solver *family* runs on the GPU.

    *work* is the work of the solve (see
    :func:`ventorum.gpu.pipeline.work_estimate`), *n_cases* its number of
    cases and *n_panels* the panel count of its lattice. With the ``"auto"``
    device, a tuned cost model of the machine (:func:`cost_model`) compares
    the estimated times; without one, the lattice work and case thresholds
    or the fixed panel crossover decide. *body_work* is the body pair work of
    a ground-effect solve (:func:`ventorum.gpu.pipeline.body_work_estimate`):
    its measured time is added to both estimates of the cost model, and
    without a cost model a body case uses :data:`BODY_GROUND_CROSSOVER`
    instead of the work threshold.

    Parameters
    ----------
    work : float
        Work estimate of the solve: the number of horseshoe evaluations
        (dimensionless count). For ``"panel3d"``, configurations times
        solved panels squared (dimensionless count).
    family : str, optional
        Solver family: ``"vlm"`` (default), ``"linear"``, ``"nonlinear"``
        or ``"panel3d"``. The panel family compares cold solve costs with a
        5 % GPU gain gate. Its default is a fixed crossover in panel count.
    n_cases : int, optional
        Number of cases of the solve (default 1). For ``"panel3d"``, the
        number of distinct configurations, each assembled and factorized once.
    n_panels : int or None, optional
        Panel count of the lattice. None disables the cost model, and the
        built-in rule decides. The panel family can recover its panel count
        from *work* and the configuration count when this argument is None.
    return_reason : bool, optional
        If False (default), return only the decision. If True, return the
        tuple ``(use, reason)``.
    body_work : float, optional
        Body pair evaluations of a ground-effect batch (default 0, no
        bodies). Only the lattice families use it.

    Returns
    -------
    use : bool
        True if the solve runs on the GPU. This is the only return value
        when *return_reason* is False.
    reason : str
        One plain sentence that gives the reason of the decision, for
        example ``"auto: GPU cost model 3.1 ms < CPU 9.4 ms"`` or
        ``"device setting is cpu"``. A CPU decision of the cost model adds
        ``"; GPU availability not checked"``: it does not import PyTorch to
        ask for the GPU. A body case names its body work. Returned only when
        *return_reason* is True.
    """
    # The reason strings are formatted only when the caller asks for them.
    if _device == "cpu":
        return (False, _REASON_DEVICE_CPU) if return_reason else False
    kfam = _KERNEL_FAMILY.get(family, "lattice")
    if _device == "gpu":
        if available() and has_kernels(kfam):
            return (True, "device setting is gpu") if return_reason else True
        why = unavailable_reason() or kernels_reason(kfam)
        _warn_once("device.gpu", f"VENTORUM_DEVICE=gpu requested a GPU, but Ventorum uses the CPU. {why}")
        return (False, f"GPU requested but unavailable: {why}") if return_reason else False
    if family == "panel3d":
        if not available() or not has_kernels(kfam):
            why = unavailable_reason() or kernels_reason(kfam)
            return (False, f"GPU is not available: {why}") if return_reason else False
        return _use_gpu_panel3d(work, n_cases, n_panels, return_reason)
    # The cost model decides first: it reads the machine profile and needs no
    # PyTorch import. When it keeps the solve on the CPU, do not import
    # PyTorch or Warp to ask whether the GPU can run (that import is the
    # largest part of a first solve).
    model = cost_model(family) if n_panels is not None else None
    if model is not None:
        l_gpu = estimate_time(model, "gpu", n_panels, n_cases)
        l_cpu = estimate_time(model, "cpu", n_panels, n_cases)
        # The body terms are outside the cost model: add their measured time.
        body_cpu, body_gpu = _body_seconds(body_work) if body_work > 0 else (0.0, 0.0)
        t_gpu = l_gpu + body_gpu
        t_cpu = l_cpu + body_cpu
        if t_gpu >= t_cpu:
            if not return_reason:
                return False
            if body_work <= 0:
                return False, (f"auto: GPU cost model {t_gpu * 1e3:.1f} ms >= CPU {t_cpu * 1e3:.1f} ms; "
                               "GPU availability not checked")
            return False, (f"auto: GPU cost model {l_gpu * 1e3:.1f} ms + body {body_gpu * 1e3:.1f} ms "
                           f"({body_work:.0f} pairs) >= CPU cost model {l_cpu * 1e3:.1f} ms + body "
                           f"{body_cpu * 1e3:.1f} ms; GPU availability not checked")
        if not available() or not has_kernels(kfam):
            why = unavailable_reason() or kernels_reason(kfam)
            return (False, f"GPU is not available: {why}") if return_reason else False
        if not return_reason:
            return True
        if body_work <= 0:
            return True, f"auto: GPU cost model {t_gpu * 1e3:.1f} ms < CPU {t_cpu * 1e3:.1f} ms"
        return True, (f"auto: GPU cost model {l_gpu * 1e3:.1f} ms + body {body_gpu * 1e3:.1f} ms "
                      f"({body_work:.0f} pairs) < CPU cost model {l_cpu * 1e3:.1f} ms + body "
                      f"{body_cpu * 1e3:.1f} ms")
    if not available() or not has_kernels(kfam):
        why = unavailable_reason() or kernels_reason(kfam)
        return (False, f"GPU is not available: {why}") if return_reason else False
    mw = min_work(family)
    mc = min_cases(family)
    note = f" (body work {body_work:.0f} pairs)" if body_work > 0 else ""
    if body_work > 0 and n_panels is not None and n_cases < mc:
        # A body-ground case has a higher crossover than the lattice rule
        # (measured): the body terms have a large fixed cost on the GPU.
        decision = n_panels >= BODY_GROUND_CROSSOVER
        if not return_reason:
            return decision
        return decision, (f"auto: body in ground effect, {n_panels} panels "
                          f"{'>=' if decision else '<'} body crossover {BODY_GROUND_CROSSOVER}{note}")
    decision = work >= mw or n_cases >= mc
    if not return_reason:
        return decision
    if work >= mw:
        return decision, f"auto: work {work:.0f} >= min_work {mw:.0f}{note}"
    if n_cases >= mc:
        return decision, f"auto: {n_cases} cases >= min_cases {mc}{note}"
    return decision, f"auto: work {work:.0f} < min_work {mw:.0f} and {n_cases} cases < min_cases {mc}{note}"


def info() -> dict:
    """Return the GPU settings and the GPU of this machine (for reports and agent tools).

    A manual Tenuon selection that cannot run (for example
    ``VENTORUM_GPU_KERNELS=tenuon`` without Tenuon, or a failed parity
    check) refuses every GPU solve. The report does not raise: ``kernels``
    then has the value None for each family, and the key ``kernels_reason``
    gives the reason.
    """
    ok, reason = _check()
    out = {"device": _device, "precision": get_precision(), "available": ok, "reason": reason,
           "min_work": {f: min_work(f) for f in FAMILIES}, "min_cases": {f: min_cases(f) for f in FAMILIES},
           "cost_model": {f: cost_model(f) is not None for f in (*FAMILIES, "panel3d")}}
    from ventorum.gpu import tenuon_support

    tenuon_ok, tenuon_reason = tenuon_available()
    tenuon_meta = tenuon_support.tenuon_metadata()
    from ventorum.hardware.profile import tuned_setting

    # The record that a selection uses; without a usable Tenuon, the record of the profile as it is.
    tenuon_record = _tenuon_record() if tenuon_ok else tuned_setting("gpu", "tenuon", default=None)
    out["tenuon"] = {
        "available": tenuon_ok,
        "reason": tenuon_reason,
        "version": tenuon_meta.get("version"),
        "cuda_compiled": bool(tenuon_meta.get("cuda_compiled", False)),
        "cusolver_compiled": bool(tenuon_meta.get("cusolver_compiled", False)),
        "parity": tenuon_record if isinstance(tenuon_record, dict) else None,
    }
    if ok:
        import torch

        props = torch.cuda.get_device_properties(0)
        out.update(name=props.name, memory_gb=round(props.total_memory / 1024 ** 3, 2),
                   compute_capability=f"{props.major}.{props.minor}")
        try:
            out["kernels"] = {f: kernel_backend(f) for f in KERNEL_FAMILIES}
        except (ValueError, RuntimeError) as exc:
            out["kernels"] = {f: None for f in KERNEL_FAMILIES}
            out["kernels_reason"] = str(exc)
        warp_ok, warp_reason = _check_warp()
        out["warp"] = {"available": warp_ok, "reason": warp_reason}
        if torch.version.hip is not None:
            out.update(hip=torch.version.hip, gfx_arch=getattr(props, "gcnArchName", None))
    return out
