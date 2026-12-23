# Force a kernel backend

The four kernel functions (`tensor`, `influence`, `induced`, `trefftz`) can each use another backend. Normally you leave the choice on `"auto"` and let the tuned profile decide per kernel and case size (see [Tune the machine](how_to_tune)). Force one backend only for a test or a comparison.

## Force it in Python

```python
from ventorum.aero import vortex

vortex.set_kernel_backend("cython")   # "auto", "numba", "numpy", "cython", "torch" or "tenuon"
print(vortex.get_kernel_backend())
print(vortex.kernel_backend_for("influence"))  # resolved backend of one kernel
vortex.set_kernel_backend("auto")    # restore the automatic choice
```

`set_kernel_backend` with a value other than `"auto"` applies to all kernels and overrides the profile. It raises `ValueError` when the backend is not available (for example `"cython"` without the compiled extension). With `"auto"`, `get_kernel_backend` returns the platform default, not the profile; `kernel_backend_for` returns the resolved backend of one kernel.

## Force it from the environment

Set `VENTORUM_KERNEL` before the process starts. It accepts the same values (`auto`, `numba`, `numpy`, `cython`, `torch`, `tenuon`) and selects the start value. A forced backend that is not available falls back to the default.

## Precedence

The resolver uses this order:

1. Forced backend (`set_kernel_backend` or `VENTORUM_KERNEL`): it wins for all kernels.
2. Profile: with `"auto"` and a matching profile, the entry for the kernel and the size class wins. A missing entry, or one that names an unavailable backend, falls back silently. A tuned `"tenuon"` entry is used only when the capability probe passes and the profile has a valid Tenuon parity record for the current capability set.
3. Platform default: with `"auto"` and no profile, macOS prefers Numba, then Cython, then numpy. Other systems prefer Cython, then Numba, then numpy. The default never selects PyTorch or Tenuon.

The size class comes from the panel count of the solve. One solve can mix backends (hybrid mode, for example Cython for one kernel and Numba for another).

With `"auto"` and an active profile, a solve of several cases on one lattice (for example a sweep) can evaluate the `induced` and `trefftz` kernels of these cases in one batched Numba call, also where the profile selects Cython. Each case agrees to round-off with one Cython call per case (the same bits with the Numba backend). The dispatch record then gives `"numba-batch"` (see [Results and trust](results.md)). A forced Numba backend with an active profile can also use the batched kernels; another forced backend keeps one call per case. See PL-20 in [Known performance limits](performance_limits).

## The PyTorch backend

`VENTORUM_KERNEL=torch` forces the PyTorch kernels (float64 only) for all kernel functions. `VENTORUM_TORCH_DEVICE` selects the device (`cpu`, `cuda` or `cuda:N`; default is `cuda` when a CUDA GPU is available, else `cpu`). Apple `mps` is not used because it has no float64 support. `VENTORUM_TORCH_CHUNK` sets the target number of float64 values in the largest temporary of one chunk; the results do not depend on it. On the CPU each call uses the kernel thread count and restores the previous count after it.

The tuner measures the torch backend where torch is installed and stores the device of the run in the profile. The platform default never selects it; select it in the profile or force it.

## The Tenuon backend

Tenuon is an optional kernel library for the CPU and the GPU. Install the optional extra `tenuon` to use it. It stays experimental until it ships binary wheels. Ventorum imports it lazily, on the first call of a Tenuon kernel; with Tenuon absent or not selected, every result is unchanged. The CPU part uses `ventorum.utils.tenuon` and the CPU parity record; the GPU part uses `ventorum.gpu.tenuon_support` and the separate GPU parity record. The CPU part is described here; the GPU part is in [The GPU kernel backends](#the-gpu-kernel-backends).

Tenuon is never a default. Select it with `set_kernel_backend("tenuon")` or `VENTORUM_KERNEL=tenuon`. The selection covers the lattice kernels (`tensor`, `influence`, `induced`, `trefftz`), the vortex-ring kernels and the steady wake, the relaxed-wake polyline correction, and the vector-Jacobian product kernels (`set_vjp_backend("tenuon")`). The 3D panel solver takes `PanelSolver(backend="tenuon")` or `SolverSettings(panel_backend="tenuon")`. The 2D panel solver follows the kernel backend switch and stays off by default. The bodies line velocity follows the same manual selection.

A manual Tenuon selection needs the installed package and a passed capability probe. Without a valid parity record on the machine, the selection runs the parity check once (this takes some seconds), stores the record, and refuses with `ValueError` and the measured errors when a check fails. When several threads need the first check at the same time, one thread runs it and the others wait for its record. The CPU and the GPU check select the numpy reference kernels in their own thread only: a CPU solve of another thread keeps its kernels during a check, and it waits only when it needs a record that does not exist yet. When another thread imports PyTorch for the first time in the process (for example for the first GPU solve), the Tenuon calls of a CPU solve wait until the import is complete. The record goes to the active machine profile (schema 4 and later) when one is active for this machine. Without an active profile it goes to `tenuon_parity.json` in the Ventorum configuration folder (the folder of the machine profile; see [Environment variables](environment)). Ventorum never creates a machine profile for this: `details["dispatch"]["profile"]` stays `False` for users without a profile. The file holds one entry per backend (`cpu` and `gpu`), keyed by the Tenuon version, the capability key, the machine fingerprint, the Ventorum version and the version number of the parity check suite (`CHECK_SUITE_VERSION` of `ventorum.utils.tenuon_parity` for the CPU and of `ventorum.gpu.tenuon_parity` for the GPU); the GPU entry also stores the GPU name. Every record, in the profile or in the file, holds the Ventorum version and the check-suite version. Thus a Ventorum update or a changed check suite makes a saved ok or failed record stale, and a record without these two keys (from an older Ventorum) is stale too: the next selection runs the check again, and a tuned `tenuon` entry needs a new `ventorum-tune` run or one manual selection that passes the check and writes the new record into the profile. Ventorum reads the file once at the first Tenuon selection of a process and writes it atomically with a temporary file and a rename. A missing, stale or unreadable entry is no record. If the configuration folder does not exist, Ventorum creates it for `tenuon_parity.json` only (never a machine profile). If the folder cannot be created or refuses new files, Ventorum warns once and keeps the record in memory for the process; the solve does not fail. Two limits apply on Windows. Without long path support, a write needs a configuration folder with a path of at most 228 characters: the temporary file of a write has a name of up to 30 characters. When two processes write in the same few milliseconds, one of the two writes can fail: that process warns once and keeps its record in memory, the file stays complete, and the record that is then missing in the file comes back with the next check. Windows also refuses the read of the machine profile or of the record file in the moment of a replacement; the process then tries the read again for less than 0.1 s, so that it does not use the built-in defaults until its end. The check compares every wrapped kernel family against the numpy reference kernels on small fixed inputs. All wrapped kernels run in float64 and agree with the numpy reference to round-off. The CPU lattice kernels do not use float32: Tenuon keeps the geometry in float64.

A failed check is stored too, as `parity_ok: false` with the failed checks and the reason, in the active profile or in `tenuon_parity.json`. A matching failed record is reused: the selection does not run the check again and is refused with the saved reason. Every record holds the date of its check (UTC, ISO 8601, key `date`), and the refusal from a saved record gives this date, says that no new check ran, names the place of the record and tells how to check again. To force a new check, run `ventorum-tune`, which always measures again and replaces the record (it runs also while the selection is refused), or delete `tenuon_parity.json` when no profile is active. Then start a new process: a running process keeps its failed record in memory. The last check of a process decides in that process: its record is newer than the record of the profile and of the file, also when the write failed. A failed new check (for example the one of a tuner run, or of the machine tool of the agents) thus stops Tenuon although the profile still has an older passed record, and a passed new check clears an older failed record. A tuner run that saves a profile also removes the entries of `tenuon_parity.json` that it measured again, so an older file record does not apply again when the profile is ignored (`VENTORUM_DISABLE_AUTOTUNE`) or deleted.

Two paths stay on Numba when Tenuon is selected: the steady-wake kernels with 2-D per-target core radii, and the displaced tail contour integrals of the unsteady solvers. Without Numba these paths use the numpy reference or the Python loop.

## The Cython thread paths

With OpenMP (Linux and Windows builds) the Cython kernels split their rows themselves. Without OpenMP (the default macOS build) Ventorum splits the rows into blocks and runs one kernel call per block on Python threads. Both paths give the same result. See [Known performance limits](performance_limits).

## The GPU kernel backends

The GPU pipelines have their own kernel backend switch: `ventorum.gpu.set_kernel_backend` and `VENTORUM_GPU_KERNELS` select NVIDIA Warp, PyTorch or the optional Tenuon library. The tuner selects the GPU backend after the machine parity check (Tenuon) and the lattice sweep timings; a manual `"tenuon"` selection runs the parity check once when there is no valid record. Without an active profile the GPU record goes to `tenuon_parity.json` as for the CPU part, with its own key that includes the GPU name; a failed GPU record is saved and reused in the same way. The GPU 3D panel, 2D panel and body paths and the dense LU solves use Tenuon only after a manual selection, not by a tuned choice. The CPU kernel backends above (`VENTORUM_KERNEL`) are separate. When the Tenuon GPU backend is selected, the steps it does not cover use Warp (when it can run) or PyTorch. After a manual selection of Tenuon, the Newton step solves and the large float32 direct solves use Tenuon DenseLU; a tuned Tenuon choice keeps the LU of PyTorch. The CPU kernels keep their Numba, Cython, numpy or PyTorch backends. In the CPU Tenuon path, the loads and the nonlinear Newton kernels have no Tenuon operator and use the two Numba fallbacks. See [Run solves on the GPU](how_to_gpu.md#select-the-kernel-backend).

## All variables in one place

The full table of environment variables is in [Environment variables](environment).
