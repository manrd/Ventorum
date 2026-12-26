# Run solves on the GPU

Ventorum can solve the vortex lattice and the linear and nonlinear lifting lines on a GPU that PyTorch can use: an NVIDIA GPU (CUDA) or an AMD GPU (ROCm). The GPU pipelines solve a batch of flight conditions on one lattice together (the angles of a sweep, the cases of `solve_batch`), and also single solves of large lattices. The equations, the checks and the result objects are the same as on the CPU; see [Solvers](solvers.md).

## Requirements

* A GPU that PyTorch can use, with its driver:
  * an NVIDIA GPU with a CUDA driver and the CUDA build of PyTorch, or
  * an AMD GPU with a ROCm build of PyTorch (ROCm on Linux, or the ROCm build of PyTorch for Windows). PyTorch shows a ROCm GPU as a `"cuda"` device.
* NVIDIA Warp (optional, NVIDIA GPUs only): `pip install "ventorum[gpu]"` (or `pip install warp-lang`). Without Warp, the GPU pipelines use their PyTorch kernels.
* Tenuon (optional, experimental, NVIDIA CUDA GPUs only): `pip install "ventorum[tenuon]"` installs the `tenuon` package (version 0.7 or later below 1.0) with its CUDA build. Tenuon is a third GPU kernel set beside Warp and PyTorch. Without it the GPU pipelines use Warp or PyTorch as before. On Windows the CUDA build needs the `CUDA_PATH` environment variable set to the CUDA toolkit folder before the import; without it the probe reports Tenuon as unavailable with the reason.

Check the machine:

```python
from ventorum import gpu

print(gpu.available(), gpu.unavailable_reason())
print(gpu.info())
```

Without a GPU that PyTorch can use, automatic device selection uses the CPU.

### The driver check before the PyTorch import

The import of PyTorch is the largest part of a first solve. On Windows and Linux, Ventorum therefore looks for the driver library of the GPU vendor before it imports PyTorch:

* CUDA: `nvcuda.dll` (Windows), `libcuda.so.1` or `libcuda.so` (Linux, also `/usr/lib/wsl/lib` for WSL and the driver mount of containers);
* ROCm: `amdhip64*.dll` (Windows), `libamdhip64.so*` (Linux, also `/opt/rocm/lib`).

When none of these libraries can be loaded, the GPU pipelines are unavailable with the reason `No CUDA or ROCm driver library was found; PyTorch was not imported.`, and PyTorch is not imported. A driver in an unusual place gives a false negative: set `VENTORUM_GPU_PROBE=0` to turn the check off. An explicit `VENTORUM_DEVICE=gpu` always imports PyTorch and reports what PyTorch finds. macOS keeps the PyTorch answer: the MPS device is not a GPU pipeline of Ventorum.

### NVIDIA GPUs: use a PyTorch wheel that contains your GPU

A CUDA build of PyTorch contains code only for a list of GPU architectures. The default wheels of the PyTorch index are built for the architectures of their CUDA version: a recent CUDA 13 wheel can miss older generations (for example Volta, `sm_70`, and Pascal, `sm_6x`), while the CUDA 12.6 wheel of the same PyTorch version has them. On a card without a kernel image, PyTorch shows CUDA as available, but the first kernel call fails with `no kernel image is available for execution on the device`.

Ventorum checks the architecture before it selects the GPU. When the build has no kernel for the card, the GPU pipelines are unavailable with a reason that names the compute capability and the architecture list of the build, and the solves run on the CPU. This architecture check covers the GPU pipelines and their automatic device selection (`gpu.available()`, `use_gpu`, and an explicit `VENTORUM_DEVICE=gpu`). It does not cover the explicit GPU backends that select the device themselves: an explicit `panel_backend="gpu"` for the 3D panel method, the CUDA default of `solve_viscous_batch`, and the PyTorch vortex kernel selected with `VENTORUM_TORCH_DEVICE` test the CUDA device without the architecture check. On a build without a kernel image for the card, these explicit backends fail with the low-level CUDA error `no kernel image is available for execution on the device` instead of the reason of `gpu.unavailable_reason()`. Use a PyTorch wheel whose architecture list contains the card. To see the two values:

```python
import torch

print(torch.cuda.get_arch_list())          # the architectures of the build
print(torch.cuda.get_device_capability())  # your GPU, for example (8, 9)
```

A binary image `sm_XY` runs on a card of the same major capability with an equal or higher minor one, a PTX entry `compute_XY` runs on a card of an equal or higher capability (the driver compiles it), and an architecture-specific image `sm_XYa` runs only on that exact card. Use a wheel whose list contains your card, or a PTX entry at or below it.

### AMD GPUs: use a ROCm build that contains your GPU

A ROCm build of PyTorch contains code only for a list of GPU architectures. If the architecture of your GPU is not in the list, PyTorch shows no GPU (`torch.cuda.is_available()` is `False`), and Ventorum uses the CPU. To see the list of a build and the architecture of your GPU:

```python
import torch

print(torch.cuda.get_arch_list())
print(torch.cuda.get_device_properties(0).gcnArchName)  # only when PyTorch shows a GPU
```

AMD publishes the ROCm builds of PyTorch for Windows in two lines:

* the release builds of each ROCm version, for the newer Radeon GPUs (for example, the Radeon RX 7000 series, gfx110x), and
* the builds for one family of architectures, from the AMD TheRock project. For the Radeon RX 6000 series and the Ryzen graphics of the same generation (RDNA2, gfx1030 to gfx1036), use the `gfx103X-all` package index of AMD. Install the package versions that the AMD release notes give for that index, in a separate virtual environment.

Ventorum needs no change for these builds. Install the build, then do the check above. When the machine has more than one AMD GPU (for example, a Radeon card and the Ryzen graphics), set `HIP_VISIBLE_DEVICES` to the index of the GPU that you want Ventorum to use.

Most consumer Radeon GPUs calculate in float64 at a small fraction of their float32 speed. On such a GPU, some pipelines can be slower than on the CPU. Run `ventorum-tune`: it measures the CPU and the GPU and `"auto"` then selects the faster device (see [Select the device](#select-the-device)).

## Select the device

```python
from ventorum import gpu

gpu.set_device("auto")   # default: the GPU for large solves, the CPU for small ones
gpu.set_device("gpu")    # the GPU for every solve that the GPU pipelines support
gpu.set_device("cpu")    # use the CPU for these pipelines
```

Three choices can still use a GPU with `"cpu"`. An explicit `panel_backend="gpu"` selects the GPU for the 3D panel method. `solve_viscous_batch` defaults to CUDA when available. The `torch` vortex kernel backend follows `VENTORUM_TORCH_DEVICE` and defaults to CUDA when available.

The environment variable `VENTORUM_DEVICE` (`auto`, `cpu`, `gpu`) sets the start value. An unknown value gives a warning, and Ventorum uses `auto`. When `VENTORUM_DEVICE=gpu` requests an unavailable GPU, the first lattice solve warns once and runs on the CPU. A direct call to `gpu.set_device("gpu")` raises `ValueError` if the GPU is unavailable.

A PyTorch build without a kernel for the card counts as an unavailable GPU. `gpu.set_device("gpu")` then raises `ValueError: The GPU pipelines cannot run: ...` with the reason, `VENTORUM_DEVICE=gpu` warns once and uses the CPU, and `auto` uses the CPU with the same reason in `result.details["dispatch"]["reason"]`.

With `"auto"`, the choice depends on the solver family (`"vlm"`, `"linear"` or `"nonlinear"`), the panel count and the number of cases.

* After `ventorum-tune` on a machine with a GPU, the profile holds a cost model of the machine: the times of batches of a few sizes, on the CPU and on the GPU, at a few panel counts. `"auto"` estimates the two times of the solve from the model and selects the faster device.
* Without a cost model, a solve runs on the GPU when its work is at least `gpu.min_work(family)` horseshoe evaluations (the number of control points times the number of panels times the number of cases; twice that in ground effect), or when the batch has at least `gpu.min_cases(family)` cases.

Small solves stay on the CPU: the time to start the GPU work is larger than the gain. A large batch of small cases goes to the GPU: each case has a fixed cost on the CPU. `gpu.info()` shows the active values and if a cost model is present.

### Viscous coupling (V1)

Use `gpu.set_device("gpu")` before you call
`ventorum.viscous.alpha_correction.solve_viscous` to request GPU execution.
Use `gpu.set_device("auto")` to let Ventorum choose. Both settings apply
to single conditions and sweeps, in free air and in ground effect.

| Model | GPU options | Automatic selection |
| --- | --- | --- |
| `"vlm"` | One-variable and two-variable decambering | Vortex lattice rules |
| `"llt"` | One-variable decambering | Linear lifting line rules |
| `"panel3d"` | Lift matching or `"moment_only"`, with Morino or pressure Kutta | 3D panel count and number of configurations |

For `"panel3d"`, leave `panel_backend="auto"` to use the global device
setting. An explicit `"numpy"` or `"numba"` backend selects the CPU.
`panel_backend="gpu"` selects the GPU and raises `ValueError` if it is
unavailable. The nonlinear lifting line reads its own section polars.
Use `analyze(..., solver="nonlinear")` for that separate solver.

Read `result.details["dispatch"]` for the device, precision and reason
for the choice. For a float32 GPU solve, check `refinement_residual` and
`refinement_floor` in that record. A residual above the floor adds a
warning to `result.totals.trust` and caps the rating at MODERATE, or at
UNRELIABLE above 1e-3. See
[V1 precision and refinement](../theory/viscous_alpha_correction.md#hardware).
If the coupling needs more GPU memory than is available, the CPU solves the
condition. Ventorum gives one warning, and the result has the note and the
dispatch reason of a memory fallback (see [Memory](#memory)).

## Select the kernel backend

The GPU kernels have three backends with the same results to round-off: NVIDIA Warp (CUDA only), PyTorch tensor code (any GPU of PyTorch, also AMD GPUs) and the optional Tenuon library (CUDA, experimental until wheels).

```python
gpu.set_kernel_backend("auto")    # default: the profile value, else Warp when it can run, else PyTorch
gpu.set_kernel_backend("torch")   # the PyTorch kernels
gpu.set_kernel_backend("warp")    # the Warp kernels (an error when Warp cannot run)
gpu.set_kernel_backend("tenuon")  # the Tenuon kernels (an error when unavailable or the parity check fails)
```

The environment variable `VENTORUM_GPU_KERNELS` (`auto`, `warp`, `torch`, `tenuon`) sets the start value. With `"auto"`, the backend for the current precision is the value that the tuner stored in the machine profile (key `gpu`, `kernels`, one entry per precision): where Warp can run, `ventorum-tune` times sweeps per precision with the candidates and stores the winner for float32 and for float64. Tenuon is a candidate at float64 only, so a tuned float32 entry is never Tenuon. `gpu.info()["kernels"]` shows the active backend (None for each family when a manual Tenuon selection cannot run; `gpu.info()["kernels_reason"]` then gives the reason), and `gpu.kernel_backend(family)` the backend of one kernel family (`"lattice"`, `"ring"`, `"vjp"`, `"panel3d"`).

### The optional Tenuon kernel set

Tenuon is optional and inert: importing Ventorum does not import Tenuon, and without Tenuon or with Tenuon not selected every result is unchanged. `gpu.tenuon_available()` returns `(available, reason)` from a capability probe (the operator functions and signatures that the wrappers call, a CUDA or ROCm backend, the compiled solver support and the version range `0.7.0 <= v < 1.0`). `gpu.info()["tenuon"]` gives the answer, the version, the compiled flags and the parity record.

Tenuon runs only after its parity check on the machine: `gpu.check_tenuon_parity()` runs fixed small cases of every kernel family on the GPU against the Ventorum reference kernels (relative tolerance 1e-12 in float64, 2e-5 in float32 and 2e-7 for float32 output of a float64 kernel) and records the summary in `settings.gpu.tenuon` of the machine profile (schema 4 and later) when one is active. Without an active machine profile it writes the record to `tenuon_parity.json` in the configuration folder (the folder of the machine profile), one entry per backend keyed by the Tenuon version, the capability key, the machine fingerprint and the GPU name; no machine profile is created. A missing configuration folder is created for this file only; a folder that cannot be created or refuses new files gives one warning, and the record stays in memory for the process. A check of some families only (`gpu.check_tenuon_parity(families=("dense",))`) that passes is not recorded, so a complete record stays as it is; when it fails, it is recorded and stops Tenuon. The check runs on the GPU of the lattice pipelines (`cuda:0`), also when another CUDA device is current in PyTorch, and the record names this GPU. A check on another GPU (`gpu.check_tenuon_parity(device="cuda:1")`) gives its report and is not recorded: use it before you run the 3D panel or 2D panel kernels of a manual Tenuon selection on that GPU. A manual `gpu.set_kernel_backend("tenuon")` runs the check once when the record is missing or stale, records the result and raises `ValueError` with the measured errors when the check fails. A failed record is saved too; a matching failed record is reused without a new check and the selection is refused with the saved reason. The record holds the date of its check (UTC, key `date`); the refusal from a saved record gives this date, says that no new check ran, names the place of the record and tells how to check again. To force a new check, run `ventorum-tune` (it always measures again and replaces the record, also while the selection is refused), or delete `tenuon_parity.json` when no profile is active. Then start a new process: a running process keeps its failed record in memory. The last check of a process decides in that process, also when its record cannot be saved: after `gpu.check_tenuon_parity()` or a tuner run, a failed check stops a manual and a tuned Tenuon choice although the profile still has an older passed record, and a passed check clears an older failed record. A record of another Tenuon capability set, another GPU, another Ventorum version or another version of the GPU check suite (`CHECK_SUITE_VERSION` of `ventorum.gpu.tenuon_parity`) is stale, and so is a record without the last two keys (from an older Ventorum); with a missing, stale or failed record a tuned Tenuon choice does not apply, and a manual selection runs the check again when the record is missing or stale. `gpu.info()["tenuon"]["parity"]` gives the record.

What Tenuon runs: the float64 lattice steps `influence` (normal-velocity matrix), `tensor` (velocity tensor and normal influence), `induced` (load-point velocities) and `trefftz` (Trefftz-plane wash) on lattices without leg chains. The loads and the Newton residual and trial kernels stay on Warp when it can run, else PyTorch. After a manual selection of Tenuon, the Newton step solves and the large float32 direct solves use Tenuon `DenseLU`; a tuned Tenuon choice keeps the LU of PyTorch, because the tuner does not time these solves. The batched preconditioner and the float64 and small direct solves always stay on PyTorch (`torch.linalg`). The dispatch record names Tenuon as the `dense_solve` backend when its `DenseLU` solved a system. Tenuon also covers the float64 VJP kernels, the 3D panel kernels (assembly in float64, float32 output allowed), the 2D panel linear vortex stream and velocity matrices and the body line velocity. The 3D panel, 2D panel and body paths and every dense LU use Tenuon only after a manual selection (`gpu.set_kernel_backend("tenuon")` or `VENTORUM_GPU_KERNELS=tenuon`). A tuned Tenuon choice switches the lattice and VJP kernels only. Tenuon has no ring kernels: the ring family uses Warp or PyTorch. A batch is one Tenuon call per case (Tenuon has no batch axis) and ground images are added as mirrored sources.

After a manual selection of Tenuon, the 3D panel GPU solve factorizes the dense system with Tenuon `DenseLU`. A float64 system of 256 rows or more uses the mixed-precision mode: a float32 factor with iterative refinement in float64 (J. Langou et al., SC 2006; N. J. Higham, 2nd ed., SIAM, 2002, chapter 12). Smaller float64 systems and float32 systems use the plain Tenuon LU. The dispatch record names the dense solver that ran: `details["dispatch"]["backends"]["solve"]` is `"tenuon_mixed"` for the mixed mode, with the keys `refinement_steps` (the largest refinement iteration count of the call) and `refinement_fallback` (true when Tenuon fell back to the float64 LU) in the same `backends` dict, `"tenuon"` for the plain Tenuon LU, or `"torch"` when Tenuon did not solve the system.

:::{include} ../_measured.inc
:start-after: <!-- tenuon-mixed-solve:start -->
:end-before: <!-- tenuon-mixed-solve:end -->
:::

The float32 lattice kernels stay on Warp or PyTorch: the Tenuon float32 lattice operators round the coordinates to float32 and miss the documented tolerance on a wing and tail (the Ventorum float32 kernels keep the geometry in float64). The tuner times the candidates separately for float32 and float64; Tenuon is a candidate only at float64, so a float32 run never selects Tenuon from a float64 measurement.

In the tuner, where Warp can run, `ventorum-tune` times the lattice sweeps with Warp, PyTorch and, when its capability probe and parity record are ok, Tenuon. Tenuon must beat the incumbent (Warp, or PyTorch where Warp cannot run) by more than 3 %; on a tie the incumbent stays. The tuner runs the parity check again on each run and writes the ok or failed record to the profile; the GPU step of the gradient kernels (VJP) follows the same rules: it times its candidates separately for float32 and float64, Tenuon only at float64 because the Tenuon VJP kernels run in float64 only, and it stores one choice per precision (key `grad_vjp`, size class, `gpu`, precision). The 3D panel, the 2D panel and the body paths of the GPU and the dense LU solves are manual choices (they use Tenuon only after a manual selection, not by the tuned choice), and the tuner does not time Tenuon for them.

AMD GPUs: Warp needs CUDA and the Tenuon ROCm/HIP backend is not working yet, so AMD GPUs use the PyTorch kernels. The capability probe accepts a ROCm build when it reports the ROCm and rocSOLVER support, and the parity check and tuner then work in the same way.

### NVIDIA GPUs below sm_75 (Pascal, Volta)

NVIDIA Warp can initialise and report a CUDA device on a GPU that its build cannot run on. The `warp-lang` wheel of PyPI can be a CUDA 13 build, and CUDA 13 removed the support below sm_75: the first kernel launch then fails with `CUDA 13.x requires sm_75 or higher`. Install the CUDA 12 build of Warp from the [NVIDIA release page](https://github.com/NVIDIA/warp/releases) (a wheel named with `+cu12`), and a PyTorch wheel that contains your GPU architecture (see [NVIDIA GPUs: use a PyTorch wheel that contains your GPU](#nvidia-gpus-use-a-pytorch-wheel-that-contains-your-gpu)).

Ventorum compares the compute capability of the GPU with the lowest architecture of the Warp build before it uses Warp. When the build gives no architecture list, one tiny kernel launch decides. Both checks run once per process, and only when a GPU path asks for Warp. When the build cannot run:

* `gpu.warp_available()` is False and `gpu.info()["warp"]` gives the reason, with the compute capability, the Warp build and the wheel to install;
* the GPU pipelines use the PyTorch kernels where the kernel family has them, else the CPU, and `details["dispatch"]["backends"]` of a result names the backend that ran;
* `gpu.set_kernel_backend("warp")` raises `ValueError` with the reason.

A profile that names Warp on such a machine keeps the PyTorch kernels: `"auto"` uses a stored Warp choice only when Warp can run.

## Select the precision

```python
gpu.set_precision("float64")   # the CPU results to round-off
gpu.set_precision("float32")   # faster on most GPUs
gpu.set_precision("auto")      # default: the profile precision, else float32
```

The environment variable `VENTORUM_GPU_PRECISION` (`auto`, `float32`, `float64`) sets the start value. An unknown value gives a warning, and Ventorum uses `auto`. With `"auto"`, the precision is the value that the tuner stored in the machine profile (key `gpu`, `precision`). When the profile has no valid value (`float32` or `float64`), the precision is float32. A profile tuned with `VENTORUM_GPU_PRECISION=float64` therefore makes `"auto"` float64.

* `float64` gives the results of the CPU solvers to round-off (the order of the sums differs).
* `float32` computes the vortex kernels in single precision. The kernels keep the digits that matter in float64 (point differences, the distance of a wake leg to a point, a point on the line of a bound vortex). The linear systems are solved with float64 residuals until the error of the solve is far below the float32 error of the matrix; the Newton steps of the nonlinear lifting line use the float32 factorisation of the Jacobian (its entries have float32 errors of the same size). With float32, the GPU results agree with the float64 results of the CPU within the parity tolerance of the GPU tests, 2e-5 relative.

:::{include} ../_measured.inc
:start-after: <!-- float32-difference:start -->
:end-before: <!-- float32-difference:end -->
:::

The float64 throughput differs much between GPU generations. A consumer GPU (for example a GeForce) calculates float64 at a small fraction of its float32 rate, so a float64 solve there can be many times slower than the same solve in float32. A data-centre GPU runs float64 at half its float32 rate. Use `float32` for speed and `float64` when you need the CPU results to round-off.

An individual coefficient can have a larger relative difference than the test tolerance. This can also occur at a joint of two surfaces with very different [strip widths](../theory/vortex_lattice.md#strip-widths-at-a-joint): the difference of the Warp kernels grows with the ratio of the widths. Use `float64` when you need to compare a sweep with the CPU results to round-off.

For Ventorum-2D, float32 has a further limit at a closed sharp trailing edge. A float32 sweep there can follow the other of the two solution branches and lose its two-solution flag. The 2D polar source and the V1 coupling request float64. Ventorum does not force float64; select it for polars at closed sharp trailing edges.

For a lattice solve on the GPU, `result.details["device"]` is `"gpu"` and `result.details["precision"]` is `"float32"` or `"float64"`. These keys are absent for a CPU solve. On both devices, `result.details["dispatch"]["profile"]` is a boolean that indicates whether a tuning profile was active.

## What runs on the GPU

| Solver | Batch (sweeps) | Single solve |
| --- | --- | --- |
| Vortex lattice | yes | yes |
| Linear lifting line | yes | yes |
| Nonlinear lifting line | yes | yes |
| Fourier lifting line | no (CPU) | no (CPU) |
| 3D panel method (`"panel3d"`) | see the guide | yes (assembly with the Warp, PyTorch or Tenuon kernels, dense solve with PyTorch or Tenuon DenseLU, mixed precision in float64 for 256 rows or more; see [the 3D panel guide](how_to_panel3d)) |
| Harmonic vortex rings (`dynamic_derivatives`) | the reduced frequencies of one call | yes (see [the dynamic-derivative guide](how_to_dynamic_derivatives)) |
| Time-domain vortex rings (`time_response`, `free_flight`, `indicial_response`, the batch functions) | the cases of a batch run one after another | yes (see [the time-response guide](how_to_time_response)) |
| Time-domain 3D panels (`solver_type="panel3d"`) | the GPU runs one case at a time | yes (CUDA and Warp for the wake, PyTorch for the solve and loads, see [the panel time response](how_to_time_response.md#use-the-3d-panel-method)) |

The lattice and lifting-line rows hold in free air and in ground effect, symmetric or with sideslip or bank, with linear or tabulated airfoils. A batch with different kinds of cases (symmetric and not, in and out of ground effect) is split into groups, and each group is one GPU batch; a nonlinear sweep with continuation and mixed cases runs on the CPU.

The GPU march of the time-domain 3D panels is not bit-reproducible. Two runs of the same case, or a run with a `ventorum.gpu.release()` during the march, can differ at round-off level.

These pipelines use the GPU batches:

* `solve_sweep` and `solve_batch` of the lattice solvers, and `alpha_sweep` (also `Ventorum.analyze_sweep`);
* the ground-effect sweeps (`GroundEffectSweep.run_sweep`, `sweep_height`, `sweep_alpha`, `sweep_roll`): all cases of the grid in one batch;
* the polar tool of the agent interface;
* a single solve (`solve`, `vt.analyze`) of a large lattice.

A solve inside a pool of CPU workers (cases in parallel) stays on the CPU with the `"auto"` device: the pool was chosen for the CPU.

Independent instances can use the GPU from the threads of one process (`run_parallel_instances`). The dense GPU solvers of PyTorch are not safe for threads: the first call of a process can fail ([PyTorch issue 90613](https://github.com/pytorch/pytorch/issues/90613)), and batches of small systems, large batches in float64, or other solves at the same time, can get a wrong solution. Ventorum therefore lets one thread at a time call them (`ventorum.gpu.linalg`). Its lock does not cover your own calls of `torch.linalg`: do not make them on the GPU while a solve of Ventorum runs in another thread, or call the functions of `ventorum.gpu.linalg` instead. Do not allocate pinned memory of PyTorch in another thread at that time either (`pin_memory=True`, also in a `DataLoader`): the solvers of PyTorch use the same memory pool, and the solution can be wrong without an error.

The nonlinear lifting line on the GPU solves all cases together with the Newton method of the CPU solver. A sweep out of ground effect starts each case from the solution of the case before it (continuation); the GPU repeats the solves until no case changes its root, and the cases that do not settle or do not converge are solved on the CPU in order, with the restarts of the CPU solver. Only a float64 sweep gives the CPU sweep results to round-off. Past maximum lift, a CPU restart can take its starting solution from the previous float32 GPU case. A small change in that solution can lead to a different root, even when the CPU repeats the solve in float64.

## Memory

The vortex lattice and the linear lifting line split large batches into chunks of cases, so their GPU memory stays bounded. The results do not depend on the chunks. The nonlinear lifting line holds all cases of a batch in the GPU memory together, so its memory grows with the number of cases. When a batch does not fit in the free memory, the GPU solves it in parts, each with as many cases as fit, and `details["dispatch"]["reason"]` gives the number of parts. A nonlinear sweep continues from part to part as from case to case. The CPU solves a batch only when the memory is too small for one case, and its results say so (see [Performance limits](performance_limits.md)).

The Tenuon lattice tables (vertex tables and column maps) are kept in the GPU data of the cached lattice and leave with it; the Tenuon panel geometry handles count in `gpu.cache_bytes()` and leave with `gpu.release()`. A change of the Tenuon capability set drops the cached geometry handles.

The Warp kernels address each array dimension with a 32-bit index. A dimension holds at most 2^31 - 1 elements, and the byte stride of each dimension with more than one element must fit in a signed 32-bit integer (the Limitations section of the [Warp user guide](https://nvidia.github.io/warp/)). The velocity tensors of the lifting lines are the largest arrays: one matrix per case, of the number of unknowns squared. When the case stride of a batch passes the limit, Ventorum passes these matrices folded to two dimensions (`(cases * unknowns, unknowns)`, the same memory and order), so a batch of large lattices stays within the limit. The results do not depend on the fold. The PyTorch kernels are not limited.

The GPU keeps the data of each cached lattice (the lattice arrays and the GPU kernel cache of the bound vortices and the chordwise legs), so that the next solve of the same geometry does not copy and compute them again. A lattice of 4000 panels keeps about 300 MiB, and the lattice cache holds up to 8 lattices. These rules limit that memory:

* The GPU data of all cached lattices have a byte limit. The default is a quarter of the total memory of the GPU. To change it, set the environment variable `VENTORUM_GPU_CACHE_BYTES` (a number of bytes, or a number with the unit `KiB`, `MiB` or `GiB`, for example `800MiB`) or call `gpu.set_cache_limit(...)`. `gpu.get_cache_limit()` gives the limit in bytes and `gpu.cache_bytes()` the bytes that the cached lattices keep now.
* After each GPU batch, the least recently used lattices lose their GPU data until the total is at or below the limit. The CPU lattice stays in the lattice cache. The most recent lattice loses its GPU data only when it alone is above the limit. A limit of 0 keeps no GPU data after a batch.
* A lattice that leaves the lattice cache also loses its GPU data. Thus a result that you keep (it keeps its lattice in `details["lattice"]`) does not keep GPU memory.
* `gpu.release()` frees the GPU data of all cached lattices and of the 3D panel cache, and gives the cached blocks of the PyTorch memory pool back to the driver. CPU lattices and CPU-only panel entries stay cached. Use it in a long-lived process (for example the MCP server) before other GPU work.
* Before a GPU solve allocates, it compares its memory estimate with the free GPU memory. When the free memory is too short, or when the solve runs out of memory, Ventorum releases the GPU data of the cached lattices and tries once more. If the second try fails too, a batch runs in parts. If one case alone does not fit, the CPU solves the cases, with one `RuntimeWarning`. Each result then gives the reason in `details["dispatch"]["reason"]` (device `"cpu"`) and in a note. A case that is too large also without the cached data goes to the CPU at once (see [Performance limits](performance_limits.md)).

```python
import ventorum as vt
from ventorum import gpu

gpu.set_cache_limit("1GiB")   # or: export VENTORUM_GPU_CACHE_BYTES=1GiB
results = vt.analyze_sweep(wing, alphas, solver="vlm", n_panels=250)
print(gpu.cache_bytes() / 2**20, "MiB kept on the GPU")
gpu.release()                 # free the GPU data of all cached lattices and of the 3D panel cache
```

The release of GPU data never changes a result: the next GPU solve makes the same data again with the same arithmetic.

The kernel cache of a CPU sweep (about 38 bytes per panel squared) belongs to the sweep. The results of the sweep keep the lattice, but not the kernel cache, so kept results do not keep that memory.

## Speed

* A GPU that was idle runs at low clocks for the first part of the next work. A short solve after an idle time can then take longer than the same solve in a series. The tuner measures a GPU in use.
* A nonlinear sweep past the maximum lift gains little on the GPU: the cases that do not settle are solved on the CPU, in order (see above).

The known speed limits of the GPU pipelines (nonlinear sweeps past the maximum lift, the host work of small cases, the batched LU of small systems) are entries PL-2 to PL-4 of [Known performance limits](performance_limits). The float64 guard product of the float32 PyTorch kernels and the kernel-backend choice of the tuner are entries PL-11 and PL-12.
