# Known performance limits

Ventorum must use the full speed of each machine. This page lists the known
cases where it does not yet do so. Each entry gives the cause, what Ventorum
does now, what it costs, and what must happen to remove the limit. Remove
an entry only when the limit is gone and a test proves it.

## PL-1: OpenMP clashes with PyTorch on macOS (Cython, probably Numba)

**Cause.** PyTorch, a dependency of Ventorum, ships its own copy of the
OpenMP runtime (`torch/lib/libomp.dylib`). The Cython kernels built with the
Homebrew libomp load a second copy. Two copies in one process stop it:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

The error occurs in both import orders. Linux (GCC libgomp) and Windows
(MSVC vcomp) do not have this problem. The test
`tests/test_kernels.py::test_cython_kernels_run_in_a_process_with_pytorch`
checks it on every operating system in CI.

The Numba kernels probably have the same problem: their OpenMP threading
layer can load a second libomp. This is not confirmed yet; the test
`test_numba_kernels_run_in_a_process_with_pytorch` records it.

macOS problems are handled after the general development (see
`AGENTS.md`). Until then CI does not test macOS. The hand-started workflow
`.github/workflows/macos-debug.yml` runs the macOS checks on request.

**What Ventorum does now.** On macOS, `setup.py` builds the Cython kernels
without OpenMP. Ventorum splits the evaluation points into row blocks and
runs one kernel call per block on Python threads (the kernels release the
GIL). Each row is computed alone, so the results are bit for bit the same
as with OpenMP (`test_cython_python_threads_equal_openmp_threads`). Any
other build without OpenMP uses the same path.

**Cost.** Small cases lose the most: the thread pool adds a fixed cost to
each kernel call. Large cases lose less. To measure it on a machine with an
OpenMP build, run:

```bash
python validation/bench_kernels.py --cython-threads
```

The cost on macOS itself is not measured yet. The measurements and the
work to remove the limit are in
[issue 1](https://github.com/manrd/Ventorum/issues/1).

**How to remove the limit.** Options to study:

1. Use one OpenMP runtime for the whole process: link the extension
   against the libomp that PyTorch loads, if this can be done without a
   dependency on the internal file layout of PyTorch.
2. A lower fixed cost for small cases: fewer, larger blocks, or one
   kernel call that covers several right-hand sides.
3. Let the tuner (`ventorum-tune`) measure the Python-thread path against
   Numba on each Mac; it selects the faster backend per case size.

`VENTORUM_MACOS_OPENMP=1` at build time keeps the libomp build for
experiments in a process that does not load PyTorch. Do not use it for
normal work.

**The VJP kernels of the adjoint gradients.** The Cython VJP extension
(`ventorum.aero.vortex_vjp_cython`) has the same build rule and the same
fallback: without OpenMP its rows run in blocks on Python threads, and the
source derivatives of the blocks are added in block order
(`test_cython_python_threads_equal_openmp` and
`test_cython_python_threads_bitwise_equal_openmp` in `tests/test_vjp_kernels.py`).
The Numba VJP kernels use `prange`, so they probably have the same
OpenMP problem as the Numba solve kernels. Neither is tested on macOS yet.
On the CPU the gradients use Numba by default; when Numba fails on a Mac, select the
Cython or numpy VJP backend (`ventorum.sensitivity.kernels.set_vjp_backend`).

## PL-2: Nonlinear sweeps past the maximum lift gain little on the GPU

**Cause.** A nonlinear lifting-line sweep with continuation starts each
case from the converged circulation of the case before it. The GPU solves
all cases together, and it repeats the solves until no case changes its
root (at most three passes, see `ventorum/gpu/pipeline.py`). Past the
maximum lift, roots can change from pass to pass, and some cases do not
converge in the Newton iterations that the GPU gives them. The cases from
the first such case to the end of the sweep are then solved on the CPU, in
order, with the restarts of the CPU solver.

**What Ventorum does now.** The results are those of the CPU sweep. The
cases before the first unsettled case come from the GPU.

**Cost.** The cases past the maximum lift are the expensive cases of such
a sweep (many Newton iterations and restarts), so the sweep takes about
the time of the CPU sweep. A sweep that ends before the maximum lift is
not affected.

**How to remove the limit.** Options to study:

1. Run the restarts of one case on the GPU as one batch of start values.
2. Solve the unsettled cases on the GPU one after the other. The gain is
   small for medium lattices: one Newton iteration of one case costs about
   the same on the GPU as on the CPU there.

## PL-3: Host work limits the GPU throughput of small cases

**Cause.** A GPU solve has a fixed cost on the host: the Python code of the
pipeline, the launch of each kernel and the transfer of the results. Each
case of a batch also gets its result objects (loads, spanwise results,
trust score) from Python code on the host, and the garbage collector of
Python scans the many objects that PyTorch, NVIDIA Warp and SciPy create
when they are imported.

**What Ventorum does now.** The `"auto"` device keeps small solves on the
CPU (`ventorum.gpu.use_gpu`, see [Run solves on the GPU](how_to_gpu)).
The per-case inputs of a batch go to the GPU in one transfer, and one
kernel each makes the per-case data.

**Cost.** A single solve of a small lattice is faster on the CPU. For a
large batch of small lattices, the host work, not the GPU, sets the number
of cases per second. To see the times on a machine, run `ventorum-tune`:
step 4 prints the CPU and GPU times per solver family, lattice and batch
size.

**How to remove the limit.** Options to study:

1. CUDA graphs for the fixed sequence of kernels of a batch.
2. Result objects that keep the arrays of the batch and make the objects
   of a case only when they are read (a change of the interface: owner
   decision).

## PL-4: Batched LU of small systems on the GPU

**Cause.** The direct solves of a GPU batch use `torch.linalg` (LU with
partial pivoting). For a batch of matrices, PyTorch selects its library
(cuSOLVER or MAGMA) by itself. On some GPUs, cuSOLVER is faster for small
systems and MAGMA for large ones. Only a setting for the whole process
selects the library, so Ventorum does not change it.

**What Ventorum does now.** It uses the choice of PyTorch. The nonlinear
lifting line factorises the Jacobian of each case at each Newton iteration
(`engine.newton_solve`). The linear solves of larger systems use the
inverse of a reference matrix and corrections (`engine.batched_solve`),
not one factorisation per case.

**Cost.** The Newton iterations of small and medium lattices take longer
than they could.

**How to remove the limit.** A batched LU kernel for small systems in the
GPU pipelines, or a choice of the library per call if PyTorch offers one.

## PL-5: The numpy and PyTorch CPU kernels pay for the finite-filament core

**Cause.** The vortex core is applied on the distance to the finite
filament (the closest point of the segment), not on the distance to its
infinite line. Each segment evaluation needs the end-point projections and
one more branch. The compiled kernels (Numba, Cython) do this in the inner
loop at almost no cost. The numpy reference kernel and the PyTorch kernel
on the CPU work on whole arrays, so they compute and store the extra
arrays for every segment and target.

**What Ventorum does now.** The tuner selects the backend per kernel and
case size. On a 12-core machine it selects Numba or Cython for the
influence matrix at all the measured sizes, so the default path does not
use the slower kernels.

**Cost.** The numpy kernel and the PyTorch CPU kernel take longer than with
the core on the infinite line, because they compute and store the
projection arrays for every segment and target. The Numba and Cython
kernels do fewer operations than before the restructuring. The fixed timing
workloads of `validation/perf_history.py` did not become slower. The numpy
kernel stores fewer temporaries and applies the outside law only where it
is needed; the same change made the PyTorch CPU kernel slower at small
sizes, so it was not applied there. The limit remains. To measure the kernel
times of each backend on a machine, run `python validation/bench_kernels.py`.

**How to remove the limit.** Fuse the projection and the core factor into
one pass of the numpy and PyTorch kernels (fewer temporary arrays), and
measure again with the tuner.

## PL-6: The untuned GPU thresholds keep small solves on the CPU

**Cause.** Without a tuned cost model (no machine profile, or a solve whose
panel count is not known), the `"auto"` device uses one fixed work threshold
and one fixed case threshold per solver family (`DEFAULT_MIN_WORK`,
`DEFAULT_MIN_CASES` in `ventorum/gpu/__init__.py`). One value per family
cannot fit every GPU: the thresholds stay conservative, so small solves and
small batches run on the CPU even on GPUs that would win them.

**What Ventorum does now.** `ventorum-tune` measures the crossover per family
on the machine from its GPU step, without extra timing: the smallest work
where the GPU median beats the CPU median at 1 case (`min_work`), and the
smallest winning case count from the 1 and 33 case timings at the smallest
measured lattice (`min_cases`), stored since profile schema 3. The cost
model decides whenever the panel count is known; the thresholds only decide
when it is not known.

The 3D panel method has a separate profile entry,
`settings.gpu.panel3d.<precision>`. A full tuner run measures cold Numba and
GPU solves, checks each GPU winner again, and stores the per-size winners
and the crossover panel count. The GPU must beat the CPU by more than 5 %.
The device decision uses these panel costs, with one assembly and
factorization per configuration, also in ground effect. A profile without
this entry uses the fixed panel crossover in
`ventorum.gpu.DEFAULT_PANEL3D_CROSSOVER`. It does not use the VLM thresholds.
The fallback still cannot fit every GPU. The dispatch reason states whether
the panel profile or the fixed default decided.

A full tuner run with Numba also measures the dense LU step of the 3D panel
method on the CPU with SciPy and PyTorch at the panel workload sizes: the
work copy, the factorization and the solve of the three symmetric unit
onsets of a real panel system, with the default thread count and with 4
threads. This CPU step needs no GPU. For the panel method, a run without a
usable GPU or with `--no-gpu` measures only the CPU LU step: it writes the
CPU LU choice, and the panel device keeps the fixed crossover above (no
panel cost model). With a usable GPU the same run also measures the cold
panel solves above. The tuner writes PyTorch to
`settings.gpu.panel3d.cpu_lu` (or `settings.panel3d.cpu_lu`) only if it is
faster at the largest size with both thread counts; otherwise it writes
SciPy. Without a profile entry, SciPy is the default.
On a machine without a GPU driver, and in a `--no-gpu` run, a panel solve
needs PyTorch only for this LU, so a PyTorch LU brings the one-time PyTorch
import into a process that does not use PyTorch for another reason. There
the tuner measures that import once per run in a fresh Python process and
adds it to each PyTorch time before the comparison (owner decision). The
measurements record it
(`measurements.panel3d.cpu_lu.torch_import_seconds`, with
`torch_import_added` and `torch_import_reason`). When the import cannot be
measured, the tuner writes SciPy. With a driver library the automatic device
decision of a panel solve imports PyTorch anyway, also when PyTorch then finds
no usable GPU (for example a CPU-only PyTorch build), so the tuner does not
add the import. The same is true when the driver check does not run (on macOS,
or with `VENTORUM_GPU_PROBE=0`).
The PyTorch path uses `torch.linalg.lu_factor` and `torch.linalg.lu_solve`
on CPU float64 tensors that share memory with the numpy work matrix where
possible. The Krylov ground preconditioner and pressure Kutta support both
factor types.

**Cost.** A solve without a known panel count can run on the CPU while the
GPU would be faster. To see the crossovers on a machine, run
`ventorum-tune`: its step 6 prints them.

**How to remove the limit.** Options to study:

1. Resolve the panel count before every device decision, so the cost model
   always decides (a change of the call structure: owner decision).
2. Thresholds per lattice size class instead of one per family.

## PL-7: The 3D panel kernels run in float64 only

**What happens.** The panel kernels use a tolerance to decide whether a target point lies on a panel plane. The half-width of the band is 32 times the machine epsilon of the input type times the panel scale. The scale is the distance from the origin to the centroid plus the panel diameter. In float32 the half-width is about 3.8e-6 of that scale. The default wake length is 50 times the largest chord. On a fine mesh, body points near the trailing edge can lie inside the band of a long wake panel. Their wake influence then becomes zero, which can remove most of the computed lift.

**What Ventorum does now.** The numpy, Numba, Warp and PyTorch panel kernels refuse float32 inputs and float32 kernel arithmetic with a `ValueError`. The panel solver builds its geometry and assembles its matrices in float64 on every backend; on the GPU it rounds the assembled matrix to the solve precision (float32 by default) after the float64 assembly. The optional Tenuon panel kernels also assemble in float64 and can store their output in float32. Results of the solver do not change.

**Cost.** The GPU assembly runs in float64, which consumer GPUs run at a fraction of their float32 rate.

**How to remove the limit.** A precision-aware on-plane rule (for example a band from the local panel scale near the target, or from the distance to the nearest edge) is an open question; it needs a method study before float32 assembly can be considered.

## PL-8: Ventorum-2D ground cases used more Newton work since the relaxed start sweeps (removed)

**What happens.** The viscous Ventorum-2D solver starts with relaxed quasi-simultaneous sweeps. With them the cold start at the zero-lift angle of the continuation path converges more often, and a continuation step can then stop before the cold start at the angle converges. In ground effect a solve then took more Newton iterations: on the grid of NACA 4412 (161 nodes, 4 deg, Re 1e6, h/c 0.3 to 3.0) several heights used more iterations than `WORK_BUDGET` (250). The continuation path has its own budgets, so these solves converged, and their solutions did not change.

**What Ventorum does now.** Before the continuation path, the solver makes one Newton solve at the angle from the quasi-simultaneous first estimate (the angle probe). When it converges, the path is skipped. On the grid of NACA 4412 (161 nodes, 4 deg, Re 1e6, h/c 0.3 to 3.0) every height now converges inside `WORK_BUDGET`. The probe gives another converged solution of the same equations where the path converged before, so Cl can differ slightly on that grid. The test `test_ground_height_grid_work_budget` checks the budget again at h/c 1.9, 2.1 and 2.7.

**Cost.** A failed probe adds at least one stagnation window of Newton iterations (`STALL_WINDOW` in `ventorum.panel2d.vii`), and more while the residual still falls, to an angle that then takes the continuation path, for example at 10 deg in ground effect. In the stop-rule sample of the theory manual the total work rises, because a failed probe adds to a failed angle; the work of the converged angles falls.

**How to remove the limit.** The work regression is removed. The remaining extra work of a failed probe is a known cost. The solver now reuses the failed probe when the cold attempt has the same stopping test and enough iterations to reach it. A residual-window retry can still require a new solve.

**Limits of the CPU speed-up.** At and below the low-Reynolds-number
warning boundary, the solver retains the original full Newton LU and
thread count. A stalled retry on a symmetric section can amplify changes
in the order of floating-point sums. The batch runs these sequences
outside the tuned pool. CUDA still evaluates the local station equations
on the host. See [the viscous solver](../theory/panel2d_viscous.md).

## PL-9: A detected GPU can be unavailable to the pipelines

**Cause.** The hardware scan can find an Apple MPS device or a GPU that
only `nvidia-smi` sees. The GPU pipelines require a CUDA or ROCm device
that PyTorch can use. NVIDIA Warp is optional.

**What Ventorum does now.** The agent tool `ventorum_machine_capabilities`
reports detection in `gpu.available`. Its summary gives the pipeline
availability and the reason when the pipelines cannot run. Check
`gpu_pipeline.available` before you plan a GPU batch. With MPS alone,
the lattice solvers run on the CPU. The macOS case is untested.

## PL-10: Parallel cases with Numba kernels need a thread-safe threading layer (macOS)

**Cause.** `case_executor` in `ventorum/utils/parallel.py` runs cases on
worker threads, and each case can call the parallel Numba kernels. Two
threads then call parallel Numba kernels at the same time. The Numba
threading layers `omp` and `tbb` allow this. The layer `workqueue` does not:
Numba stops the process with the message "Concurrent access has been
detected" (see the Numba documentation of the threading layers). The
`workqueue` layer is the only layer when neither OpenMP nor TBB is
present, for example on macOS without libomp or TBB. Ventorum does not
check the threading layer. On the Windows and Linux machines of the
project the layer is `omp`.

The batched sweep kernels (PL-20) are parallel Numba kernels also when the
selected kernel backend is Cython (from the profile or the platform
default). A ground sweep runs its batches on worker threads, so these
threads call the batched Numba kernels at the same time. The `omp` and
`tbb` layers allow this. Before the batched kernels, a machine with the
Cython extension that selected Cython did not call these Numba kernels in
a parallel batch.

**What Ventorum does now.** Nothing. It is not tested on macOS.

**Cost.** On such a machine a parallel batch (more than one worker in the
parallel plan) with the Numba kernels, or with the batched sweep kernels
of a Cython backend, can stop the process.

**How to remove the limit.** Possible fix: when `numba.threading_layer()`
is `"workqueue"`, run the cases one at a time (one worker, all kernel
threads in the case), and give the reason in the dispatch record. A test
on macOS without libomp or TBB must show it.

## PL-11: The float32 PyTorch GPU kernels compute a float64 guard product

**Cause.** The vortex kernels of the lattice, ring and steady-wake
families compute the cross product `(b - a) x (P - a)` of a segment. Near
the line of the segment this product is sensitive to rounding. The float32
Warp kernels compute it with compensated products of float32 pairs (see
`ventorum.gpu.compensated`). The float32 PyTorch kernels compute it in
float64: PyTorch gives no control of the fused multiply-add and of the
rounding of one product, which the compensated products need.

**What Ventorum does now.** The float32 PyTorch kernels accept the float32
pair arguments of the Warp kernels and do not read them. Their results are
as accurate as, or more accurate than, those of the compensated products.

**Cost.** Consumer GPUs run float64 at a small fraction of their float32
rate (1/16 on AMD RDNA2 and RDNA3 consumer cards, 1/32 or less on most
NVIDIA consumer cards). The guard product is a large part of the float32
kernel time, so the float32 PyTorch kernels are slower than they can be.
On a GPU where the tuner selects the PyTorch kernels (all AMD GPUs), the
float32 pipelines pay this cost.

**How to remove the limit.** Port the compensated products to PyTorch, with
tests on each vendor that a plain float32 product fails the same bound. The
error-free products need a fused multiply-add with one rounding; this must
be shown on ROCm and on CUDA before the port can replace the float64 product.

## PL-12: The tuner chooses the GPU kernel backend from the lattice pipelines

**Cause.** Where NVIDIA Warp and the PyTorch kernels can both run, the
tuner (`ventorum-tune`) times sweeps of the lattice pipelines with each
backend and stores one choice per precision, `gpu.kernels.<precision>`. The
optional Tenuon kernel set is a third candidate at float64 only, when its
capability probe passes and the machine parity check passes. The choice
applies to the lattice, ring, vjp and panel3d families; a Tenuon choice
applies to the lattice and vjp families only.

**What Ventorum does now.** The ring, vjp and panel3d families follow the
backend that the lattice sweeps select for the current precision. Tenuon
must beat the incumbent (Warp, or PyTorch where Warp cannot run) by more
than the 3 % tie margin; on a tie the incumbent stays. A float32 run never
selects Tenuon from the tuned entry. Tenuon runs the float64 lattice steps it
covers (influence, tensor, induced, trefftz) without leg chains. The loads
and the Newton residual and trial kernels stay on Warp when it can run,
else PyTorch. After a manual selection of Tenuon, the Newton step solves
and the large float32 direct solves use Tenuon DenseLU; a tuned Tenuon
choice keeps the LU of PyTorch, because the tuner does not time these
solves. The batched preconditioner and the float64 and small direct solves
always stay on PyTorch (`torch.linalg`).
The 3D panel method uses Tenuon only after a manual selection, until the
tuner times its GPU path with Tenuon. A float64 GPU system of 256 rows or
more then uses the mixed-precision Tenuon DenseLU (a float32 factor with
float64 refinement);
the dispatch record names the dense solver that ran (`"tenuon_mixed"` with
its refinement steps, `"tenuon"`, or `"torch"` without Tenuon).
Tenuon has no ring kernels and its ROCm backend does not work yet; a batch
is one Tenuon call per case and ground images are mirrored sources.
`VENTORUM_GPU_KERNELS` sets the backend of all families for a process.

**Cost.** On a GPU where the backends rank differently for another family
(for example the 3D panel assembly), that family can run on the slower
backend. The 3D panel, the 2D panel and the body paths use Tenuon only after
a manual kernel backend selection, not by the tuned choice, and are not
timed with Tenuon. Without Warp and without a working Tenuon build (AMD GPUs today)
there is no choice and no cost.

**How to remove the limit.** Time each family with a case of its own and
store one choice per family, with a test that the stored choice of each
family is used.

## Other macOS limits

The following items have not been tested on macOS.

### PL-13: XFOIL file paths

The 64-character path limit in XFOIL can prevent a run when the macOS
temporary folder has a long name. The limit applies to the full path,
including the file name.

### PL-14: Memory checks

Each solver settings check runs `sysctl` to read physical memory.
Repeated checks start a new process each time. If the query fails,
Ventorum assumes 8 GB. This fallback can cause a false refusal on a
machine with more memory.

### PL-15: Accelerate BLAS

`threadpoolctl` cannot limit the threads of Accelerate BLAS.
Parallel cases can therefore use more threads than the plan assigns.

### PL-16: Core types

The parallel plan counts efficiency cores and performance cores equally.
Without processor affinity, it cannot assign work to a specific core type.
Cases with the same work can finish at different times.

### PL-17: PyTorch on Intel Macs

Ventorum requires PyTorch 2.2 or later. PyTorch releases after 2.2.2
have no macOS x86_64 wheels. This limits the versions that an Intel Mac
can install from wheels.

### PL-18: Polar cache location

The default polar cache is `~/.cache/ventorum/polars` on macOS too.
This folder works but is outside the usual macOS cache folder.
Set `VENTORUM_CACHE` to select a different parent folder.

### PL-19: Free memory of the tuner

The tuner (`ventorum-tune`) reads the free memory before it compares worker
counts. macOS has no reading that Ventorum uses: `os.sysconf` has no free
page count there, and Ventorum does not read `vm_stat`. The tuner then tries
all worker counts. A MemoryError stops the larger trials and keeps the
completed ones. The operating system can also compress or swap memory
before Python gets a MemoryError, so a large trial can run slowly instead
of failing. To remove the limit, read the free and compressible pages of
`vm_stat` (or `host_statistics64`) and test the reading on a Mac.

### PL-21: Available memory is not read

`ventorum.hardware.detector._available_memory_bytes` returns `None` on
macOS. `os.sysconf` has only a free-page count there, and macOS counts most
memory as cache, so the count is far below the memory that a process can
use. The batch memory caps keep their tuned defaults, and the one-case
memory check gives no warning. A solve that is short of memory can be slow,
or the allocation can fail with a `MemoryError` that gives the estimate.
To remove the limit, read the free and purgeable pages of `vm_stat` (or
`host_statistics64`) and test the reading on a Mac.

## PL-20: The batched sweep kernels compile on their first use

**Cause.** A CPU solve of several cases on one lattice (for example the
angles of a sweep) can evaluate the induced velocity and the
Trefftz-plane normal wash of all cases in one batched Numba call (see the
dispatch record in [Results and trust](results.md)). Numba compiles a kernel at its
first call and keeps it in its disk cache. The batched induced-velocity
kernel is large, so its first compilation takes much longer than a sweep
(tens of seconds on the machines of the project). A new Ventorum version
(a changed module source) or an empty cache folder makes the next process
compile the kernel again. With a cache folder that Numba cannot write,
each process compiles it.

**What Ventorum does now.** The batched kernels run only when a machine
profile is active (`ventorum-tune`), and the selected backend of the
kernel is Numba, or Cython from the automatic selection. Without a
profile, the default backend (Cython on Windows and Linux) keeps one
kernel call per case, so a new installation does not compile the batched
kernels. The batched kernels get their arrays in one layout (C order,
read-only), so each kernel is compiled once.

**Cost.** On a machine with a profile, the first sweep after an
installation or an upgrade waits for the compilation. The results do not
change: each case agrees to round-off with one kernel call per case (the
same bits with the Numba backend).

**How to remove the limit.** Compile the batched kernels in `ventorum-tune`
(and time them against the per-case kernels there, with a profile entry
of their own), so that the first sweep does not compile them.

## PL-22: The driver check can miss a driver library

**Cause.** Before it imports PyTorch, Ventorum looks for the driver library of the GPU vendor (`ventorum.gpu._driver_library`). The names are the usual ones: `nvcuda.dll` and `amdhip64*.dll` on Windows; `libcuda.so*` and `libamdhip64.so*` on Linux, also in `/usr/lib/wsl/lib`, `/usr/local/nvidia/lib64` and `/opt/rocm/lib`. PyTorch can use a driver with another file name, or one that a container or a custom loader path provides without the usual soname. A library file that exists but cannot load (a missing dependency) also counts as absent.

**What Ventorum does now.** It skips the PyTorch import only when it can load none of these libraries, and the reason says so: `No CUDA or ROCm driver library was found; PyTorch was not imported.` An explicit `VENTORUM_DEVICE=gpu` still imports PyTorch and reports what PyTorch finds. `VENTORUM_GPU_PROBE=0` turns the check off. On macOS the check does not run (MPS is not a GPU pipeline).

**Cost.** With a driver that the check cannot load, the `"auto"` device keeps the solve on the CPU while the GPU could run it. The result is correct; only the time differs. The check saves the PyTorch import, whose time and host memory are large next to a small solve; `python -X importtime -c "import torch"` shows the import time on a machine. A CUDA toolkit stub library can load, so the check then imports PyTorch, which reports no GPU; the answer stays correct and only the saved import is lost.

**How to remove the limit.** Set `VENTORUM_GPU_PROBE=0` on such a machine. A fuller fix would ask the operating system for the device (the driver files of `/proc/driver/nvidia`, or `nvidia-smi`), which needs a platform-specific reader and a test on each system.

## PL-23: Tenuon is experimental and builds from source

**Cause.** Tenuon is an optional CPU kernel library with no binary wheels yet. Installing the optional extra `tenuon>=0.7.0,<1.0` builds it from source on the host, and the build targets the host CPU features. The tuner cannot assume that Tenuon is faster or present on every machine.

**What Ventorum does now.** Tenuon is optional and inert. Without Tenuon, or with Tenuon installed and not selected, every result and every test stays the same. A capability probe checks the required functions, keywords and smoke calls; the version string alone does not decide availability. The tuner may choose Tenuon for the lattice kernels, the VJP kernels and the 3D panel CPU kernels only after the parity check passes on the machine, and it requires Tenuon to beat the earlier backends by more than the 3 % tie window. The 2D panel and the bodies kernels are manual choices. All wrapped kernels run in float64.

**Cost.** A user who wants Tenuon needs the build tools of the host. A source build takes time and can fail on a machine without a compatible compiler. On an unmeasured machine the tuner does not select Tenuon.

**How to remove the limit.** Ship binary wheels for the supported platforms. Then the extra can lose its experimental note, and the tie order can change only by an owner decision.

## Ground-sweep solve

The 3D panel ground solve defaults to
`SolverSettings.panel_ground_solver="auto"` (`PanelSolver` keyword
`ground_solver="auto"`). It reuses an anchor LU at each ground height
for CPU ground sweeps with Morino Kutta. Free air, GPU backends and
pressure Kutta use direct LU. The values `"direct"` and `"krylov"`
remain selectable. The dispatch record gives the method used, the
resolution reason, unit-onset iteration counts, relative residuals and
any direct fallback. Direct unit onsets, including anchors, record zero
iterations and a relative residual of `None`. This means direct LU,
residual not computed. Anchors factorize the work matrix in place, with
no extra copy or residual products. The Krylov solve still assembles
the dense matrix for each configuration.

## Work space of one solve

Before a solve, the lattice and panel solvers compare the dense work space of
the solve with the physical memory of the machine. When the work space is
larger, Ventorum gives a `RuntimeWarning` with the estimate, the limit and the
memory, and it solves the case (owner decision: warn and solve when memory is
short; the solve can be slow, and the allocation can fail).

The estimate is

    bytes = 8 * n^2 * matrices

with `n` the number of unknowns after symmetry [-] and `matrices` the number of
dense float64 work arrays of `n` by `n` values that the solver holds at its
peak. `8 * n^2` is the size of one such array [bytes]. With symmetry, `n` is
the panel count after the fold of the symmetry plane: a case with sideslip, or
with a roll or yaw rate, does not fold. The 3D panel method solves the panels
of its mesh, which is a half mesh when the geometry and the flow are
symmetric.

| solver | matrices | bytes per n^2 |
| --- | --- | --- |
| vlm | 2 | 16 |
| linear | 4 | 32 |
| nonlinear | 6 | 48 |
| panel3d | 4 | 32 |

On the GPU path the dense arrays have the element size of the selected
precision: 4 bytes in float32 and 8 bytes in float64 (`GPU_PRECISION_ITEMSIZE`
in `ventorum.utils.validation`). The GPU device term of the estimate of the
3D panel method uses the count of the table above:

| solver | GPU float32 bytes per n^2 | GPU float64 bytes per n^2 |
| --- | --- | --- |
| panel3d | 16 | 32 |

The GPU lattice solvers (`vlm`, `linear` and `nonlinear`) hold more device
arrays than their CPU counts. A case of a lifting line has its velocity
tensor, the system matrix and their copies in the dense solves. The nonlinear
solve adds the chordwise projection, the Jacobian and its LU factors. The
device lattice keeps the section polar tables. It also keeps its fixed velocity
tensor with the normal part in the solve precision (two sets when the strips
use section points). The vortex lattice keeps the normal part of this tensor,
and for its loads the fixed velocities at the load points in float64. The
device term therefore comes from measured device peaks (owner decision).

**The measurement.** The script `validation/gpu_memory_peaks.py` runs each
solve in a new process and reads the peak with
`torch.cuda.max_memory_allocated`. It solves each case with 2000 to 4000
unknowns. The cases of the lifting lines are:

- a tapered wing in free air;
- a swept tapered wing in ground effect;
- this swept wing with two section polars;
- the tapered wing in ground effect with quarter-chord points.

The cases of the vortex lattice are the first two of these and:

- the tapered wing with a flap in ground effect (its legs have hinge nodes);
- the swept wing in ground effect with fixed control points
  (`VLMSettings(fixed_control_points=True)`).

Each case runs with the Warp and with the PyTorch kernels. The PyTorch kernels
compute their pair sums in chunks that shrink when less device memory is free.
Their rows have the smallest chunk, so they give the memory that these kernels
need when little memory is free. With more free memory they use more. In many
cases they need more than the Warp kernels, because they copy arrays of the size
of the velocity tensor or of the matrices.

The solve peak of a row is the device memory of a solve of a lattice without
device data. It is the larger of two values. The first is the peak of the first
solve. The second is the peak of a second solve plus the device lattice caches,
which stay after a solve (column "caches"). The fixed tensors, the polar
tables and the load points are parts of the caches and have their own columns.
The script writes the records to `ventorum/utils/gpu_peak_records.py` and the
tables below. Do not edit them by hand, run the script again.

**The term of one case.** The device term has two parts
(`ventorum.utils.validation.gpu_dense_work_bytes`):

- The largest solve peak per unknown squared over the measured sizes and cases,
  without the polar tables and the load points. A margin of 5 %
  (`GPU_LLT_PEAK_MARGIN`) is added, and the value is rounded up to a whole byte.
  It is the value of the kernel backend that runs the solve. The optional Tenuon
  kernels are not measured, so they use the larger value. The peak per unknown
  squared falls with the size, because the arrays of size n and the constant
  workspace matter less. The value is thus an upper bound for the larger
  systems, where the check matters.
- The section polar tables of the lattice
  (`ventorum.gpu.memory.polar_table_bytes`), which do not grow with the square
  of the unknown count. They have one row per distinct section polar, with
  8 bytes per table point and 128 bytes per interval. The nonlinear solve has
  them twice and the other solves once. A wing with one polar has one small row.
  A wing with other polars at two sections has a blended polar on each strip
  between them. Its tables have one row per strip, and they can be larger than
  the margin.

A lattice whose strips all use the quarter-chord points in the section
equation needs less memory, so it has its own value. These are the lattices
with `section_point="quarter_chord"`, and those with `"auto"` when no surface
has a swept quarter-chord line (`ventorum.solvers.linear.LLTSettings`). With
the PyTorch kernels this value is not below the value with section points less
one set of fixed tensors. These kernels need more memory from the driver than
the peak of their tensors shows.

**The loads of the vortex lattice.** The vortex lattice frees its matrices
before the loads. The loads keep the fixed velocities at the load points on the
GPU: 72 bytes per unknown squared on a lattice without hinge nodes (three point
sets: the force points and the two leg midpoints) and 120 bytes per unknown
squared on a lattice with hinge nodes (five point sets). They are most of the
device memory of one solve. Above a limit of 768 MiB the loads keep no
velocities. The limit is at 3,344 unknowns without hinge nodes and at 2,590
unknowns with them (`ventorum.utils.validation.vlm_fixed_points_bytes`). The
device term is the larger need of the two steps:

- the solve, with the term above;
- the loads: the largest caches of the table below with the load points, and the
  same margin.

A solve with fixed control points in ground effect also checks the section
slope. This check solves the system of all panels in float64, one case at a
time (`ventorum.gpu.engine.check_section_ground`), so this kind of solve has its
own value.

A lattice that the GPU solved before still holds its fixed velocity tensors,
polar tables and load points. The next solve does not allocate them again, so
the check then counts only the rest of the term.

**The term of a batch.** A sweep or another batch needs more device memory than
one case. The check counts the cases that the GPU holds together: each further
case adds the largest warm peak of the table below, with the same margin. The
nonlinear GPU batch holds all its cases together, so its device memory grows
with the number of cases. The other GPU batches work in chunks of cases
(`ventorum.gpu.engine.linear_chunks` and `ventorum.gpu.engine.vlm_chunks`), and
each chunk uses the memory of the chunk before it. For a chunk of four or more
cases the count is on the safe side, because these cases share one
factorisation.

A batch that does not fit is divided. The GPU solves it in parts, and each part
has as many cases as fit in a fixed fraction of the free device memory
(`ventorum.utils.validation.GPU_PART_FRACTION`), one case at least. A smaller
part costs little time, and the rest of the memory is for the points below. The
results of a part go to the host before the next part starts. In a nonlinear
sweep out of ground effect, the first case of a part starts from the last case
of the part before it. When the GPU runs out of memory in a part, the path
releases the cached GPU data and tries this part once more. After a second
error, the parts get half the number of cases. The dispatch reason of the
results gives the number of parts. The results agree with those of the whole batch to round-off. Past
maximum lift, a sweep can have several roots, and round-off can change the root
that it finds (see [GPU guide](how_to_gpu.md)). Only a batch that does not fit is
divided, so a batch with enough memory keeps its bits.

**Near the limit.** The term counts the bytes of the tensors. A solve takes more
memory from the driver, so the check is not exact when the free memory is only
a little above the term:

- The PyTorch allocator takes its memory in segments and cannot use all parts of
  them. The margin covers this for the larger systems. A small system, a batch,
  or a wing with many polar tables can pass the check and then run out of
  memory.
- The PyTorch kernels copy the matrices of several cases to float64 in one block
  (at most `ventorum.gpu.kernels_torch.BLOCK_BYTES`), which often needs a new
  segment. When a block does not fit, the kernels halve its number of cases,
  down to one case. The copy of one large case can still be too large:
  a repeated solve can then pass the check, run out of memory, release the GPU
  data and solve on the GPU. Each such solve builds its device data again, so it
  is slower. With more free memory this does not occur. The Warp kernels make no
  such copies, and this range of the free memory is much smaller for them.
- The first GPU solve of a process also takes device memory outside the PyTorch
  allocator: the CUDA linear-algebra libraries put their code and their buffers
  there. The term does not count it. The last table below gives the measured
  amount.

After an out-of-memory error the path releases the GPU data and tries once more.
After a second one the CPU solves the case, and the result says so. The results
of both devices are correct in each of these cases.

On Windows, a solve that needs more device memory than is free can run
without an out-of-memory error, because the driver can move device memory to
the system memory. The check before the solve is then the only guard.

<!-- gpu-memory-peaks:start -->
<!-- Generated by validation/gpu_memory_peaks.py from ventorum/utils/gpu_peak_records.py. Do not edit: run the script again. -->

Measured on 2026-12-24 (linear, nonlinear) and 2026-12-25 (vlm) on the GPU NVIDIA GeForce GTX 1660 SUPER (PyTorch 2.6.0, CUDA 12.4, NVIDIA Warp 1.17.0, Python 3.12.10). Bytes per unknown squared [B]; n is the number of unknowns after the symmetry fold (the number of all panels for the fixed control points in ground effect). The solve peak is the larger of the first-solve peak and the warm peak plus the caches. The fixed tensors, the polar tables and the load points are parts of the caches. The two polars have 200 points each. The vortex lattice has 4 chordwise panels. The PyTorch rows use the smallest chunk of their pair sums.

| solver | precision | kernels | case | n | first-solve peak | caches | fixed tensors | polar tables | load points | warm peak | solve peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | float32 | warp | tapered wing in free air | 2000 | 60.47 | 35.87 | 32.00 | 0.00 | 0.00 | 24.79 | 60.66 |
| linear | float32 | warp | tapered wing in free air | 3000 | 57.74 | 33.77 | 32.00 | 0.00 | 0.00 | 24.10 | 57.87 |
| linear | float32 | warp | tapered wing in free air | 4000 | 57.62 | 33.39 | 32.00 | 0.00 | 0.00 | 24.32 | 57.71 |
| linear | float32 | warp | swept tapered wing in ground effect | 2000 | 60.59 | 35.88 | 32.00 | 0.00 | 0.00 | 24.91 | 60.80 |
| linear | float32 | warp | swept tapered wing in ground effect | 3000 | 57.82 | 33.78 | 32.00 | 0.00 | 0.00 | 24.18 | 57.96 |
| linear | float32 | warp | swept tapered wing in ground effect | 4000 | 57.68 | 33.40 | 32.00 | 0.00 | 0.00 | 24.38 | 57.78 |
| linear | float32 | warp | swept tapered wing in ground effect, two polars | 2000 | 74.12 | 49.42 | 32.00 | 13.54 | 0.00 | 24.91 | 74.33 |
| linear | float32 | warp | swept tapered wing in ground effect, two polars | 3000 | 66.84 | 42.80 | 32.00 | 9.02 | 0.00 | 24.18 | 66.98 |
| linear | float32 | warp | swept tapered wing in ground effect, two polars | 4000 | 64.44 | 40.16 | 32.00 | 6.76 | 0.00 | 24.38 | 64.54 |
| linear | float32 | warp | tapered wing in ground effect, quarter-chord points | 2000 | 44.26 | 19.59 | 16.00 | 0.00 | 0.00 | 24.88 | 44.47 |
| linear | float32 | warp | tapered wing in ground effect, quarter-chord points | 3000 | 41.77 | 17.75 | 16.00 | 0.00 | 0.00 | 24.16 | 41.91 |
| linear | float32 | warp | tapered wing in ground effect, quarter-chord points | 4000 | 41.52 | 17.26 | 16.00 | 0.00 | 0.00 | 24.37 | 41.62 |
| linear | float32 | torch | tapered wing in free air | 2000 | 76.08 | 35.87 | 32.00 | 0.00 | 0.00 | 40.41 | 76.28 |
| linear | float32 | torch | tapered wing in free air | 3000 | 73.66 | 33.77 | 32.00 | 0.00 | 0.00 | 40.03 | 73.79 |
| linear | float32 | torch | tapered wing in free air | 4000 | 73.43 | 33.39 | 32.00 | 0.00 | 0.00 | 40.14 | 73.53 |
| linear | float32 | torch | swept tapered wing in ground effect | 2000 | 76.08 | 35.88 | 32.00 | 0.00 | 0.00 | 40.41 | 76.29 |
| linear | float32 | torch | swept tapered wing in ground effect | 3000 | 73.66 | 33.78 | 32.00 | 0.00 | 0.00 | 40.03 | 73.80 |
| linear | float32 | torch | swept tapered wing in ground effect | 4000 | 73.43 | 33.40 | 32.00 | 0.00 | 0.00 | 40.14 | 73.54 |
| linear | float32 | torch | swept tapered wing in ground effect, two polars | 2000 | 89.62 | 49.42 | 32.00 | 13.54 | 0.00 | 40.41 | 89.83 |
| linear | float32 | torch | swept tapered wing in ground effect, two polars | 3000 | 82.69 | 42.80 | 32.00 | 9.02 | 0.00 | 40.03 | 82.83 |
| linear | float32 | torch | swept tapered wing in ground effect, two polars | 4000 | 80.20 | 40.16 | 32.00 | 6.76 | 0.00 | 40.14 | 80.30 |
| linear | float32 | torch | tapered wing in ground effect, quarter-chord points | 2000 | 59.79 | 19.59 | 16.00 | 0.00 | 0.00 | 40.41 | 60.00 |
| linear | float32 | torch | tapered wing in ground effect, quarter-chord points | 3000 | 57.64 | 17.75 | 16.00 | 0.00 | 0.00 | 40.03 | 57.78 |
| linear | float32 | torch | tapered wing in ground effect, quarter-chord points | 4000 | 57.29 | 17.26 | 16.00 | 0.00 | 0.00 | 40.14 | 57.40 |
| linear | float64 | warp | tapered wing in free air | 2000 | 115.56 | 67.60 | 64.00 | 0.00 | 0.00 | 48.17 | 115.77 |
| linear | float64 | warp | tapered wing in free air | 3000 | 113.66 | 65.77 | 64.00 | 0.00 | 0.00 | 48.03 | 113.80 |
| linear | float64 | warp | tapered wing in free air | 4000 | 113.07 | 65.15 | 64.00 | 0.00 | 0.00 | 48.02 | 113.17 |
| linear | float64 | warp | swept tapered wing in ground effect | 2000 | 115.56 | 67.62 | 64.00 | 0.00 | 0.00 | 48.17 | 115.79 |
| linear | float64 | warp | swept tapered wing in ground effect | 3000 | 113.66 | 65.79 | 64.00 | 0.00 | 0.00 | 48.03 | 113.82 |
| linear | float64 | warp | swept tapered wing in ground effect | 4000 | 113.07 | 65.16 | 64.00 | 0.00 | 0.00 | 48.02 | 113.18 |
| linear | float64 | warp | swept tapered wing in ground effect, two polars | 2000 | 129.09 | 81.16 | 64.00 | 13.54 | 0.00 | 48.17 | 129.33 |
| linear | float64 | warp | swept tapered wing in ground effect, two polars | 3000 | 122.69 | 74.81 | 64.00 | 9.02 | 0.00 | 48.03 | 122.84 |
| linear | float64 | warp | swept tapered wing in ground effect, two polars | 4000 | 119.83 | 71.92 | 64.00 | 6.76 | 0.00 | 48.02 | 119.95 |
| linear | float64 | warp | tapered wing in ground effect, quarter-chord points | 2000 | 83.39 | 35.45 | 32.00 | 0.00 | 0.00 | 48.17 | 83.62 |
| linear | float64 | warp | tapered wing in ground effect, quarter-chord points | 3000 | 81.63 | 33.75 | 32.00 | 0.00 | 0.00 | 48.03 | 81.78 |
| linear | float64 | warp | tapered wing in ground effect, quarter-chord points | 4000 | 81.04 | 33.13 | 32.00 | 0.00 | 0.00 | 48.02 | 81.16 |
| linear | float64 | torch | tapered wing in free air | 2000 | 115.56 | 67.60 | 64.00 | 0.00 | 0.00 | 48.17 | 115.77 |
| linear | float64 | torch | tapered wing in free air | 3000 | 113.66 | 65.77 | 64.00 | 0.00 | 0.00 | 48.03 | 113.80 |
| linear | float64 | torch | tapered wing in free air | 4000 | 113.07 | 65.15 | 64.00 | 0.00 | 0.00 | 48.02 | 113.17 |
| linear | float64 | torch | swept tapered wing in ground effect | 2000 | 115.56 | 67.62 | 64.00 | 0.00 | 0.00 | 48.17 | 115.79 |
| linear | float64 | torch | swept tapered wing in ground effect | 3000 | 113.66 | 65.79 | 64.00 | 0.00 | 0.00 | 48.03 | 113.82 |
| linear | float64 | torch | swept tapered wing in ground effect | 4000 | 113.07 | 65.16 | 64.00 | 0.00 | 0.00 | 48.02 | 113.18 |
| linear | float64 | torch | swept tapered wing in ground effect, two polars | 2000 | 129.09 | 81.16 | 64.00 | 13.54 | 0.00 | 48.17 | 129.33 |
| linear | float64 | torch | swept tapered wing in ground effect, two polars | 3000 | 122.69 | 74.81 | 64.00 | 9.02 | 0.00 | 48.03 | 122.84 |
| linear | float64 | torch | swept tapered wing in ground effect, two polars | 4000 | 119.83 | 71.92 | 64.00 | 6.76 | 0.00 | 48.02 | 119.95 |
| linear | float64 | torch | tapered wing in ground effect, quarter-chord points | 2000 | 83.39 | 35.45 | 32.00 | 0.00 | 0.00 | 48.17 | 83.62 |
| linear | float64 | torch | tapered wing in ground effect, quarter-chord points | 3000 | 81.63 | 33.75 | 32.00 | 0.00 | 0.00 | 48.03 | 81.78 |
| linear | float64 | torch | tapered wing in ground effect, quarter-chord points | 4000 | 81.04 | 33.13 | 32.00 | 0.00 | 0.00 | 48.02 | 81.16 |
| nonlinear | float32 | warp | tapered wing in free air | 2000 | 72.54 | 35.89 | 32.00 | 0.01 | 0.00 | 36.84 | 72.73 |
| nonlinear | float32 | warp | tapered wing in free air | 3000 | 69.74 | 33.78 | 32.00 | 0.00 | 0.00 | 36.09 | 69.87 |
| nonlinear | float32 | warp | tapered wing in free air | 4000 | 69.68 | 33.40 | 32.00 | 0.00 | 0.00 | 36.38 | 69.78 |
| nonlinear | float32 | warp | swept tapered wing in ground effect | 2000 | 72.66 | 35.91 | 32.00 | 0.01 | 0.00 | 36.96 | 72.87 |
| nonlinear | float32 | warp | swept tapered wing in ground effect | 3000 | 69.82 | 33.79 | 32.00 | 0.00 | 0.00 | 36.17 | 69.96 |
| nonlinear | float32 | warp | swept tapered wing in ground effect | 4000 | 69.74 | 33.41 | 32.00 | 0.00 | 0.00 | 36.44 | 69.84 |
| nonlinear | float32 | warp | swept tapered wing in ground effect, two polars | 2000 | 99.73 | 62.98 | 32.00 | 27.07 | 0.00 | 36.96 | 99.94 |
| nonlinear | float32 | warp | swept tapered wing in ground effect, two polars | 3000 | 87.87 | 51.84 | 32.00 | 18.04 | 0.00 | 36.17 | 88.01 |
| nonlinear | float32 | warp | swept tapered wing in ground effect, two polars | 4000 | 83.27 | 46.94 | 32.00 | 13.53 | 0.00 | 36.44 | 83.37 |
| nonlinear | float32 | warp | tapered wing in ground effect, quarter-chord points | 2000 | 48.59 | 19.61 | 16.00 | 0.01 | 0.00 | 29.18 | 48.80 |
| nonlinear | float32 | warp | tapered wing in ground effect, quarter-chord points | 3000 | 45.86 | 17.76 | 16.00 | 0.00 | 0.00 | 28.23 | 46.00 |
| nonlinear | float32 | warp | tapered wing in ground effect, quarter-chord points | 4000 | 45.65 | 17.27 | 16.00 | 0.00 | 0.00 | 28.49 | 45.75 |
| nonlinear | float32 | torch | tapered wing in free air | 2000 | 96.37 | 35.83 | 32.00 | 0.01 | 0.00 | 60.74 | 96.57 |
| nonlinear | float32 | torch | tapered wing in free air | 3000 | 93.69 | 33.78 | 32.00 | 0.00 | 0.00 | 60.04 | 93.82 |
| nonlinear | float32 | torch | tapered wing in free air | 4000 | 93.46 | 33.34 | 32.00 | 0.00 | 0.00 | 60.21 | 93.55 |
| nonlinear | float32 | torch | swept tapered wing in ground effect | 2000 | 96.37 | 35.85 | 32.00 | 0.01 | 0.00 | 60.74 | 96.58 |
| nonlinear | float32 | torch | swept tapered wing in ground effect | 3000 | 93.69 | 33.79 | 32.00 | 0.00 | 0.00 | 60.04 | 93.83 |
| nonlinear | float32 | torch | swept tapered wing in ground effect | 4000 | 93.46 | 33.35 | 32.00 | 0.00 | 0.00 | 60.21 | 93.56 |
| nonlinear | float32 | torch | swept tapered wing in ground effect, two polars | 2000 | 123.33 | 62.92 | 32.00 | 27.07 | 0.00 | 60.62 | 123.54 |
| nonlinear | float32 | torch | swept tapered wing in ground effect, two polars | 3000 | 111.73 | 51.84 | 32.00 | 18.04 | 0.00 | 60.04 | 111.87 |
| nonlinear | float32 | torch | swept tapered wing in ground effect, two polars | 4000 | 106.99 | 46.88 | 32.00 | 13.53 | 0.00 | 60.21 | 107.09 |
| nonlinear | float32 | torch | tapered wing in ground effect, quarter-chord points | 2000 | 68.32 | 19.61 | 16.00 | 0.01 | 0.00 | 48.91 | 68.53 |
| nonlinear | float32 | torch | tapered wing in ground effect, quarter-chord points | 3000 | 65.73 | 17.76 | 16.00 | 0.00 | 0.00 | 48.10 | 65.87 |
| nonlinear | float32 | torch | tapered wing in ground effect, quarter-chord points | 4000 | 65.49 | 17.27 | 16.00 | 0.00 | 0.00 | 48.33 | 65.59 |
| nonlinear | float64 | warp | tapered wing in free air | 2000 | 139.69 | 67.62 | 64.00 | 0.01 | 0.00 | 72.28 | 139.90 |
| nonlinear | float64 | warp | tapered wing in free air | 3000 | 137.68 | 65.78 | 64.00 | 0.00 | 0.00 | 72.03 | 137.81 |
| nonlinear | float64 | warp | tapered wing in free air | 4000 | 137.08 | 65.16 | 64.00 | 0.00 | 0.00 | 72.02 | 137.18 |
| nonlinear | float64 | warp | swept tapered wing in ground effect | 2000 | 139.69 | 67.65 | 64.00 | 0.01 | 0.00 | 72.28 | 139.92 |
| nonlinear | float64 | warp | swept tapered wing in ground effect | 3000 | 137.68 | 65.80 | 64.00 | 0.00 | 0.00 | 72.03 | 137.83 |
| nonlinear | float64 | warp | swept tapered wing in ground effect | 4000 | 137.08 | 65.17 | 64.00 | 0.00 | 0.00 | 72.02 | 137.19 |
| nonlinear | float64 | warp | swept tapered wing in ground effect, two polars | 2000 | 166.77 | 94.72 | 64.00 | 27.07 | 0.00 | 72.28 | 167.00 |
| nonlinear | float64 | warp | swept tapered wing in ground effect, two polars | 3000 | 155.72 | 83.85 | 64.00 | 18.04 | 0.00 | 72.03 | 155.87 |
| nonlinear | float64 | warp | swept tapered wing in ground effect, two polars | 4000 | 150.60 | 78.70 | 64.00 | 13.53 | 0.00 | 72.02 | 150.72 |
| nonlinear | float64 | warp | tapered wing in ground effect, quarter-chord points | 2000 | 91.91 | 35.48 | 32.00 | 0.01 | 0.00 | 56.66 | 92.14 |
| nonlinear | float64 | warp | tapered wing in ground effect, quarter-chord points | 3000 | 89.71 | 33.76 | 32.00 | 0.00 | 0.00 | 56.10 | 89.87 |
| nonlinear | float64 | warp | tapered wing in ground effect, quarter-chord points | 4000 | 89.23 | 33.14 | 32.00 | 0.00 | 0.00 | 56.20 | 89.35 |
| nonlinear | float64 | torch | tapered wing in free air | 2000 | 140.49 | 67.62 | 64.00 | 0.01 | 0.00 | 73.08 | 140.70 |
| nonlinear | float64 | torch | tapered wing in free air | 3000 | 137.98 | 65.78 | 64.00 | 0.00 | 0.00 | 72.33 | 138.11 |
| nonlinear | float64 | torch | tapered wing in free air | 4000 | 137.30 | 65.16 | 64.00 | 0.00 | 0.00 | 72.25 | 137.40 |
| nonlinear | float64 | torch | swept tapered wing in ground effect | 2000 | 140.96 | 67.65 | 64.00 | 0.01 | 0.00 | 73.55 | 141.20 |
| nonlinear | float64 | torch | swept tapered wing in ground effect | 3000 | 138.14 | 65.80 | 64.00 | 0.00 | 0.00 | 72.49 | 138.30 |
| nonlinear | float64 | torch | swept tapered wing in ground effect | 4000 | 137.42 | 65.17 | 64.00 | 0.00 | 0.00 | 72.37 | 137.54 |
| nonlinear | float64 | torch | swept tapered wing in ground effect, two polars | 2000 | 168.04 | 94.72 | 64.00 | 27.07 | 0.00 | 77.95 | 172.67 |
| nonlinear | float64 | torch | swept tapered wing in ground effect, two polars | 3000 | 156.19 | 83.85 | 64.00 | 18.04 | 0.00 | 72.49 | 156.34 |
| nonlinear | float64 | torch | swept tapered wing in ground effect, two polars | 4000 | 150.95 | 78.70 | 64.00 | 13.53 | 0.00 | 72.37 | 151.07 |
| nonlinear | float64 | torch | tapered wing in ground effect, quarter-chord points | 2000 | 107.51 | 35.48 | 32.00 | 0.01 | 0.00 | 72.26 | 107.74 |
| nonlinear | float64 | torch | tapered wing in ground effect, quarter-chord points | 3000 | 105.70 | 33.76 | 32.00 | 0.00 | 0.00 | 72.10 | 105.86 |
| nonlinear | float64 | torch | tapered wing in ground effect, quarter-chord points | 4000 | 105.10 | 33.14 | 32.00 | 0.00 | 0.00 | 72.07 | 105.21 |
| vlm | float32 | warp | tapered wing in free air | 2000 | 79.68 | 79.39 | 4.00 | 0.00 | 72.00 | 8.51 | 87.89 |
| vlm | float32 | warp | tapered wing in free air | 3000 | 77.85 | 77.66 | 4.00 | 0.00 | 72.00 | 8.08 | 85.73 |
| vlm | float32 | warp | tapered wing in free air | 4000 | 13.17 | 5.12 | 4.00 | 0.00 | 0.00 | 8.18 | 13.31 |
| vlm | float32 | warp | swept tapered wing in ground effect | 2000 | 79.84 | 79.39 | 4.00 | 0.00 | 72.00 | 8.42 | 87.81 |
| vlm | float32 | warp | swept tapered wing in ground effect | 3000 | 77.96 | 77.66 | 4.00 | 0.00 | 72.00 | 8.32 | 85.98 |
| vlm | float32 | warp | swept tapered wing in ground effect | 4000 | 13.22 | 5.13 | 4.00 | 0.00 | 0.00 | 8.24 | 13.36 |
| vlm | float32 | warp | tapered wing with a flap in ground effect | 2000 | 128.23 | 127.67 | 4.00 | 0.00 | 120.00 | 8.42 | 136.08 |
| vlm | float32 | warp | tapered wing with a flap in ground effect | 3000 | 13.79 | 5.80 | 4.00 | 0.00 | 0.00 | 8.32 | 14.12 |
| vlm | float32 | warp | tapered wing with a flap in ground effect | 4000 | 13.22 | 5.23 | 4.00 | 0.00 | 0.00 | 8.24 | 13.47 |
| vlm | float32 | warp | swept tapered wing in ground effect, fixed control points | 2000 | 35.12 | 25.92 | 5.00 | 0.00 | 18.00 | 27.34 | 53.26 |
| vlm | float32 | warp | swept tapered wing in ground effect, fixed control points | 3000 | 33.54 | 24.34 | 5.00 | 0.00 | 18.00 | 27.20 | 51.54 |
| vlm | float32 | warp | swept tapered wing in ground effect, fixed control points | 4000 | 33.06 | 23.94 | 5.00 | 0.00 | 18.00 | 27.19 | 51.13 |
| vlm | float32 | torch | tapered wing in free air | 2000 | 80.06 | 79.39 | 4.00 | 0.00 | 72.00 | 18.41 | 97.80 |
| vlm | float32 | torch | tapered wing in free air | 3000 | 78.10 | 77.66 | 4.00 | 0.00 | 72.00 | 18.11 | 95.77 |
| vlm | float32 | torch | tapered wing in free air | 4000 | 23.13 | 5.12 | 4.00 | 0.00 | 0.00 | 18.14 | 23.26 |
| vlm | float32 | torch | swept tapered wing in ground effect | 2000 | 80.06 | 79.39 | 4.00 | 0.00 | 72.00 | 24.41 | 103.81 |
| vlm | float32 | torch | swept tapered wing in ground effect | 3000 | 78.11 | 77.66 | 4.00 | 0.00 | 72.00 | 24.21 | 101.87 |
| vlm | float32 | torch | swept tapered wing in ground effect | 4000 | 29.19 | 5.13 | 4.00 | 0.00 | 0.00 | 24.20 | 29.33 |
| vlm | float32 | torch | tapered wing with a flap in ground effect | 2000 | 128.48 | 127.67 | 4.00 | 0.00 | 120.00 | 24.41 | 152.08 |
| vlm | float32 | torch | tapered wing with a flap in ground effect | 3000 | 29.68 | 5.80 | 4.00 | 0.00 | 0.00 | 24.21 | 30.01 |
| vlm | float32 | torch | tapered wing with a flap in ground effect | 4000 | 29.19 | 5.23 | 4.00 | 0.00 | 0.00 | 24.20 | 29.43 |
| vlm | float32 | torch | swept tapered wing in ground effect, fixed control points | 2000 | 35.00 | 25.73 | 5.00 | 0.00 | 18.00 | 27.77 | 53.50 |
| vlm | float32 | torch | swept tapered wing in ground effect, fixed control points | 3000 | 33.36 | 24.34 | 5.00 | 0.00 | 18.00 | 27.02 | 51.36 |
| vlm | float32 | torch | swept tapered wing in ground effect, fixed control points | 4000 | 33.06 | 23.94 | 5.00 | 0.00 | 18.00 | 27.19 | 51.13 |
| vlm | float64 | warp | tapered wing in free air | 2000 | 83.36 | 83.20 | 8.00 | 0.00 | 72.00 | 16.04 | 99.23 |
| vlm | float64 | warp | tapered wing in free air | 3000 | 81.77 | 81.66 | 8.00 | 0.00 | 72.00 | 16.02 | 97.68 |
| vlm | float64 | warp | tapered wing in free air | 4000 | 24.93 | 9.06 | 8.00 | 0.00 | 0.00 | 16.02 | 25.08 |
| vlm | float64 | warp | swept tapered wing in ground effect | 2000 | 83.37 | 83.20 | 8.00 | 0.00 | 72.00 | 16.40 | 99.60 |
| vlm | float64 | warp | swept tapered wing in ground effect | 3000 | 81.77 | 81.66 | 8.00 | 0.00 | 72.00 | 16.02 | 97.68 |
| vlm | float64 | warp | swept tapered wing in ground effect | 4000 | 25.04 | 9.06 | 8.00 | 0.00 | 0.00 | 16.13 | 25.20 |
| vlm | float64 | warp | tapered wing with a flap in ground effect | 2000 | 131.71 | 131.49 | 8.00 | 0.00 | 120.00 | 16.40 | 147.89 |
| vlm | float64 | warp | tapered wing with a flap in ground effect | 3000 | 25.48 | 9.81 | 8.00 | 0.00 | 0.00 | 16.02 | 25.83 |
| vlm | float64 | warp | tapered wing with a flap in ground effect | 4000 | 25.04 | 9.18 | 8.00 | 0.00 | 0.00 | 16.13 | 25.31 |
| vlm | float64 | warp | swept tapered wing in ground effect, fixed control points | 2000 | 36.61 | 30.74 | 10.00 | 0.00 | 18.00 | 24.02 | 54.76 |
| vlm | float64 | warp | swept tapered wing in ground effect, fixed control points | 3000 | 35.65 | 29.45 | 10.00 | 0.00 | 18.00 | 24.31 | 53.75 |
| vlm | float64 | warp | swept tapered wing in ground effect, fixed control points | 4000 | 34.77 | 28.84 | 10.00 | 0.00 | 18.00 | 24.01 | 52.85 |
| vlm | float64 | torch | tapered wing in free air | 2000 | 84.27 | 83.20 | 8.00 | 0.00 | 72.00 | 36.47 | 119.67 |
| vlm | float64 | torch | tapered wing in free air | 3000 | 82.11 | 81.66 | 8.00 | 0.00 | 72.00 | 36.09 | 117.75 |
| vlm | float64 | torch | tapered wing in free air | 4000 | 44.99 | 9.06 | 8.00 | 0.00 | 0.00 | 36.08 | 45.14 |
| vlm | float64 | torch | swept tapered wing in ground effect | 2000 | 84.32 | 83.20 | 8.00 | 0.00 | 72.00 | 48.67 | 131.87 |
| vlm | float64 | torch | swept tapered wing in ground effect | 3000 | 82.11 | 81.66 | 8.00 | 0.00 | 72.00 | 48.09 | 129.76 |
| vlm | float64 | torch | swept tapered wing in ground effect | 4000 | 57.05 | 9.06 | 8.00 | 0.00 | 0.00 | 48.14 | 57.20 |
| vlm | float64 | torch | tapered wing with a flap in ground effect | 2000 | 132.59 | 131.49 | 8.00 | 0.00 | 120.00 | 48.67 | 180.16 |
| vlm | float64 | torch | tapered wing with a flap in ground effect | 3000 | 57.55 | 9.81 | 8.00 | 0.00 | 0.00 | 48.09 | 57.90 |
| vlm | float64 | torch | tapered wing with a flap in ground effect | 4000 | 57.05 | 9.18 | 8.00 | 0.00 | 0.00 | 48.14 | 57.32 |
| vlm | float64 | torch | swept tapered wing in ground effect, fixed control points | 2000 | 50.60 | 30.74 | 10.00 | 0.00 | 18.00 | 38.21 | 68.95 |
| vlm | float64 | torch | swept tapered wing in ground effect, fixed control points | 3000 | 49.64 | 29.45 | 10.00 | 0.00 | 18.00 | 38.30 | 67.75 |
| vlm | float64 | torch | swept tapered wing in ground effect, fixed control points | 4000 | 48.76 | 28.84 | 10.00 | 0.00 | 18.00 | 38.01 | 66.84 |

The largest values over the cases and sizes, without the polar tables and the load points, and the device term of the code for one case. The code adds the polar tables of the lattice of each solve. The term of the loads of the vortex lattice is the one with three sets of load points below the size limit. The larger of the two terms counts.

| solver | precision | kernels | kind of the solve | largest solve peak | largest caches | largest warm peak | device term, solve | device term, loads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | float32 | torch | quarter-chord points | 60.00 | 19.59 | 40.41 | 65 | - |
| linear | float32 | torch | three-quarter-chord points | 76.30 | 35.88 | 40.41 | 81 | - |
| linear | float32 | warp | quarter-chord points | 44.47 | 19.59 | 24.88 | 47 | - |
| linear | float32 | warp | three-quarter-chord points | 60.80 | 35.88 | 24.91 | 64 | - |
| linear | float64 | torch | quarter-chord points | 83.62 | 35.45 | 48.17 | 90 | - |
| linear | float64 | torch | three-quarter-chord points | 115.79 | 67.62 | 48.17 | 122 | - |
| linear | float64 | warp | quarter-chord points | 83.62 | 35.45 | 48.17 | 88 | - |
| linear | float64 | warp | three-quarter-chord points | 115.79 | 67.62 | 48.17 | 122 | - |
| nonlinear | float32 | torch | quarter-chord points | 68.52 | 19.61 | 48.91 | 86 | - |
| nonlinear | float32 | torch | three-quarter-chord points | 96.58 | 35.85 | 60.74 | 102 | - |
| nonlinear | float32 | warp | quarter-chord points | 48.79 | 19.61 | 29.18 | 52 | - |
| nonlinear | float32 | warp | three-quarter-chord points | 72.87 | 35.91 | 36.96 | 77 | - |
| nonlinear | float64 | torch | quarter-chord points | 107.73 | 35.47 | 72.26 | 121 | - |
| nonlinear | float64 | torch | three-quarter-chord points | 145.59 | 67.65 | 77.95 | 153 | - |
| nonlinear | float64 | warp | quarter-chord points | 92.13 | 35.47 | 56.66 | 97 | - |
| nonlinear | float64 | warp | three-quarter-chord points | 139.93 | 67.65 | 72.28 | 147 | - |
| vlm | float32 | torch | all other cases | 32.08 | 7.66 | 24.41 | 34 | 84 |
| vlm | float32 | torch | fixed control points in ground effect | 35.49 | 7.73 | 27.77 | 38 | 28 |
| vlm | float32 | warp | all other cases | 16.08 | 7.66 | 8.51 | 17 | 84 |
| vlm | float32 | warp | fixed control points in ground effect | 35.26 | 7.92 | 27.34 | 38 | 28 |
| vlm | float64 | torch | all other cases | 60.16 | 11.49 | 48.67 | 64 | 88 |
| vlm | float64 | torch | fixed control points in ground effect | 50.94 | 12.74 | 38.30 | 54 | 33 |
| vlm | float64 | warp | all other cases | 27.89 | 11.49 | 16.40 | 30 | 88 |
| vlm | float64 | warp | fixed control points in ground effect | 36.76 | 12.74 | 24.31 | 39 | 33 |

These values leave out the device memory that the PyTorch allocator does not count. The next table gives this memory for the first solve of a new process (nonlinear, float32, 500 unknowns; the script takes the median over several processes).

| kernels | device memory outside the PyTorch allocator [MiB] |
| --- | --- |
| warp | 50.0 |
| torch | 52.0 |
<!-- gpu-memory-peaks:end -->

On the CPU, a single linear solve counts 4 arrays and the linear batch path
counts 7 arrays per case (see below).

The counts come from the code, from the arrays that are alive together at the
peak, not from a fit:

- `vlm`: the influence matrix and the LU copy of the dense solve.
- `linear`: the velocity tensor `(n, n, 3)` (3 arrays) and the system matrix.
  One single solve needs 4 arrays (the dense solve reuses the memory of the
  assembly temporaries). The batch path needs 7 per case, because it stacks
  the matrices and their LU copy; its count is in
  `DENSE_WORK_MATRICES_BATCH` (`ventorum.utils.validation`). Each path uses
  its own count: the single solve warns only when its real work space passes
  the limit, and the batch warns with its own count of 7 per case. The
  warning of either path is conservative when the work space is not larger
  than the limit, and the solve continues (owner decision: warn and solve).
- `nonlinear`: the default path uses the velocity tensor (3) and the Jacobian
  with its LU copy (2). The code count is 5; one more matrix is a margin that
  keeps the estimate an upper bound of the measured slope: 6 matrices, 48
  bytes per unknown squared. The slow test `test_estimate_is_at_least_the_measured_slope`
  (`tests/test_solver_memory_estimate.py`) measures the slope of each count.
  With `SolverSettings.nonlinear_low_memory=True` the solve works in blocks
  of target rows (block size `_LLT_BLOCK_ROWS` in `ventorum.solvers.core`):
  it evaluates a block of the velocity tensor, builds the Jacobian rows and
  the state vectors block by block, and keeps the Jacobian and its LU copy.
  A slender body with a washed tail in ground effect is the exception: its
  ground solve (`ventorum.bodies.coupling.ground_circulation`) assembles the
  surface influence and the image system as one full velocity tensor
  whatever the option, so its memory check uses the default count of 6
  matrices and its warning does not name the option. The experimental
  relaxed wake (`ventorum.solvers.relaxed_wake`) also keeps full tensors;
  its memory check counts the wake arrays only, and it does not read the
  option.
  The estimate is 8 (2 n^2 + 4 r n + 320 n) bytes for n unknowns and r
  block rows (at most n), counted from the code: the Jacobian and its LU copy
  (2 matrices, 16 bytes per unknown squared, `NONLINEAR_LOW_MEMORY_MATRICES`),
  the arrays of one block (`NONLINEAR_LOW_MEMORY_BLOCK_ARRAYS`: the block of
  the velocity tensor and the Jacobian rows) and the arrays
  of the size n (`NONLINEAR_LOW_MEMORY_STATE_VALUES`: the Newton and
  line-search states, the strip data and the sources of the influence). The
  sum is an upper bound of the peak of one case, because the block arrays and
  the LU copy are not alive at the same time. Both estimates are for the
  compiled kernels (Numba, Cython), which write the block directly. With the
  numpy reference kernels the loads need more memory than the solve (the
  Trefftz-plane kernel keeps full arrays of points by vortices), so the option
  does not lower the peak. The PyTorch and Tenuon kernels build the tensor per
  source of a block, so their peak can also be above the estimate. The tuner
  selects the numpy kernels only where they are the fastest backend. The slow
  test
  `test_low_memory_estimate_is_an_upper_bound_of_the_measured_peak`
  (`tests/test_nonlinear_block_memory.py`) checks it against the measured
  peak at several sizes. The default path is the fast one: it evaluates the
  kernel once per case. The low-memory path makes bit-identical results (with
  the numpy reference kernels: equal to round-off), but it is slower: it evaluates the kernel again in each pass over the blocks
  (the linear start, the first state and Jacobian, the Jacobian of each
  further Newton iteration and each batch of up to four line-search trials).
  A one-step solve needs three passes, and the time grows with the Newton
  iterations, the line searches and the restarts.
  `python validation/bench_nonlinear_low_memory.py` measures the cost on a
  machine. Use it only when the host memory of the default solve is too large.
  When the default nonlinear estimate is above the memory limit, the warning
  names the option and its cost where the option lowers the estimate: the
  host warning of a CPU solve and the host-term warning of a GPU solve (its
  CPU fallback case). The device warning of a GPU solve does not name the
  option, because the GPU nonlinear pipeline keeps its full tensors.
- `panel3d`: the largest group at the peak is the Trefftz strip terms (the
  distance matrix, its denominator and the two returned arrays), next to the
  body system, its work copy (the LU factors), the wake strip matrix and the
  ground image. A half mesh keeps one parity of the condition, or two body
  systems when the flow has asymmetric columns. The slow slope test checks
  that 4 is an upper bound of the measured slope.

The work space grows with the square of the unknown count, so a mesh with
twice the unknowns needs about four times the memory. The early check before a
mesh is built counts the smallest work space that the geometry allows: the
smallest per-solver count of dense matrices, with the symmetry fold when every
surface is symmetric. So it never warns before a real solve would need the
memory. The solve checks its real work space before it assembles.

The estimate is for one case. A batch of several cases can peak higher than one
case (the VLM batch stacks the matrices of its chunk), but the batch is bounded
by the batch cap below, not by this estimate: the cap is the smallest of the
tuned default and one eighth of the available memory (256 MiB for the lattice
and lifting-line batches), so the stack of a batch does not grow with the
number of cases. A batch and a sweep also hold the loads and the results of all
their cases. This part grows with the number of cases and is not in the
estimate.

On a GPU solve the dense arrays live in the device memory. Their element size
is the one of the selected precision: 4 bytes in float32 and 8 bytes in
float64. The GPU path compares the device term with the free device memory
after its dispatch decision and before it allocates. The checks before the GPU
path, at the mesh build and at the start of a solve, compare only the host
memory. With the `"auto"` setting they count the float64 arrays of a CPU solve,
and they do not import PyTorch or ask the GPU. With the forced `"gpu"` setting
they count the host term of a GPU solve (see below), and they do not read the
device memory.

When the free device memory is below the device term, the GPU path does not
refuse the case. It gives one warning, and the CPU solves the case (owner
decision: a case that needs more memory than is available is not refused).
This holds for a GPU that the user forced too. It is the only warning about the
device memory that the solve gives. A sweep or a batch of an inviscid solver is
one solve. A function that makes several solves, for example a viscous sweep, a
trim or a mesh study, gives one warning for each of them. This covers the
lattice, lifting-line, viscous and 3D panel solves and the time marches.

The lattice and lifting-line GPU path first releases the cached GPU data, reads
the free device memory again and tries once more. After a second short device
memory, a batch is divided into parts (see above), and a single case goes to the
CPU. A batch goes to the CPU only when the memory is too small for one of its
cases alone. Some cases are too large also without the cached data: their full
need is above the free memory plus all live GPU tensors of the process. Such a
case goes to the CPU at once (and such a batch to its parts), and the other
cached lattices keep their GPU data. The cases of a batch that differ in their
unknowns or in the ground presence form groups. Each group has its own check,
with the free memory after the groups before it.

The warning gives the estimate, the free device memory and the device. The
dispatch record of a lattice, lifting-line, viscous or 3D panel result gives the
same reason (`details["dispatch"]["reason"]`). A time march has no dispatch
record, so its notes give the reason. The CPU result is the result of a CPU run
of the same case.

Each result of such a fallback also has a result note (owner decision). The note
starts with `GPU device memory short`
(`ventorum.gpu.memory.NOTE_DEVICE_MEMORY`) and gives the reason of the fallback.
The reason is the estimate with the free device memory and the device, or the
text of one GPU out-of-memory error. The places of the note are:

- a solver result: `details["notes"]` and the warnings of the trust score. The
  trust score, the rating and the coefficients do not change;
- a time march: its notes, its trust notes and its trust warnings;
- a relaxed-wake result (`PanelSolver.solve_relaxed`): its `notes`;
- a result that combines several solves: its `notes`, once, with the text of the
  first solve. When only a part of the solves fell back, the note says so. These
  results are the derivatives (static, rate, height, control and dynamic) and
  the derivative matrix, the gradients of the lattice solvers, the trim, the
  mesh studies, and the numerical error bars.

The lattice fallback after two GPU out-of-memory errors has its own note
(`ventorum.gpu.pipeline.NOTE_OUT_OF_MEMORY`), and so do the harmonic and
time-domain marches after two out-of-memory errors.

The GPU lattice paths (vlm, linear, nonlinear) and the 3D panel path also use
host memory. The host term of a GPU solve is the constant
`GPU_HOST_FIXED_BYTES` = 281 * 1024^2 bytes (281 MiB): the largest measured
cold host peak of the one-time runtime buffers of PyTorch, CUDA, cuSOLVER and
NVIDIA Warp in one process over the GPU cases, rounded up to the next MiB.
The largest peak is a sweep case that imported matplotlib through
`analyze_sweep`. A sweep that does not plot no longer imports matplotlib, so
a process that does not plot stays below that peak. The constant stays an
upper bound for every process, including a process that plots. A GPU
nonlinear solve can hand an unsettled case to the CPU (see PL-2). The CPU then
solves one case with dense float64 arrays, so the host term of the nonlinear
solver adds one CPU dense case of host memory: the `nonlinear` row of the
float64 table above. With `SolverSettings.nonlinear_low_memory=True` the CPU
fallback case uses the low-memory estimate (2 matrices plus the block and
state terms, see the `nonlinear` note above), while the GPU device term
(the measured device peak) does not change with the option, because the GPU
pipeline keeps its full tensors. A slender body with a washed tail in
ground effect keeps the default count for its CPU fallback case, because that
case builds the full velocity tensor whatever the option. The host term is compared with the physical memory (the
total RAM) of the machine. When it is larger, Ventorum gives a
`RuntimeWarning` with the host estimate, its parts and the limit, and the
solve continues (warn and solve). The 3D panel path uses its own device
estimate (`ventorum.panel3d.gpu`).

## Batch memory caps

The lattice and lifting-line batch solvers keep the dense matrices of one
chunk below a cap (`ventorum.utils.memory`). The cap is the smallest of the
tuned default and one eighth of the available memory of the machine. The
VLM batch and the lifting-line batch use 256 MiB as the tuned default. The
ground sweep uses its tuned `chunk_mib` when the machine profile has one,
else 256 MiB. A machine that can report enough memory keeps the default,
so the chunks and the results do not change. A small machine gets smaller
chunks, and the results are the same: each case does the same operations in
a chunk as in one stack. The lifting-line batch is bit-identical. The VLM
batch is bit-identical in free air and agrees to round-off in ground
effect, where the fixed part and the wake part of the matrix are added in a
different order. A ground chunk of one case does not use the shared
fixed-part kernel cache, so it also agrees only to round-off. Thus the
result of a ground sweep can change at round-off with the free memory of
the machine. The test `test_cpu_batch_chunks_give_the_same_rows`
(`tests/test_ground_sweep_speed.py`) checks that a ground sweep with one case
per chunk gives the grid coefficients of one larger chunk to 1e-12 relative.
The difference comes from the chunk size and not from the chunk loop: a
direct batch call with several ground cases is bit-identical for every chunk
size.

Before a batch allocates, it estimates one case (matrix and factor). If one
case needs more than half of the available memory, Ventorum gives a
`RuntimeWarning` with the byte count of the case, the budget and the
available memory, and it solves the case (owner decision: warn and solve
when memory is short). The solve can be slow, and the allocation can fail.
A failed allocation stops with a `MemoryError` that gives the estimate and
the memory; Ventorum does not fall back to another method. A machine that
cannot report its memory uses the default cap and no estimate check.

## Kernel cache of a VLM sweep

A free-air VLM sweep keeps the fixed parts of its kernels in one cache for all
its angles (`ventorum.aero.vortex.kernel_cache_scope`): the fixed part of the
influence matrix `A` (2 bytes per panel squared) and the fixed-leg velocity
tensor `T` of the loads (36 bytes per panel squared, 77 MiB at 1500 panels). A
parallel alpha sweep shares the same cache between its worker calls.

A sweep of one angle has no reuse, so it does not keep `T`: the tensor is
computed, read once and dropped (`ventorum.aero.vortex._tensor_cache_policy`).
The `A` cache stays. Without `T` a one-angle sweep does not hold the 36 bytes
per panel squared of the tensor and does not spend the time to fill a tensor
that it reads only once. A sweep of more than one angle keeps `T`: each
further angle reads it instead of evaluating the fixed legs again.
`python validation/benchmark_suite.py` measures the sweep times on a
machine.

The results of a one-angle sweep change only at round-off: without the tensor
the velocities are summed in another order. The totals that sum the surface
forces can change in their last digits: `CDi_nearfield` always, `CY` and `Cn`
when they are not zero by symmetry, and in some cases `Cl`, `Cm`, `CL` or `e`
(for example on a tapered wing at a sideslip of 3 deg). `CDi` (Trefftz),
`CDp`, `CD_total`, `CY_farfield`, `Cn_trefftz`, the circulation and the
spanwise data stay bit-identical. A sweep of more than one angle keeps the
tensor, so its results stay bit-identical.


## Panel factor storage and configuration limits

The panel solver releases Morino LU factors after the unit solutions are
available, unless the configuration is a CPU Krylov anchor. It retains
pressure Kutta factors and anchor factors in order of most recent use.
At each solve call, the host factor budget is 25 % of physical memory.
The device factor budget is 50 % of free device memory plus the device
factors already held. The running group and its anchor stay available
until the group ends, even when they exceed a budget.

The solver retains at most 256 configurations, including free air. It
applies this bound at the start of each solve call, so one call can hold
more configurations until the next call. A later request rebuilds an
evicted configuration. Pressure Kutta also
refactorizes a retained configuration when its factors were released.
Direct results keep the same bits on the same machine and thread setting.
Retained Morino unit solutions need no new factorization for a repeated
condition. Dispatch records count released parity factors in
`factors_dropped` and evicted configurations in `configurations_evicted`.
These limits bound retained data. They do not replace the GPU memory fit
check or change the solver cache limits.

## Panel mesh node displacements

The 3D panel mesh builders and solvers raise `InputError` if any surface
has a non-zero leading-edge or trailing-edge node displacement [m].
This check also applies to cached solves, time marches and viscous coupling.
All-zero displacements give the same mesh and results as
`node_displacements=None`. This includes the strip normals and chord
lengths that the viscous correction uses.
Use the vortex lattice method to analyse the displaced surface.

## Acute VLM roots with incidence

The two halves of a nearly vertical symmetric wing can interact
strongly near their shared root. With nonzero root twist plus incidence,
the root load can grow as the mesh gets finer. The VLM raises
`ValidityError` if the opening is acute and the opposite half lies
within the [root separation limit](../theory/vortex_lattice.md).
The same check applies to a joined mirror pair. Check the root
dihedral and the sum of twist and incidence against the intended
geometry. Refinement alone cannot correct this problem.
