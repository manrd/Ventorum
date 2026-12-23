# Software description

This document describes the architecture of Ventorum: the packages, the data flow, the kernel backends, the tuner and the parallelism.

## Packages

| Package | Responsibility |
| --- | --- |
| `ventorum.core` | Data types (geometry, flight condition, settings, results), constants, errors, trust score, JSON input and output |
| `ventorum.geometry` | Lattice of strips and panels from the surfaces, spanwise spacing, mesh convergence studies |
| `ventorum.aero` | Vortex kernels (horseshoe induced velocity in four backends), system assembly and ground images, loads, section polars, XFOIL |
| `ventorum.solvers` | Solver classes (vortex lattice, linear and nonlinear lifting line, Fourier) and their selection by name |
| `ventorum.hardware` | Hardware detection, machine fingerprint, machine profile, tuner (`ventorum-tune`) |
| `ventorum.utils` | Parallel plan and thread policy (`parallel.py`), validation, JSON helpers |
| `ventorum.ground_effect` | Ground-effect analysis, sweeps, stability derivatives and plots |
| `ventorum.agent` | Tool interface for AI agents: schemas, strict parsing, MCP server, command line |
| `ventorum.visualization` | Plots of geometry, distributions, polars, wake and Trefftz plane |
| `ventorum.reference` | Independent analytic solutions used by the verification |
| `ventorum.instance` | Stateful case objects (`Ventorum`) and parallel runs of several instances |

## Data flow of one analysis

1. The user gives an `Aircraft` (or a `LiftingSurface`), a `FlightCondition` and `SolverSettings`.
2. `solvers.factory` selects the solver class from `solver_type`.
3. `geometry.lattice.build_lattice` builds the strips and panels in body axes.
4. `aero.system` places the wake and the ground images, and assembles the influence matrix with `aero.vortex`.
5. The solve runs inside `utils.parallel.solve_threads`, which sets the kernel thread count, limits BLAS to one thread, and stores the panel count for the backend resolver.
6. Each kernel call resolves its backend with `aero.vortex.kernel_backend_for` (one backend per kernel function and size class; see below).
7. The solver solves for the circulation (one linear solve, or Newton iteration for the nonlinear lifting line).
8. `aero.loads` computes the forces and moments, the Trefftz-plane induced drag and the section data.
9. `core.trust` evaluates the trust score, and the solver returns a `SolverResult`.

## Kernel backends and the resolver

The four kernel functions have fixed keys: `"tensor"` (`horseshoe_velocity_tensor`), `"influence"` (`influence_matrix`), `"induced"` (`induced_velocity`) and `"trefftz"` (`trefftz_normalwash`).

Six backends exist: `"numpy"` (the reference kernels in `aero/vortex.py`), `"numba"` (compiled kernels in `aero/vortex_numba.py`), `"cython"` (compiled C kernels in `aero/vortex_cython.pyx`), `"torch"` (PyTorch tensors on CPU or CUDA in `aero/vortex_torch.py`, float64 only), `"tenuon"` (the optional Tenuon CPU kernels, lazy loaded, float64 only) and `"auto"` (select per call, not a kernel). The capability probe and parity record of Tenuon live in `ventorum.utils.tenuon` and `ventorum.utils.tenuon_parity`.

`kernel_backend_for(kernel, n_panels)` resolves the backend of one call. The precedence is fixed:

1. Forced backend: `set_kernel_backend(x)` with `x` other than `"auto"`, or `VENTORUM_KERNEL=x` at start. It applies to all kernels. The profile does not apply. A forced backend that is not available falls back as `get_kernel_backend` does. A manual `"tenuon"` choice runs the parity check once when there is no valid record, and refuses on failure. Without an active profile the record goes to `tenuon_parity.json` in the configuration folder; failed records are saved and reused until the tuner runs again or the file is deleted.
2. Profile: with `"auto"` and a matching machine profile, the entry `settings["kernels"][size_class][kernel]` wins. A missing entry, or one that names a backend that is not available now, falls back to the platform default. It raises no error and writes no warning on each call. A tuned `"tenuon"` entry also needs a valid Tenuon parity record for the current capability set.
3. Platform default: with `"auto"` and no profile, macOS uses Numba if installed, else Cython if compiled, else numpy. All other systems use Cython if compiled, else Numba if installed, else numpy. The default never selects the PyTorch or Tenuon backend.

The size class comes from `solve_threads(n_panels)` when the call runs inside a solve, else from the source count of the call. One solve can use two backends at once (hybrid mode, for example Cython for the influence matrix and Numba for the tensor). All backends agree with the numpy reference to round-off (see `tests/test_kernels.py`).

## The tuner and the profile schema

Run the tuner once after installation, and again after a hardware change:

```bash
ventorum-tune            # full run; or: python -m ventorum.hardware tune
ventorum-tune --quick    # skips the large cases
ventorum-tune show       # prints the stored profile and says if it matches this machine
ventorum-tune path       # prints the profile file path
```

The tuner (`hardware/tuner.py`) measures in this order. Before it measures CPU Tenuon, it runs the CPU Tenuon capability probe and the fixed-input parity check once per process and records the result; the GPU kernel backend has its own capability probe and machine parity check. First, for each size class (small, medium, large unless `quick=True`), it times each available backend for each of the four kernels directly, with all cores. It skips numpy at medium and large when a compiled backend exists. Within 3 % of the fastest, Numba wins, then Cython, then Tenuon, then PyTorch, then numpy. Next, with the selected backends active, it measures the best thread count for one case alone, and the best split of the cores for batches. A full run also times the CPU kernel backend of the 3D panel solver, Numba against Tenuon, and keeps Tenuon only when it is faster by more than 3 % on every mesh. It also records the GPUs that it finds and the torch device of the run. On a GPU it times the lattice sweeps per precision with the available GPU kernel backends (Warp and PyTorch; Tenuon is timed at float64 only, when the capability probe and the machine parity record are ok; Tenuon must beat the incumbent by more than the 3 % tie margin) and the VJP backends with the same rules (per precision, Tenuon at float64 only), and stores the optional GPU Tenuon parity record.

`ventorum.hardware.profile` defines `SCHEMA_VERSION = 5`. Ventorum also reads schemas 2, 3 and 4. It uses built-in defaults for missing entries. It ignores a profile with an unsupported schema or a different machine fingerprint. The fingerprint includes the GPU name, so a GPU change makes the profile not match: Ventorum warns once and uses the defaults until `ventorum-tune` runs again.

- `settings["kernels"][size_class][kernel]` stores the backend. `measurements["kernels"][size_class][kernel][backend]` stores the raw times in seconds.
- `settings` also stores `cython_threads` (`"openmp"`, `"python"` or `None`), `torch_device`, `single`, `batch`, `grad_vjp`, `chunk_mib` per path and the GPU settings. The latter include `min_work` and `min_cases` per lattice solver family.
- `settings["batch_threads"][family][size_class]` records a thread count only if it beats all cores by more than 5 %. The reader ignores the old flat form per size class.
- Schema 4 adds `settings.gpu.panel3d.<precision>` for cold panel solves. It stores panel counts (`n`), CPU and GPU times in seconds (`cpu`, `gpu`), the `winner` at each size and `crossover_panels`. The CPU LU choice (`cpu_lu`) is in the precision entry and in `settings.gpu.panel3d.cpu_lu`. `measurements.panel3d` holds the raw rows, checks and LU measurements (with the PyTorch import cost that a machine without a GPU driver adds to the PyTorch LU), or the reason the tuner skipped the step. Without a model for the selected precision, the panel method uses its fixed crossover.
- Schema 4 also holds the CPU Tenuon parity record: `settings["tenuon"]` has `parity_ok`, `capability_key`, `version`, `checks`, `ventorum_version` and `check_suite` (a failed record also has `failed` and `reason`); `measurements["tenuon"]` has the capability set, `max_rel` per check, the tolerances, the failed checks, the Ventorum version, the check-suite version, the seconds and the reason. A tuned `tenuon` entry is ignored without a matching record. A record of another Ventorum version or another version of the check suite (`CHECK_SUITE_VERSION`, raised when a check changes), or a record without these two keys, does not match; the GPU record holds the same two keys with the same rule. The CPU kernel backend of the 3D panel solver is `settings.panel3d_cpu.backend`, with raw times in `measurements.panel3d_cpu`.
- Schema 4 also stores the separate optional `settings.gpu.tenuon` parity record (parity result, version, GPU name, capability set, tolerances, worst errors, family results and errors of the machine parity check; `measurements.gpu_tenuon_parity` keeps its summary). A missing, stale or failed record keeps GPU Tenuon unselected. The tuner times Tenuon only after an ok parity record and keeps the incumbent on a tie (see [Run solves on the GPU](../user/how_to_gpu.md#select-the-kernel-backend)).
- Without an active machine profile, the CPU and GPU Tenuon parity records are stored in `tenuon_parity.json` in the configuration folder: one entry per backend, keyed by the Tenuon version, the capability key, the machine fingerprint, the Ventorum version and the check-suite version (the GPU entry also stores the GPU name). An entry without the last two keys is stale. A failed record is saved and reused; the tuner always measures again and replaces the record, and a tuner run that saves the profile removes the file entries that it measured again. A missing, stale or unreadable file gives no record. A missing configuration folder is created for this file only (never a machine profile); a folder that cannot be created or refuses new files warns once and keeps the record in memory. The record in the memory of a process is the one of its last check, so it applies before the record of the profile and of the file.
- Schema 5 changes the GPU kernel backend choice to one entry per precision: `settings.gpu.kernels.<precision>` (`float32` or `float64`) is `warp`, `torch` or, at `float64` only, `tenuon`, and `measurements.gpu_kernels` stores the timings per precision. The tuner times the candidates separately for `float32` and `float64`; Tenuon is a candidate only at `float64`, and a `float32` run never selects Tenuon from the tuned entry. A schema-4 profile with the old scalar `settings.gpu.kernels` still loads: `warp` and `torch` apply to both precisions, and `tenuon` applies to `float64` only. The GPU entry of `grad_vjp` follows the same rule: `settings.grad_vjp.<size class>.gpu.<precision>` is `warp`, `torch_kernels`, `torch` (the PyTorch reference copy) or, at `float64` only, `tenuon`, and one name of an older profile still loads.

The tuner never runs before an ordinary analysis. Tuning can change the device and the speed. With float32, the GPU results agree with the float64 results of the CPU within the parity tolerance of the GPU tests, 2e-5 relative; [Select the precision](../user/how_to_gpu.md#select-the-precision) gives the measured differences and their cases.

## Parallelism

Ventorum uses all cores with no manual tuning, at two levels:

| Level | What runs in parallel | Who decides |
| --- | --- | --- |
| Inside one case | The compiled vortex kernels run on several threads | Ventorum: the tuned thread count of the machine, else all cores |
| Across cases | Independent cases (sweep angles, batch cases, ground-effect grids, instances) run side by side | Ventorum: the tuned plan, else a default by case size |

`solve_threads(n_panels)` is the context of one solve: it sets the kernel thread count of the calling thread, limits BLAS to one thread so that the two thread pools do not compete, and stores the panel count for the backend resolver. `plan_parallel` selects workers and threads per worker; the product never exceeds the core count. `case_executor` runs the cases, and each worker keeps its share of the threads. A case that runs inside a worker never starts a second pool. See [Parallel execution and tuning](../user/parallel).

## The Cython thread paths

The Cython kernels take a `num_threads` argument and loop over the evaluation points with `prange`. With OpenMP (Linux and Windows builds), the kernel splits its rows itself. Without OpenMP (the default macOS build), Ventorum splits the evaluation points into row blocks and runs one kernel call per block on Python threads; the kernels release the GIL, so the blocks run in parallel. Each row is computed alone, so both paths give the same result. See [Known performance limits](../user/performance_limits).

## Known limits

Ventorum must use the full speed of each machine. Cases where it does not yet do so are listed in [Known performance limits](../user/performance_limits). Each entry gives the cause, what Ventorum does now, what it costs, and what must happen to remove the limit.

## Design decisions

The design decisions and their reasons are kept in the owner's conceptual design document and are copied here when they become stable.

## Recovery audit

The recovery audit gives a decision for every component of the original code. The original code is not in this repository any more; the audit is the record of how its methods came to the verified core.

```{toctree}
:maxdepth: 1

recovery_audit
performance_architecture
```
