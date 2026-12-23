# Parallel execution and tuning

Ventorum uses all the cores of the machine with no manual tuning, at two levels:

| Level | What runs in parallel | Who decides |
| --- | --- | --- |
| Inside one case | The compiled vortex kernels (Cython or Numba, as the tuner selects) run on several threads | Ventorum: the tuned thread count of the machine, else all cores |
| Across cases | Independent cases (sweep angles, batch cases, ground-effect grids, instances) run side by side | Ventorum: the tuned plan, else a default by case size |

With `n_jobs` `"auto"`, `"max"` or `-1`, the product of the cases in parallel and the threads per case never exceeds the number of cores. An explicit integer `n_jobs` runs that many cases in parallel (at most one worker per case). Up to the number of cores the same rule holds. A larger integer is the exception: each case then gets one kernel thread, and the product is larger than the number of cores. A case that runs inside a worker never starts a second pool. Inside a solve, the BLAS library runs on one thread, so that it does not compete with the kernel threads.

## Tuning

Run the tuner once after installation. Run it again after a hardware change.

A full run takes many minutes (more than ten on the reference machine). Use `ventorum-tune --quick` for a shorter run. Tuning through `ventorum_tune_machine` blocks the agent server until the run ends.

```bash
ventorum-tune            # full run, also available as python -m ventorum.hardware tune
ventorum-tune --quick    # skips the large cases
ventorum-tune --max-threads 2 --no-gpu  # limits CPU load and skips GPU workloads
ventorum-tune show       # prints the stored profile and says if it matches this machine
```

The tuner measures the kernel backend for each kernel function (tensor, influence, induced, trefftz), the best thread count for one case and the best split of the cores for batches. It checks small, medium and large cases. The quick run skips large cases. With a supported GPU, it also measures the cost model of the CPU and GPU paths (profile key `gpu`). It measures the VJP backend of the adjoint gradients (`grad_vjp`) and records the torch device (`torch_device`).

## GPU kernel backend choice

The GPU kernel backend (`gpu.kernels.<precision>`) is chosen from the three candidates NVIDIA Warp (when it can run), PyTorch and the optional Tenuon library, separately for float32 and float64. Tenuon is a candidate only at float64, and only when its capability probe and the machine parity check pass: the tuner runs the check on every run, and a failed check keeps Tenuon out of the timings and stores the failed record with its measured errors. Tenuon must beat the incumbent (Warp, or PyTorch where Warp cannot run) by more than 3 %; on a tie the incumbent stays. A float32 run never selects Tenuon from the tuned entry. The GPU step of the gradient kernels (`grad_vjp.<size class>.gpu.<precision>`) also times its candidates per precision with the same tie rule, and Tenuon only at float64. The GPU 3D panel, the 2D panel and the body paths and the dense LU solves are manual choices: they use Tenuon only after a manual kernel backend selection, not by the tuned choice, and stay off with the default backend. The tuner writes the parity record to `settings.gpu.tenuon` and its measurement to `measurements.gpu_tenuon_parity`.

The tuner stores the profile in the user configuration folder. Run `ventorum-tune path` to see the path. Ventorum never starts the tuner before an ordinary analysis. Without a matching profile it uses built-in defaults.

Tuning can change the device and the speed. With float32, the GPU results agree with the float64 results of the CPU within the parity tolerance of the GPU tests, 2e-5 relative; [Select the precision](how_to_gpu.md#select-the-precision) gives the measured differences and their cases.

## Kernel backend choice

The four kernel functions (velocity tensor, influence matrix, induced velocity, Trefftz normal wash) do not have to use the same backend. The tuner times each kernel function for each available backend (Numba, Cython, PyTorch; numpy only for small cases when a compiled backend is available) at each case size, and writes the fastest one to the profile. When backends are within 3 %, Numba wins (it needs no C compiler on reinstall), then Cython, then PyTorch, then numpy. At run time, `"auto"` uses the backend of the profile for the kernel function and the case size of the call. One solve can use two backends: this is the "hybrid" mode.

The backend of a call is resolved in this order:

1. `set_kernel_backend(x)` with `x` other than `"auto"`, or `VENTORUM_KERNEL=x` at start: `x` for all kernels. The profile does not apply.
2. `"auto"` with a matching profile: the profile entry for the kernel and the size class. If the entry is missing, or names a backend that is not available now, the default below is used.
3. `"auto"` without a profile: the default of the platform.

The default of the platform is Numba where it is installed on macOS (the Cython build has no OpenMP there, see [known performance limits](performance_limits)), and Cython where the extension is compiled on all other systems (else Numba). On macOS without Numba it is Cython. Without a compiled backend, it is numpy. The default never selects the PyTorch backend: the tuner selects it where it wins, or you force it with `VENTORUM_KERNEL=torch`.

| Environment variable | Effect |
| --- | --- |
| `VENTORUM_CONFIG_DIR` | Folder of the profile |
| `VENTORUM_DISABLE_AUTOTUNE=1` | Ignore the profile, use the defaults and refuse tuning runs |
| `VENTORUM_KERNEL=numpy` | Force the numpy reference kernels for all kernel functions (overrides the profile) |
| `VENTORUM_KERNEL=numba` | Force the compiled Numba kernels for all kernel functions (overrides the profile) |
| `VENTORUM_KERNEL=cython` | Force the compiled Cython kernels for all kernel functions (OpenMP threads; Python threads on macOS, see [known performance limits](performance_limits)) |
| `VENTORUM_KERNEL=torch` | Force the PyTorch kernels for all kernel functions (float64 only; device from `VENTORUM_TORCH_DEVICE`) |
| `VENTORUM_TORCH_DEVICE` | Torch device: `cpu`, `cuda` or `cuda:N`; default is `cuda` when a CUDA GPU is available, else `cpu` (Apple `mps` is not used: it has no float64) |
| `VENTORUM_TORCH_CHUNK` | Target number of float64 values in the largest temporary of one torch chunk (default `2.0e7`); the results do not depend on it |

The full table of all environment variables is in [Environment variables](environment).

## Settings for experts

| Function | Setting | Meaning |
| --- | --- | --- |
| `analyze_sweep`, `alpha_sweep` | `n_jobs` | Vortex lattice: `"auto"` (default): one batch for a small lattice (at most 400 panels), else the tuned plan or the default; an integer: that many cases in parallel; `-1`: one case per core. Lifting lines: not used (one batch for all angles) |
| `GroundEffectSweep` | `n_jobs` | The same, for the cases of the grid (an argument of the constructor, not of `run_sweep`) |
| `run_parallel_instances` | `max_concurrent_instances` | Instances in parallel; each runs its own cases inside its worker |

With several workers, divide the available cores by the worker count to get the kernel threads per case. With one worker, `run_cases` keeps the plan source for the dispatch record. A forced thread count takes precedence. Otherwise each single solve uses its tuned count for the actual lattice size, then the serial plan count if there is no tuned count. A solve that processes several cases together uses the batch count for its solver family and size.

The [tuner](how_to_tune) checks free memory before it compares worker counts. Its load limits apply only to the tuning run.

The same division applies when a tuned worker count is reduced to the number
of available cases. `plan_parallel` refuses invalid job counts even for one case. A
profile with a nonpositive worker or thread count uses the default plan.
An instance solved directly with `analyze` or `analyze_sweep` has status
`completed` and clears an earlier error. The case manager can select it as
an optimum. Constructor shorthand values must agree with an explicit flight
condition.

## Old names

| Old name | Canonical name | Status |
| --- | --- | --- |
| `n_workers` | `n_jobs` | Removed; a call with `n_workers=` raises `TypeError`. In the MCP tool the key `n_workers` is refused with a hint to use `n_jobs`. |
| `solver="horseshoe"`, `solver="lattice"` | `solver="vlm"` | Still work with a `FutureWarning` that names the new name. |
| `solver="llt"`, `solver="linear_llt"` | `solver="linear"` | Still work with a `FutureWarning` that names the new name. |

:::{note}
The PyTorch backend runs the verified kernels on the CPU or on a CUDA GPU (select it in the profile or force it with `VENTORUM_KERNEL=torch`). The tuner records the GPUs that it finds and the torch device of its run. With the PyTorch kernel backend the linear solve stays on the CPU; the GPU pipelines ([Run solves on the GPU](how_to_gpu)) solve on the GPU.
:::
