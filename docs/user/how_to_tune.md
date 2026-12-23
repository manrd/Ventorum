# Tune the machine

Run the tuner once after installation, and again after a hardware change:

```bash
ventorum-tune            # full run; or: python -m ventorum.hardware tune
ventorum-tune --quick    # skips the large cases
ventorum-tune show       # prints the stored profile and says if it matches this machine
ventorum-tune path       # prints the profile file path
```

A full run takes many minutes (more than ten on the reference machine). Use `ventorum-tune --quick` for a shorter run. Tuning through `ventorum_tune_machine` blocks the agent server until the run ends. Unset `VENTORUM_DISABLE_AUTOTUNE` before you start. When this flag is active, the tuner refuses to run because it cannot apply candidate profiles.

A manual Tenuon selection (`VENTORUM_KERNEL=tenuon`, `VENTORUM_GPU_KERNELS=tenuon` or the setters) does not apply during a tuner run. The tuner checks Tenuon again and applies each candidate itself, so it runs with the automatic kernel choice, also while the selection is refused (Tenuon cannot run, or its last parity check failed). After the run the kernel settings, the GPU precision and the device are the same as before it.

## Limit the load

On a laptop with limited cooling, start with a small CPU budget. To keep a progress log, redirect the output. The tuner flushes each line.

```bash
ventorum-tune --quick --max-threads 2 --no-gpu > tune.log
```

Use either option alone or use both together.

- `--max-threads N` sets a positive upper limit on the CPU threads for tuning. The tuner also respects process affinity and the Numba limit. The worker count times the kernel threads per worker stays within this budget. The limit also applies to CPU work in BLAS and PyTorch.
- `--no-gpu` keeps the PyTorch vortex kernels on the CPU. It skips GPU kernel trials, device cost models and GPU gradient trials. The hardware scan still reads the GPU name so the saved fingerprint matches this machine.

In Python, use `tune_machine(quick=True, max_threads=2, no_gpu=True)`. The limits apply during tuning. The profile records the budget in `measurements.limits`. Later solves use the measured settings and the usual defaults for missing entries. These options do not cap later solves or disable their GPU.

Before each worker search the tuner checks available memory. On Windows it uses the smaller of available RAM and remaining commit. On Linux it reads `MemAvailable`. Other systems use the free pages of `os.sysconf` when they have them. The estimate is 12 dense float64 arrays of the system order per worker, plus the temporaries of one kernel chunk (16 MB). The measured peak of a vortex-lattice sweep was 9.2 to 9.6 such arrays per worker. The tuner also reserves a quarter of the free memory. When the estimate limits the workers, the log and the measurements give the reason. If one worker does not fit, the tuner skips the entry. If no memory reading is available (for example on macOS, see [Known performance limits](performance_limits)), the tuner tries all worker counts. A MemoryError then stops the larger trials and keeps the completed ones. Other programs can still change the free memory during a trial.

## What the tuner measures

The tuner (`ventorum.hardware.tuner`) measures in this order:

1. For each size class (small, medium, large unless `--quick`), the fastest kernel backend for each kernel function (`tensor`, `influence`, `induced`, `trefftz`). Within 3 % of the fastest, Numba wins, then Cython, then Tenuon, then PyTorch, then numpy. Tenuon must beat the earlier backends by more than 3 % to be chosen.
2. With those backends active, the best thread count for one case that runs alone. In a full run the initial median uses at least five repeats. The tuner checks each proposed count again in pairs.
3. With those backends active, the best split of the cores for batches of independent cases (cases in parallel against threads per case), measured through the case runner, and, as a separate entry, the best choice for sweeps on one lattice (one batched sweep or a worker pool).
3b. For each solver family (`vlm`, `linear`, `nonlinear`) and size class, the kernel threads of a 33-case batch on the sweep path (`solve_batch` on the CPU). The initial median uses three repeats. The same paired check applies to each proposed count.
3c. In a full run, the CPU kernel backend of the 3D panel solver. The tuner times one cold free-air solve of each half mesh with Numba and with Tenuon. Tenuon is chosen only when the capability probe and parity check pass and it beats Numba by more than the 3 % tie window on every mesh. A quick run skips this step.

Before the tuner times CPU Tenuon kernels, it runs the CPU Tenuon capability probe and a fixed-input parity check against the numpy reference kernels. Each tuner run measures again and replaces the saved parity record, including a failed record. If the check fails, the tuner does not measure Tenuon, excludes it from the choices and stores the failed checks and reason in `settings.tenuon` and `measurements.tenuon`. Tenuon is added to the tuner measurements only after this gate passes. For a GPU, the tuner runs the GPU parity check again on each run and times the lattice sweeps with the GPU kernel backends. A full run also times the GPU backends of the gradient kernels (VJP). Both steps time their candidates separately for float32 and float64. Warp and PyTorch are candidates at both precisions; Tenuon is a candidate only at float64, where its lattice and VJP kernels run, after the GPU capability probe and machine parity check. Tenuon must beat the incumbent (Warp, or PyTorch where Warp cannot run) by more than 3 %; on a tie the incumbent stays. The tuner stores one choice per precision in `settings.gpu.kernels.<precision>` and in `settings.grad_vjp.<size class>.gpu.<precision>`, writes the GPU parity record to `settings.gpu.tenuon` and its summary to `measurements.gpu_tenuon_parity` (see [Run solves on the GPU](how_to_gpu.md#select-the-kernel-backend)). A float32 run never selects Tenuon from a tuned entry. A VJP candidate that runs out of GPU memory is not timed, and the log names it.

4. With a CUDA GPU and the GPU pipelines (see [Run solves on the GPU](how_to_gpu)), the cost model of the `"auto"` device: for the vortex lattice and the linear and nonlinear lifting lines, at a few panel counts, the times of sweeps of a few batch sizes on the CPU (with the settings of steps 1 to 3) and on the GPU.
4b. In a full run, the separate `panel3d` cost model. It measures one free-air condition on three half meshes, from small to the factory default mesh. Each call builds a new `PanelSolver` directly, so assembly, factorization and evaluation run on every repeat. The CPU uses Numba. The GPU assembles in float64 and solves in the selected precision. Both paths get a warm-up; GPU timings follow the active-clock warm-up. Each timing is the median of three repeats. A GPU winner must beat the CPU by more than 5 % and pass a separate measurement with the device order reversed. The model keeps the smaller CPU median and the larger GPU median. A quick run skips this step.
5. A full run also checks the entries used by the fixed single solves `single_vlm_n20_c4` and `single_vlm_n80_c4` and the fixed sweeps `sweep_vlm_n40_c4_33` and `sweep_linear_n80_33`. It compares each workload with and without its entry. A slowdown must exceed 2 % in the medians and in the paired differences after the noise allowance. The tuner then drops only the entry used by that workload and prints the reason.

It also records the GPUs that it finds and the torch device of the run.

## How the tuner checks thread counts

The baseline uses the full CPU budget of the run. A candidate must beat the baseline by more than 5 % in the initial medians. Both quick and full runs then check the candidate on the same workload. After one warm-up on each side, the tuner runs a pair in each order. It repeats these two pairs until it has at least the initial repeat count and at least 0.2 s of samples on each side. The full run uses the same procedure for the fixed workloads.

For each pair, the tuner subtracts the candidate time from the baseline time. The median of these differences estimates the gain. Their median absolute deviation (MAD) estimates the noise. The noise allowance is 2 x 1.4826 x MAD / sqrt(pairs). The factor 1.4826 converts the MAD to a standard deviation for normal noise, and the square root gives the uncertainty of the median gain. To keep the candidate, the baseline median must exceed 1.05 times the candidate median. The paired gain must also exceed 5 % of the candidate median plus the noise allowance. A batch check uses at least six pairs.

The procedure uses the [interleaved trials of Ali Abedi and Tim Brecht](https://doi.org/10.1145/3030207.3030229), the minimum sample duration of [Python timeit.autorange](https://docs.python.org/3/library/timeit.html#timeit.Timer.autorange), the [NIST/SEMATECH measure of spread](https://www.itl.nist.gov/div898/handbook/eda/section3/eda356.htm) and the normal-consistency factor of the MAD of [Peter J. Rousseeuw and Christophe Croux (1993)](https://doi.org/10.1080/01621459.1993.10476408).

Use `measurements.thread_entries` to see how many counts the tuner proposed, confirmed in pairs and kept. Each candidate's `check` record gives the number of pairs, the medians, the gain, the MAD (`noise_s`) and the noise allowance (`allowance_s`) in seconds.

## The profile

The tuner writes a JSON profile (schema 5) to the user configuration folder. The folder is `VENTORUM_CONFIG_DIR` when set, else the platform folder (see [Environment variables](environment)). Schema 2, 3 and 4 profiles still load.

If the system refuses the file (for example in a folder where the user cannot create files), the tuner gives one warning after one attempt. A former profile stays as it was, and `ventorum-tune` ends with exit code 1. In Python, `tune_machine` still returns the measured profile, with the entry `saved` set to `False`. Set `VENTORUM_CONFIG_DIR` to a folder that permits new files before you tune.

The profile stores the kernel choice per size class and kernel, the raw times, the worker plans and the thread counts that passed the checks. It also stores GPU limits, chunk sizes, the Cython thread mode (`openmp`, `python` or none) and the torch device. Batch thread counts use `batch_threads[family][size_class]`. The reader ignores the old flat form without a family and uses all available cores.

The panel entry is `settings.gpu.panel3d.<precision>`. It stores panel counts (`n`), cold solve times in seconds (`cpu`, `gpu`), the `winner` at each size and `crossover_panels`. The crossover interpolates the time ratio on logarithmic axes with the 5 % gain gate; it is null when no measured size passes the gate. Dispatch interpolates each device time as a power law in panel count, as for the lattice cost models. Each ground configuration counts one assembly and factorization. The dispatch reason names this profile entry. Older profiles, a quick run, or a missing entry for the selected precision use the fixed panel crossover in `ventorum.gpu.DEFAULT_PANEL3D_CROSSOVER`, and the reason names the default. The panel method never uses the VLM model.

The CPU Tenuon parity record uses new keys of schema 4: `settings.tenuon` holds `parity_ok`, `capability_key`, `version`, `checks`, `ventorum_version` and `check_suite` (a failed record also holds `failed` and `reason`); `measurements.tenuon` holds the capability set, the largest relative error per check (`max_rel`), the tolerances, the failed checks, the Ventorum version, the check-suite version, the seconds and the reason. Without a record, or with a record of another capability set, another check list, another Ventorum version or another check-suite version (or without the last two keys, as written by an older Ventorum), a tuned `tenuon` entry is never chosen. After a Ventorum update, run `ventorum-tune` again, or select Tenuon once by hand: a manual selection that passes the parity check writes the new record into the profile, and the tuned entry is valid again. The GPU record holds the same two keys. The separate GPU Tenuon parity record is `settings.gpu.tenuon` (with `measurements.gpu_tenuon_parity`). Schema 5 stores the GPU kernel backend choice per precision in `settings.gpu.kernels.<precision>` (`float32` or `float64`: `warp`, `torch`, or at `float64` only `tenuon`) and the timings per precision in `measurements.gpu_kernels`. The GPU entry of the gradient kernels, `settings.grad_vjp.<size class>.gpu.<precision>`, holds `warp`, `torch_kernels`, `torch` (the PyTorch reference copy) or, at `float64` only, `tenuon`; its timings are in `measurements.grad_vjp`. An older profile with one name for both precisions still loads: `tenuon` then applies to `float64` only, and every other name applies to both precisions. A profile without the entry uses the built-in default. Without an active machine profile, the CPU and GPU parity records are stored in `tenuon_parity.json` in the configuration folder; a failed record is reused until the tuner runs again or the file is deleted. A tuner run that saves the profile stores its new records in the profile and removes the entries of `tenuon_parity.json` that it measured again, so an older file record does not apply again when the profile is ignored or deleted. The CPU kernel backend of the 3D panel solver is `settings.panel3d_cpu.backend` (`numba` or `tenuon`); `measurements.panel3d_cpu` holds the raw times and the reason when the step is skipped. The 2D panel and bodies kernels are manual choices and are not tuned. The GPU 3D panel path also uses Tenuon only after a manual selection: the tuner chooses Tenuon for the lattice kernels, the VJP kernels and the CPU kernels of the 3D panel solver only.

Ventorum ignores profiles with an unsupported schema or a different machine fingerprint. It never starts the tuner on its own. Without a matching profile it uses built-in defaults.

The fingerprint includes the GPU name. After a GPU change, the old profile no longer matches: Ventorum warns once, uses the built-in defaults and asks you to run `ventorum-tune` again.

## Effect on results

Tuning can change the device and the speed. With float32, the GPU results agree with the float64 results of the CPU within the parity tolerance of the GPU tests, 2e-5 relative; [Select the precision](how_to_gpu.md#select-the-precision) gives the measured differences and their cases.

Run `ventorum-tune show` to check the stored file. A running process keeps the profile it loaded, even if another process writes a new one. Restart the process to load the new file. Set `VENTORUM_DISABLE_AUTOTUNE=1` to ignore the profile.

## Tuning inside a running program

`ventorum.hardware.tuner.tune_machine` sets the device, the precision and the active profile (candidate kernel and thread settings) for the whole process while it measures, and restores them at the end. A solve in another thread of the same process during the run uses these settings. Do not call it while other solves run in the same process. The command `ventorum-tune` runs in its own process and has no such problem. The agent tool `ventorum_tune_machine` refuses a tuning run while other tool calls run in the process, and refuses other tool calls while a tuning run is in progress.

## Background

For the backend precedence and the platform defaults, see [Force a kernel backend](how_to_backends). For the two levels of parallelism, see [Parallel execution and tuning](parallel.md). For the architecture, see the [software description](../design/index).
