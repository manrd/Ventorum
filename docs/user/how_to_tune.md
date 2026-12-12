# Tune the machine

Run the tuner once after installation, and again after a hardware change:

```bash
ventorum-tune            # full run; or: python -m ventorum.hardware tune
ventorum-tune --quick    # skips the large cases
ventorum-tune show       # prints the stored profile and says if it matches this machine
ventorum-tune path       # prints the profile file path
```

A full run takes many minutes (more than ten on the reference machine). Use `ventorum-tune --quick` for a shorter run. Tuning through `ventorum_tune_machine` blocks the agent server until the run ends. Unset `VENTORUM_DISABLE_AUTOTUNE` before you start. When this flag is active, the tuner refuses to run because it cannot apply candidate profiles.

## What the tuner measures

The tuner (`ventorum.hardware.tuner`) measures in this order:

1. For each size class (small, medium, large unless `--quick`), the fastest kernel backend for each kernel function (`tensor`, `influence`, `induced`, `trefftz`). Within 3 % of the fastest, Numba wins, then Cython, then PyTorch, then numpy.
2. With those backends active, the best thread count for one case that runs alone. An entry is written only when its median time beats all cores by more than 5 % (median of at least 5 repeats); else single solves use all cores.
3. With those backends active, the best split of the cores for batches of independent cases (cases in parallel against threads per case), measured through the case runner, and, as a separate entry, the best choice for sweeps on one lattice (one batched sweep or a worker pool).
3b. With those backends active, for each solver family (`vlm`, `linear`, `nonlinear`) and size class, the kernel threads of one case inside a 33-case batch on the sweep path (`solve_batch` with the CPU path). A cell is written (`batch_threads[family][size_class]`) only when its median time beats all cores by more than 5 % (median of 3 repeats); else the sweeps use all cores. A profile with the old flat form (per size class, without the family) still loads; the reader ignores that form and uses all cores.
4. With a CUDA GPU and the GPU pipelines (see [Run solves on the GPU](how_to_gpu)), the cost model of the `"auto"` device: for the vortex lattice and the linear and nonlinear lifting lines, at a few panel counts, the times of sweeps of a few batch sizes on the CPU (with the settings of steps 1 to 3) and on the GPU.
4b. In a full run, the separate `panel3d` cost model. It measures one free-air condition on three half meshes, from small to the factory default mesh. Each call builds a new `PanelSolver` directly, so assembly, factorization and evaluation run on every repeat. The CPU uses Numba. The GPU assembles in float64 and solves in the selected precision. Both paths get a warm-up; GPU timings follow the active-clock warm-up. Each timing is the median of three repeats. A GPU winner must beat the CPU by more than 5 % and pass a separate measurement with the device order reversed. The model keeps the smaller CPU median and the larger GPU median. A quick run skips this step.
5. A full run ends with a self-check. It times the fixed single solves `single_vlm_n20_c4` and `single_vlm_n80_c4` with and without the single entries, and the fixed sweeps `sweep_vlm_n40_c4_33` and `sweep_linear_n80_33` with and without the batch entries. If either single workload is slower with the entries by more than 2 %, it drops all single entries and prints why; if either sweep workload is slower by more than 2 %, it drops all batch entries.

It also records the GPUs that it finds and the torch device of the run.

## The profile

The tuner writes a JSON profile (schema 4; schema-2 and schema-3 profiles still load) to the user configuration folder. The folder is `VENTORUM_CONFIG_DIR` when set, else the platform folder (see [Environment variables](environment)). The profile stores the kernel choice per size class and kernel, the raw times, the thread plan, the single-case threads (only entries that beat all cores by more than 5 %), the threads of one case inside a batch per solver family and size class (`batch_threads[family][size_class]`, only cells that beat all cores by more than 5 %), the GPU limits, the chunk sizes, the Cython thread mode (`openmp`, `python` or none) and the torch device. A profile with the old flat `batch_threads` form (per size class, without the family) still loads; the reader ignores that form and uses all cores.

The panel entry is `settings.gpu.panel3d.<precision>`. It stores panel counts (`n`), cold solve times in seconds (`cpu`, `gpu`), the `winner` at each size and `crossover_panels`. The crossover interpolates the time ratio on logarithmic axes with the 5 % gain gate; it is null when no measured size passes the gate. Dispatch interpolates each device time as a power law in panel count, as for the lattice cost models. Each ground configuration counts one assembly and factorization. The dispatch reason names this profile entry. Older profiles, a quick run, or a missing entry for the selected precision use the fixed panel crossover in `ventorum.gpu.DEFAULT_PANEL3D_CROSSOVER`, and the reason names the default. The panel method never uses the VLM model.

Ventorum ignores profiles with an unsupported schema or a different machine fingerprint. It never starts the tuner on its own. Without a matching profile it uses built-in defaults.

The fingerprint includes the GPU name. After a GPU change, the old profile no longer matches: Ventorum warns once, uses the built-in defaults and asks you to run `ventorum-tune` again.

## Effect on results

Tuning can change the device and the speed. With float32, relative differences are about 1e-7 to 1e-6 for small lattices, up to about 2e-5 on larger lattices and sweeps (the parity tolerance of the GPU tests).

Run `ventorum-tune show` to check the stored file. A running process keeps the profile it loaded, even if another process writes a new one. Restart the process to load the new file. Set `VENTORUM_DISABLE_AUTOTUNE=1` to ignore the profile.

## Tuning inside a running program

`ventorum.hardware.tuner.tune_machine` sets the device, the precision and the active profile (candidate kernel and thread settings) for the whole process while it measures, and restores them at the end. A solve in another thread of the same process during the run uses these settings. Do not call it while other solves run in the same process. The command `ventorum-tune` runs in its own process and has no such problem. The agent tool `ventorum_tune_machine` refuses a tuning run while other tool calls run in the process, and refuses other tool calls while a tuning run is in progress.

## Background

For the backend precedence and the platform defaults, see [Force a kernel backend](how_to_backends). For the two levels of parallelism, see [Parallel execution and tuning](parallel.md). For the architecture, see the [software description](../design/index).
