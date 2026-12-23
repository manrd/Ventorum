# Environment variables

This page is the reference of every environment variable that the code reads. One table holds all of them. The command below prints the code lines that this table documents:

```bash
grep -rn "os.environ" ventorum
```

(plus two build-time variables of `setup.py`, marked as such).

| Variable | Read at | Effect |
| --- | --- | --- |
| `VENTORUM_KERNEL` | Start of `ventorum.aero.vortex` | Start value of the kernel backend: `auto` (default), `numba`, `numpy`, `cython`, `torch` or `tenuon`. Same as `set_kernel_backend`. Unknown values, and `tenuon` without the Tenuon package, fall back to `auto`. `ventorum-tune` runs with `auto` when the value is `tenuon` (see [Tune the machine](how_to_tune)). |
| `VENTORUM_TORCH_DEVICE` | Each torch call (`ventorum.aero.vortex_torch`) | Torch device: `cpu`, `cuda` or `cuda:N`. Default is `cuda` when a CUDA GPU is available, else `cpu`. Apple `mps` is not used (no float64). |
| `VENTORUM_TORCH_CHUNK` | Each torch call (`ventorum.aero.vortex_torch`) | Target number of float64 values in the largest temporary of one torch chunk (default `2.0e7`). The results do not depend on it. |
| `VENTORUM_DEVICE` | Start of `ventorum.gpu` | Select `auto` (default), `cpu` or `gpu` for lattice solves. An unknown value gives a warning and selects `auto`. If `gpu` is unavailable, the first lattice solve warns once and uses the CPU. See [Run solves on the GPU](how_to_gpu). |
| `VENTORUM_GPU_KERNELS` | Start of `ventorum.gpu` | Select the GPU kernel backend. `auto` (default) uses a usable profile choice for the current precision, then NVIDIA Warp if available, then PyTorch. Use `warp`, `torch` or `tenuon` to select a backend. A manual `tenuon` selection runs the parity check on first use when there is no valid record (in the machine profile or in `tenuon_parity.json`) and refuses with `ValueError` when it fails. `ventorum-tune` runs with `auto` when the value is `tenuon` (see [Tune the machine](how_to_tune)). An unknown value gives a warning and selects `auto`. See `ventorum.gpu.set_kernel_backend`. |
| `VENTORUM_GPU_PRECISION` | Start of `ventorum.gpu` | Arithmetic of the GPU pipelines: `auto` (default: the precision stored in the machine profile by the tuner; float32 when the profile has no valid value), `float32` or `float64`. Same as `ventorum.gpu.set_precision`. An unknown value gives a warning and falls back to `auto`. |
| `VENTORUM_GPU_CACHE_BYTES` | Each look-up of the GPU cache limit (`ventorum.gpu.memory.get_cache_limit`), when `gpu.set_cache_limit` has not set a limit | Byte limit of the GPU data of all cached lattices: a number of bytes, or a number with the unit `KiB`, `MiB` or `GiB` (for example `800MiB`). Default: a quarter of the total GPU memory. An invalid value gives a warning (once) and the default applies. |
| `VENTORUM_CONFIG_DIR` | Each profile lookup (`ventorum.hardware.profile`) and each Tenuon parity record lookup or write (`ventorum.utils.tenuon_parity_store`) | Folder of the machine profile and of the Tenuon parity record file `tenuon_parity.json` (see [Force a kernel backend](how_to_backends)). Without it: `%LOCALAPPDATA%\Ventorum` on Windows, `~/Library/Application Support/Ventorum` on macOS, `$XDG_CONFIG_HOME/ventorum` or `~/.config/ventorum` elsewhere. Print it with `ventorum-tune path`. |
| `VENTORUM_DISABLE_AUTOTUNE` | Each profile lookup and each tuning request | Set to `1` (also `true`, `yes`, `on`) to ignore the profile and use the built-in defaults. The tuner refuses to run with this flag set. |
| `VENTORUM_AGENT_AUDIT_LOG` | Each agent tool call (`ventorum.agent.dispatcher`) | File path of the agent audit log. One JSON line per call is appended. Without it nothing is written. |
| `VENTORUM_CACHE` | Each new `PolarCache` without a folder (`ventorum.aero.polar_cache`) | Base folder of the disk cache of section polars; the cache uses its subfolder `polars`. Without it: `~/.cache/ventorum/polars`. The XFOIL and Ventorum-2D polar sources use this cache when they get no cache of their own. When the system refuses the folder or a write, the sources work without the cache and give a warning. |
| `VENTORUM_XFOIL` | Each XFOIL start (`ventorum.aero.xfoil_runner.resolve_xfoil_executable`) | Name or path of the XFOIL executable. An explicit executable argument wins. Without it: the `xfoil` program on the `PATH`. |
| `VENTORUM_GRAD_CHUNK` | Each chunked kernel product of the gradient reference (`ventorum.sensitivity.reference.chunk_budget`) | Chunk budget of the adjoint gradient kernels, in values (one value takes 8 bytes). A positive number wins over the tuned value of the machine profile and the built-in default; other values are ignored. The results do not depend on it. The tuner sets it for its own measurements and restores it after. |
| `VENTORUM_DEV_UNSAFE_FLOAT32_PANEL_KERNELS` | Each entry of `ventorum.panel3d.kernels.unsafe_float32_kernels` | Developer path only, not a user setting. The value `1`, together with the context manager `unsafe_float32_kernels`, lets the 3D panel kernels run with float32 inputs or arithmetic, with a warning. Float32 kernels give wrong influences near long panels; without this variable the kernels refuse float32. |
| `PYTORCH_NO_CUDA_MEMORY_CACHING` | Each read of the PyTorch allocator counters (`ventorum.gpu.memory`) | A PyTorch variable, not a Ventorum setting. When it is set (not empty and not `0`), the PyTorch caching allocator is off and its counters stay at 0, so Ventorum does not use them as a bound of the GPU memory in use. |
| `LOCALAPPDATA` | Each profile lookup on Windows (`ventorum.hardware.profile`) | Base of the default profile folder on Windows. This is a platform variable, not a Ventorum setting. |
| `XDG_CONFIG_HOME` | Each profile lookup outside Windows and macOS (`ventorum.hardware.profile`) | Base of the default profile folder on Linux and other systems. This is a platform variable, not a Ventorum setting. |
| `VENTORUM_LIBOMP_PREFIX` | Build time (`setup.py`, macOS only) | Folder of the libomp installation used to build the Cython kernels with OpenMP. Falls back to `brew --prefix libomp`, then to the default Homebrew paths. |
| `VENTORUM_MACOS_OPENMP` | Build time (`setup.py`, macOS only) | Set to `1` to keep the libomp build of the Cython kernels for experiments in a process without PyTorch. The default macOS build has no OpenMP and runs the Cython kernels on Python threads (see [Known performance limits](performance_limits)). |

## Use

Set a run-time variable before the process starts (for example `VENTORUM_KERNEL=torch`). The forced kernel backend can also be set inside Python with `set_kernel_backend` (see [Force a kernel backend](how_to_backends)). Set a build-time variable before the build (for example before `pip install -e .`).
