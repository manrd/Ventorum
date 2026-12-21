# Installation

Ventorum needs Python 3.11 or later. From the root of the repository:

```bash
pip install -e .
```

| Extra | Command | Adds |
| --- | --- | --- |
| Tables | `pip install -e .[tables]` | `pandas`, for table export |
| Development | `pip install -e .[dev]` | `pytest`, `pytest-cov`, `ruff` |
| Documentation | `pip install -e .[docs]` | `sphinx`, `pydata-sphinx-theme`, `myst-parser` |
| GPU | `pip install -e .[gpu]` | `warp-lang` (NVIDIA Warp, Apache-2.0), for the GPU pipelines (`ventorum.gpu`) |
| Tenuon | `pip install -e .[tenuon]` | `tenuon` (MIT), optional CPU and GPU kernels. Experimental until binary wheels exist. |
| OpenMDAO | `pip install -e .[mdo]` | `openmdao` (Apache-2.0), for the OpenMDAO components (`ventorum.mdo`; see [How to use Ventorum in OpenMDAO](how_to_openmdao)) |
| Study | `pip install -e .[study]` | `jax[cpu]`; no module of the package imports it |

The required dependencies are `numpy`, `scipy`, `matplotlib`, `numba` (compiled CPU kernels), `threadpoolctl` (thread limits of the BLAS and OpenMP pools in the parallel plan) and `torch` (PyTorch CPU and GPU kernels, GPU pipelines and adjoint gradients). PyTorch stays a required dependency because the hardware tuner can only select installed backends. The GPU pipelines also need a GPU that PyTorch can use: an NVIDIA GPU with a CUDA driver and the CUDA build of PyTorch, or an AMD GPU with a ROCm build of PyTorch. The CUDA or ROCm build must contain the architecture of your GPU: PyTorch then reports the GPU as available, and Ventorum checks it (see [Run solves on the GPU](how_to_gpu)). The `gpu` extra (NVIDIA Warp) is optional and adds the Warp kernels on NVIDIA GPUs (see [Run solves on the GPU](how_to_gpu)).

The `tenuon` extra is optional and experimental until Tenuon ships binary wheels. The extra is bounded: `tenuon>=0.7.0,<1.0`. A source build of Tenuon needs its own build tools. Ventorum works without Tenuon. Without Tenuon, or with Tenuon installed and not selected, every result and every test stays the same. Ventorum imports Tenuon only when a Tenuon kernel is selected. Tenuon provides optional kernels for both the CPU kernel backend and the GPU kernel backend. Each one has its own capability probe and parity record, and the GPU kernel set needs a CUDA or ROCm build of Tenuon (see [Run solves on the GPU](how_to_gpu)). The tuner can choose Tenuon only after its capability probe and parity check pass on the machine; a manual selection without a valid record runs the same check once (about 10 s). Without an active machine profile the record is stored in `tenuon_parity.json` in the configuration folder (no profile is created); run `ventorum-tune` again or delete the file to force a new check. See [Force a kernel backend](how_to_backends) and [Tune the machine](how_to_tune).

On an NVIDIA GPU below sm_75 (Pascal, Volta), install the CUDA 12 build of NVIDIA Warp from the [NVIDIA release page](https://github.com/NVIDIA/warp/releases) (a wheel named with `+cu12`): the `warp-lang` wheel of PyPI can be a CUDA 13 build, which needs sm_75 or higher. Install also a PyTorch wheel that contains your GPU architecture (check `torch.cuda.get_arch_list()`; for example the CUDA 12.6 wheel has the older generations). When the Warp build cannot run on your GPU, Ventorum uses the PyTorch kernels and `gpu.info()` gives the reason.

On a machine without a GPU, install the CPU-only PyTorch wheel from the PyTorch index first, then install Ventorum. This route avoids the large CUDA download on Linux:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

The source distribution includes the Cython files and the generated C
files. An isolated build installs Cython as a build dependency. A build
from the source distribution without build isolation can use the C files
when Cython is unavailable. Binary wheels omit the generated C files.

The Cython kernels are optional. If the compiler setup, compilation or link
step fails, the build prints one note with the cause. The installation
continues. Ventorum can use the Numba and numpy kernels.

## Build the Cython kernels on Windows

Use this procedure if the build cannot find a compatible Visual Studio
installation. It also applies to Visual Studio 2026 Build Tools.

1. Install the Visual Studio Build Tools with the C++ build tools and a Windows SDK.
2. Open Command Prompt (`cmd.exe`) in the repository root.
3. Find `VC\Auxiliary\Build\vcvars64.bat` in your Build Tools installation.
   Replace the example path below with its full path.
4. Run these commands in order in the same prompt. The batch file sets up
   the x64 compiler. The two variables tell the build to use that environment.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set DISTUTILS_USE_SDK=1
set MSSdk=1
python -m pip install -v -e .
```

To check both compiled modules, run this command in the same prompt.

```bat
python -c "from ventorum.aero import vortex_cython, vortex_vjp_cython"
```

If the import fails, check the verbose build output for the compiler message.

## Run tests from another folder

Install the development extra first. Give pytest the path to the tests in
the checkout. The pytest settings add the repository root to the Python
search path so that tests can import `validation`.

```bash
python -m pytest -q --collect-only path/to/Ventorum/tests/test_agent_benchmark.py
```

## XFOIL

XFOIL is optional. Ventorum can call it to make section polars
(`ventorum.run_xfoil`, `ventorum.aero.polar_source.XfoilPolarSource`).

Ventorum finds XFOIL in this order: the `executable` argument of a library call, the environment variable `VENTORUM_XFOIL`, then the program `xfoil` on the PATH (`xfoil.exe` on Windows). The agent tools never take an executable from their input; they use only `VENTORUM_XFOIL` or the PATH.

Ventorum runs XFOIL headless on every platform, also on a server without a display:

- Each command stream starts with `PLOP`, `G` and a blank line. This switches the XFOIL graphics off before any other command.
- Each XFOIL process runs in its own new temporary folder. An `xfoil.def` file in your working folder therefore cannot change the start state.
- `G` is a toggle. Ventorum does not assume the start state: it reads the graphics-enable flag that XFOIL prints in the plotting-options menu. If the last printed flag is not `F`, the call stops with an error. If the XFOIL build prints no flag, Ventorum continues and gives one warning.
- On Windows the process starts without a console window. On other platforms Ventorum changes no environment variable (for example `DISPLAY`).

The runner and agent integration tests first request one NACA 0012 point
at 0 deg. If XFOIL finishes without a usable polar, these tests skip with
`unsupported XFOIL build`. A library call still raises an error. Check the
XFOIL output in the error message. A missing file can indicate that the
build did not process `PACC`. A file with no usable points can also mean
that the calculation did not converge.

## After installation

The first call that uses the Numba kernels after installation compiles
them. This can take tens of seconds. Later calls reuse the compiled kernels.

Run the tuner once to measure the machine and store the best thread settings. A full run takes many minutes (more than ten on the reference machine). Use `ventorum-tune --quick` for a shorter run. Tuning through `ventorum_tune_machine` blocks the agent server until the run ends.

```bash
ventorum-tune
```

Ventorum also works without this step, with defaults that suit any machine. Run it again after a hardware change. See [Parallel execution and tuning](parallel.md).

After you re-tune with `ventorum-tune`, restart each Python process that
already uses Ventorum, including any notebook kernel or agent server.
Each process keeps its machine profile in memory until it restarts.
