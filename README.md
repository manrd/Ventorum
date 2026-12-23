<p align="center">
  <img src="docs/_static/ventorum_logo.png" alt="Ventorum, Computational Aerodynamics Engine" width="446">
</p>

<p align="center">
  <a href="https://github.com/manrd/Ventorum/actions/workflows/tests.yml"><img src="https://github.com/manrd/Ventorum/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/license-MIT-0B4F8A" alt="MIT licence"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-0B4F8A" alt="Python 3.11 or later"></a>
</p>

**Low-order aerodynamics. CPU and GPU execution. Results with stated limits.**

![The same wing and V-tail with deflected controls: Ventorum-VLM panel pressure difference and Ventorum-3DP surface pressure](docs/_static/readme/hero.png)

<!-- hero-caption:start -->
*Ventorum-VLM and Ventorum-3DP: dihedral wing and mirrored V-tail, with NACA 0012 sections. Alpha 4 deg, 35 m/s; aileron +/-12 deg; flap +12 deg; ruddervator +12 deg.*<br>
*Inviscid, attached-flow illustration. VLM colours show panel pressure difference; 3DP colours show surface Cp. Independent colour scales clip at the stated percentiles. [Illustration dimensions](validation/readme/example_data.py) and [solved data](docs/_static/readme/data/hero.json).*
<!-- hero-caption:end -->

Ventorum is a Python package for wings and aircraft in low-speed flow, in free air and over flat ground. It combines vortex-lattice and Lanchester–Prandtl lifting-line methods, thick-wing 3D panels, viscous 2D sections, and unsteady vortex rings. Use one library for loads, pressure, sweeps, stability, trim and gradients, with parallel CPU kernels, GPU pipelines for NVIDIA CUDA and AMD ROCm, automatic backend selection, and a trust assessment that explains the limits of each result.

**Author:** Manuel Alejandro Rodriguez Diaz, PhD

> [!WARNING]
> **Work in progress.** Ventorum is under active development and is not yet ready for production use. Interfaces and results can change between versions. Validation against test data is incomplete. Do not use results for design decisions or certification without an independent check. A production-ready release is planned.

[Quick start](#quick-start) · [User guide](docs/user/index.md) · [Theory and sources](docs/theory/index.md) · [Agent guide](docs/agent/index.md) · [Examples](docs/user/examples.md)

## Solvers and analysis

| Analysis | Capabilities and limits | Guide |
| --- | --- | --- |
| **Steady wings and aircraft** | **Ventorum-VLM** for sweep, dihedral, twist and multiple surfaces. **Ventorum-LLT** for linear and nonlinear lifting line, with a Fourier option and separate validity limits. `auto` selects VLM. | [Solvers](docs/user/solvers.md) |
| **Thickness and surface pressure** | Ventorum-3DP: source and doublet panels, section shapes, controls and ground images. Inviscid; check mesh convergence. Bodies alone, clear of the wing, or one mid wing on one body of revolution. | [3D panels](docs/user/how_to_panel3d.md) |
| **Viscous airfoil sections** | Ventorum-2D: panel flow, integral boundary layers, transition, flaps and polar generation. Check convergence and validity notes; this is not a 3D viscous-flow solver. | [2D method](docs/theory/ventorum_2d.md) |
| **Ground effect** | Height, angle and bank sweeps; ground-strike checks; pitch-height stability and the Irodov margin. Flat, rigid ground. | [Ground effect](docs/user/how_to_ground_effect.md) |
| **Stability and control** | Static, control, rate and height derivatives; a labelled derivative matrix; trim. | [Matrix](docs/user/derivative_matrix.md) · [Trim](docs/user/how_to_trim.md) |
| **Unsteady motion** | Harmonic dynamic derivatives, time response, moving controls, gusts, indicial response and coupled free flight. Prescribed wake; no wake roll-up. | [Dynamic](docs/user/how_to_dynamic_derivatives.md) · [Time response](docs/user/how_to_time_response.md) · [Free flight](docs/user/how_to_free_flight.md) |
| **Design sensitivities** | Adjoint gradients and vector-Jacobian products for supported lattice models; optional OpenMDAO components. Mesh topology stays fixed. | [Gradients](docs/user/how_to_gradients.md) · [OpenMDAO](docs/user/how_to_openmdao.md) |
| **Throughput** | CPU parallelism, GPU batches and large solves. The tuner measures backend and thread choices; automatic dispatch uses the machine profile where available. | [Parallelism](docs/user/parallel.md) · [GPU](docs/user/how_to_gpu.md) · [Tuning](docs/user/how_to_tune.md) |
| **Result checks and automation** | Trust warnings, mesh studies, numerical and input-uncertainty bars, strict agent tools and MCP. Trust bands are not experimental error bars. | [Results](docs/user/results.md) · [Agents](docs/agent/index.md) |

## Unsteady wake in a gust

![Shed vortex rings of a tapered wing coloured by shed vortex strength during an upward gust, with a lift history](docs/_static/readme/wake.gif)

<!-- wake-caption:start -->
*Ventorum-VLM unsteady vortex rings: tapered wing, AR 6.1, taper 0.4, leading-edge sweep 20 deg; alpha 3 deg, 25 m/s; 1-cosine upward gust of 2 m/s over 6 m. Wind axes. The gust moves with the air, so the wake shed inside it rises. Wake colours show the shed vortex strength.*<br>
*Inviscid, attached flow with a prescribed wake and no roll-up. 48 stored solver snapshots; playback is slowed. [Animation data](docs/_static/readme/data/wake.json); [unsteady scope](docs/user/how_to_time_response.md).*
<!-- wake-caption:end -->

## Performance by solver and workload

![Solved conditions per second for lifting-line, vortex-lattice and thick-surface panel families, on linear axes](docs/_static/readme/throughput.png)

*Public rectangular-wing case, grouped as Ventorum-LLT, Ventorum-VLM and Ventorum-3DP. Each tool uses its passing spanwise-refinement mesh; bar labels give cases per second, seconds, version and mesh.*<br>
*The figure footer identifies the machine and method. External tools run as black boxes; speed factors use the first Ventorum CPU entry in the same family.*

<!-- benchmark-status:start -->
These measurements use warm-call medians of 5 repeats on a quiet machine. The data records state the mesh, sample count and tool coverage. Small differences can be noise.
<!-- benchmark-status:end -->

The harness requires both CL and CDi to change by less than 0.5% on spanwise refinement, with fixed chordwise settings. This is a convergence criterion, not proof of equal physical accuracy. Only successful, converged and timed tools appear as bars. The [records](docs/_static/readme/data/benchmarks.json) retain failures, mesh limits and skips.

Ventorum-LLT is compared with MachUpX and AeroSandbox's nonlinear lifting line; Ventorum-VLM with AVL, VSPAERO thin surfaces and AeroSandbox VLM; Ventorum-3DP with VSPAERO thick surfaces. The panel cases use NACA 0012 sections. The section models and wakes differ. Flow5 remains skipped because the harness has no documented batch mode. Timing boundaries differ: AVL includes a process and file I/O per angle, VSPAERO includes geometry and analysis, and Python tools exclude imports.

![CPU and GPU times for small, batch and large VLM workloads, a gust response and a free-flight history](docs/_static/readme/benchmarks.png)

*Identical meshes and cases on CPU and GPU, with panel counts and sweep sizes in the figure. The unsteady cases use the [wing-tail free-flight example](examples/15_free_flight.py) and the [1-cosine gust](examples/14_time_response.py).*<br>
*Machine, GPU, precision and timing method appear in the figure. GPU timings require confirmed device execution and coefficient parity; failed runs have no bar.*

Ventorum can use an NVIDIA GPU (CUDA) or an AMD GPU (ROCm through PyTorch) for supported batches and large solves. On NVIDIA GPUs the kernels can also use NVIDIA Warp. The tuner selects available CPU backends per kernel and workload. GPU support includes the lattice solvers, 3D panels and unsteady rings; each has a stated scope. See the [GPU guide](docs/user/how_to_gpu.md) and [known performance limits](docs/user/performance_limits.md). The charts include measured workloads where the CPU wins.

[Benchmark method and reproduction](validation/readme/README.md) · [Public figure data](docs/_static/readme/data/) · [Figure generator](validation/readme/make_readme_figures.py)

## Predictions and analytical verification

![Lift and induced drag against available black-box tools on the same public wing](docs/_static/readme/comparison.png)

*Rectangular wing, aspect ratio 8, in free air. Machine and observed tool versions appear in the figure; all coefficients come from the [existing harness](validation/speed/README.md).*<br>
*CL and induced CDi from vortex-lattice tools only. Wake models differ; disagreement does not identify which tool is correct. An asterisk marks failed mesh convergence.*

The lower panels show differences from AVL as a percentage of its peak coefficient over the sweep, so agreement remains visible near zero lift. The [data](docs/_static/readme/data/accuracy.json) retain the selected mesh and refinement changes.

![Errors against elliptic-wing theory and the independent Glauert solution](docs/_static/readme/verification.png)

*Elliptic, rectangular and tapered wings from verification cases V1 and V2, recomputed on the CPU identified in the figure footer. The [data](docs/_static/readme/data/verification.json) contain every case.*<br>
*The stored V2 reference uses 60 odd terms in Glauert's monoplane equation. The [benchmark script](validation/readme/run_readme_benchmarks.py) now uses the current default of 400 odd terms. The reference methods are due to Lanchester, Prandtl and Glauert. These checks verify the equations. They do not validate the models against experiments.*

The [verification report](docs/verification_report.md) also covers lifting surfaces, ground images, moments, closed-body panel flow and unsteady rings. The [theory manual](docs/theory/index.md) gives the methods and their authors. Experimental datasets need full provenance; see the [validation rules](validation/experimental/README.md).

## Viscous airfoil sections: Ventorum-2D and XFOIL

![NACA 2412 and NACA 0012 polars against XFOIL, with coefficient differences and failed-point markers](docs/_static/readme/airfoils.png)

*NACA 2412 and NACA 0012 at Re 1e6, Mach 0, free transition with Ncrit 9, from -4 to 12 deg. CL, CD and CM are compared with XFOIL 6.99 as a black box through the existing runner.*<br>
*Panel counts and the machine appear in the figure. Crosses mark unconverged points; the [data](docs/_static/readme/data/airfoils.json) retain every requested angle.*

The coefficient differences are shown directly. The fixed panel counts do not establish equal accuracy. Neither agreement with XFOIL nor a completed polar establishes experimental validation.

## Installation

Use **Python 3.11 or later**. From a copy of this repository, run `python -m pip install -e .`.

PyTorch (`torch`) is a required dependency because the hardware tuner can only select installed backends, and because the GPU pipelines and adjoint gradients use PyTorch. On a machine without a GPU, install the CPU-only PyTorch wheel from the PyTorch index first, then install Ventorum. This avoids the large CUDA download on Linux:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

For the GPU pipelines, install the CUDA build of PyTorch (NVIDIA) or a ROCm build of PyTorch (AMD). On NVIDIA GPUs, `python -m pip install -e ".[gpu]"` adds the optional Warp kernels. Optional extras include `tables` for pandas export and `mdo` for OpenMDAO. The Cython kernels compile when a C compiler is present; Numba and NumPy remain available without one. See [installation](docs/user/installation.md) for all extras and build details.

Run `ventorum-tune` on a quiet machine to create its performance profile. Ventorum also works without tuning. See [tuning](docs/user/how_to_tune.md).

## Quick start

Define a rectangular wing in metres, then solve it at an angle in degrees and a speed in m/s:

```python
import ventorum as vt

wing = vt.LiftingSurface(
    name="Wing",
    semi_span=4.0,
    sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
)
result = vt.analyze(
    wing, alpha_deg=4.0, V_inf=50.0,
    settings=vt.SolverSettings(solver_type="vlm", n_panels=24, n_chord=4),
)
print(f"CL = {result.totals.CL:.4f}, CDi = {result.totals.CDi:.6f}")
print(f"Converged: {result.converged}")
print(result.totals.trust.summary_str())
for warning in result.totals.trust.warnings:
    print(warning)
```

Output from a CPU run:

<!-- quickstart-output:start -->
```text
CL = 0.3198, CDi = 0.004189
Converged: True
Trust: 1.00 (HIGH) | heuristic band (not calibrated) CL +/- 0.015, CDi +/- 0.00040 | No warnings
```
<!-- quickstart-output:end -->

The trust score combines an error model with checks for the method's limits. Read its warnings and recommendations, not only its rating. The displayed uncertainty bands are heuristic and are not calibrated against experiments. Mesh-convergence and input-uncertainty studies are separate tools; see [results and trust](docs/user/results.md).

For plots, call `vt.plot_all_distributions(result)`. The [quick-start guide](docs/user/quickstart.md) shows plotting, and the [examples](docs/user/examples.md) cover ground effect, nonlinear polars, wing-tail interference and flight histories. [Geometry and JSON](docs/user/geometry.md) describe reusable aircraft models. Geometry axes are x aft, y right, z up; `FlightCondition` angles are in radians. See all [conventions](docs/user/conventions.md).

## AI agent interface

Call the same analysis through a strict tool schema:

```python
from ventorum.agent import call_tool

response = call_tool("ventorum_wing_analysis", {
    "wing": {"span_m": 8.0, "root_chord_m": 1.0, "tip_chord_m": 1.0},
    "flight_condition": {"V_inf_m_s": 50.0, "alpha_deg": 4.0},
    "detail_level": "summary",
})
print(response["status"])
print(response["executive_summary"])
```

Keys carry units. Invalid inputs are refused, calls have a work budget, and outputs use strict JSON with explicit failures and trust notes. Schemas are available for OpenAI, Anthropic, Gemini and MCP. Start the stdio MCP server with `python -m ventorum.agent --mcp`; list CLI tools with `python -m ventorum.agent --list`. Audit logging is opt-in. The [agent guide](docs/agent/index.md) documents limits, schemas and tools, including panels, unsteady analysis, derivatives and trim.

## Scope and limits

- **Low-speed flow:** the intended envelope is Mach below 0.3. The VLM has a limited compressibility estimate; it is rated UNRELIABLE above that envelope. See [solver restrictions](docs/user/solvers.md).
- **Attached flow:** nonlinear section data can indicate the start of stall. Post-stall results and leading-edge vortex lift are outside the reliable scope.
- **Geometry matters:** lattice solvers use thin lifting surfaces; 3D panels include thickness. Closed-body potential-flow checks do not establish a validated whole-aircraft fuselage model.
- **Unsteady scope:** vortex-ring histories use a prescribed wake. They do not model wake roll-up or a resolved 3D viscous wake.
- **Ground effect:** flat, rigid ground with explicit strike checks. Small clearances need mesh and validity checks. The lifting-line methods refuse clearances below their stated limit.
- **Verification is not validation:** agreement with analytical solutions or another tool does not establish accuracy against experiments. A HIGH trust rating is not a certification.
- **Published methods, independent code:** every model comes from the open literature and is cited in the [theory manual](docs/theory/index.md#sources-and-relation-to-other-tools). Some of these methods are also used by other programs (for example the source and doublet panel method described in the VSAERO theory report, NASA CR-4023). Ventorum shares these underlying models, but it is not a copy or an open-source version of any other program: its code is written independently from the published equations, and it has no affiliation with the owners of other programs.

[Detailed solver limits](docs/user/solvers.md) · [3D-panel limits](docs/user/how_to_panel3d.md) · [Trust model](docs/theory/trust_score.md)

## Documentation and development

- [User manual](docs/user/index.md), [theory and references](docs/theory/index.md), [API reference](docs/api/index.md), and [software description](docs/design/index.md).
- [Examples](docs/user/examples.md), [verification report](docs/verification_report.md), and [changelog](CHANGELOG.md).
- [Documentation build and standards](docs/contributing/documentation.md), [agent contribution rules](AGENTS.md), and [CI workflow](.github/workflows/tests.yml).

## Citation

Use the metadata in [CITATION.cff](CITATION.cff) to cite Ventorum. The [repository](https://github.com/manrd/Ventorum) provides the source code. A release DOI is not available yet.

## License

[MIT License](LICENSE.txt).
