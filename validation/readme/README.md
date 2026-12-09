# Front-page data and figures

The front page uses public repository cases. External programs run as black
boxes through the existing [speed harness](../speed/README.md), its
[AVL adapter](../avl/README.md), and Ventorum's headless XFOIL runner. No
external implementation source is used. No dependency is added.

## Offline figure build

From the repository root:

    python validation/readme/make_readme_figures.py

The renderer reads only JSON in docs/_static/readme/data/. It produces six
PNG figures, each 1600 pixels wide and below 300 kB, plus a wake GIF below
4 MB. All axes are linear. The GIF uses matplotlib's Pillow writer.
The palette follows the Ventorum logo; markers and line styles also separate
tools. DejaVu Sans ships with matplotlib. No font file is added.

The --out option renders a separate copy without editing the README. The
default render also updates its marked benchmark-status paragraph. The
figures and paragraph follow the data's provisional flag automatically.
The --only hero,wake option rebuilds only the two illustrations. Their marked
README captions also follow the stored case inputs and solver status.

## Illustration collection without timing

    python validation/readme/run_readme_benchmarks.py --sections hero,wake --out ../readme-illustrations

This command performs solves only. It does not call a timing collector or
change the earlier benchmark, comparison, verification or airfoil data.
The renderer performs no solve. It can rebuild both illustrations offline.

## Measurement commands

Set the variables from [the speed harness](../speed/README.md), plus
VENTORUM_XFOIL for XFOIL 6.99. Set PYTHONPATH to this checkout and
MPLBACKEND=Agg. Raw output must be outside the repository. Use one heavy
process at a time. A shared-machine run cannot support a speed claim.

A reduced timing-pipeline check:

    python validation/readme/run_readme_benchmarks.py --quick --batch-span 32 --batch-chord 4 --batch-cases 9 --single-span 64 --single-chord 4 --out ../readme-pipeline

The quick flag reduces the harness to one case, three angles, one repeat,
and the unsteady mesh. It does not silently change the configurable steady
device meshes or the airfoil angle list. The command above explicitly reduces
the steady device meshes. Every pipeline run stays provisional.

One command collects the final data on a quiet machine with CUDA visible:

    python validation/readme/run_readme_benchmarks.py --final --full --out ../readme-final --timeout 600

Then rebuild the figures. The --full option selects all four harness geometries
and the full sweep of 33 angles. This is also the default without --quick.
Final runs require all families, all tools, all data sections and five repeats.
The full accuracy and timing records go to full_comparisons.json in the
external output folder. Only the rectangular case used by the front-page
figures is copied into public JSON. No extra comparison page or table is
published.

The --families llt,vlm,3dp and --airfoils / --no-airfoils options select
method groups. The --sections option selects independent collectors from
cross,devices,unsteady,airfoils,hero,wake,verification. Partial runs are
provisional and retain earlier independent benchmark sections.
The --accuracy-only mode makes no timing repeats. Existing harness adapters
still record an elapsed time internally; this mode discards it.
The --data-dir option sends portable figure data to a separate review folder.

## Cases and device sizes

The steady device options are --small-span, --small-chord, --batch-span,
--batch-chord, --batch-cases, --single-span and --single-chord.
Span counts are per semi-span. The defaults are:

- Small solve: 16 spanwise by 4 chordwise per half, one condition.
- Batch sweep: 128 by 8 per half, 256 conditions.
- Large solve: 256 by 16 per half, one condition.

The full lattice counts, including both halves, are computed and stored in
the JSON. Dense solves require substantial RAM and GPU memory.

The gust and free-flight benchmarks use the wing-tail geometry, mass,
inertia and elevator doublet from examples/15_free_flight.py. The gust
uses the 1-cosine field from examples/14_time_response.py. A CPU trim
probe supplies identical forces and moments to both devices. The complete
histories, including the starting wake, are timed. The default full run uses
100 steps and 12 spanwise by 8 chordwise panels per semi-span before
proportional surface allocation. Quick mode uses 64 steps and 4 by 8.
The prescribed wake has no roll-up. A failed coupling step gets no time.

The hero is the illustration aircraft of hero_aircraft in example_data.py: a
wing with 6 deg dihedral and a mirrored V-tail, both with NACA 0012 sections.
The ailerons (antisymmetric), the inboard flaps and the ruddervators deflect
by 12 deg. Each mirrored surface forms one closed body, so no tail surface
intersects another one. There is no fuselage model. For Ventorum-VLM,
hero.json stores the solved bound-lattice coordinates and the panel pressure
difference from the Kutta-Joukowski bound-segment force.

The same aircraft is solved with Ventorum-3DP. hero.json stores the
vertices and the surface Cp of each panel; the renderer draws the upper surface.
If the panel solver refuses a geometry (for example closed surfaces that
intersect), the data store the refusal and no 3DP pressure values, and the
caption says so. No surface is moved and no contact check is bypassed.
Control angles, hinge fractions, transition rules and the chosen section
shape remain explicit in hero.json. The renderer has no load inset or
integrated-coefficient label.

The wake animation uses a tapered, swept wing (gust_wing in example_data.py)
in the 1-cosine upward gust of examples/14_time_response.py: alpha 3 deg,
25 m/s, 2 m/s over 6 m. Each frame comes from a public time_response call with
store="strengths". That API exposes only the last-step wake, so collection
repeats the same history to each frame's final step. Coordinates and
circulations are rounded for display; shared nodes reduce the JSON size.
The prescribed wake convects with free stream and gust without induced roll-up.
No streamlines or decorative wake paths are invented. The renderer draws
the scene in wind axes and colours each ring by its shed spanwise vortex
strength, the difference of the circulations of two adjacent wake rows. The
gust profile above the wake comes from the same gust callable, sampled along
the free-stream line at each frame time; its height is not to scale.

## Family comparisons

All families use the existing harness cases, spanwise mesh lists and
0.5% convergence rule for both CL and CDi. The change at each angle is
normalized by the peak absolute fine-sweep coefficient. Chordwise settings
stay fixed. This is not a complete discretization-error bound or proof of
equal physical accuracy.

- Ventorum-LLT runs both linear and nonlinear solvers with the harness
  linear sections. MachUpX keeps the existing linear solver settings.
  AeroSandbox uses its documented NonlinearLiftingLine, default section
  model and separate CDi output. Its section physics differ.
- Ventorum-VLM uses the unchanged AVL, VSPAERO thin-surface and AeroSandbox
  VLM adapters.
- Ventorum-3DP uses NACA 0012 sections on the same planforms and the harness
  chordwise count. VSPAERO uses the existing NACA 0012 geometry helper, with
  thick surfaces selected in both analysis inputs. Wake iterations,
  symmetry, mesh list and output validation stay the same.
- Flow5 stays skipped: the existing harness has no documented batch mode.

Family CPU and GPU runs use float64. GPU runs use the passing CPU mesh
and must report actual GPU execution and pass coefficient parity.
Unconverged meshes, absent versions, failed timings and CPU fallbacks
never become performance bars. Each external tool's version comes from
its output. VSPAERO labels use the OpenVSP version from its geometry helper.

The throughput figure reports solved flight conditions per second.
External speed factors are the tool's time divided by the first Ventorum
CPU entry's time within the same family. Factors do not compare families.

## Viscous airfoil comparison

NACA 2412 and NACA 0012 run at Re 1e6, Mach 0, free transition, Ncrit 9,
from -4 to 12 deg in one-degree steps. The --airfoil-panels option sets the
surface panel count, default 160, and XFOIL's PPAR N. Ventorum uses its
NACA generator; XFOIL uses its internal generator and panel redistribution.
Both retain their solver convergence criteria and work limits. XFOIL uses
the existing runner's from_zero sweep. Its banner must confirm version 6.99.
Ventorum's reported total includes its blunt trailing-edge closure panel.
The XFOIL label states PPAR N, which its output describes as panel nodes.

Some XFOIL builds truncate absolute output filenames. The collector gives
the existing runner short unique temporary-directory names within the
configured TEMP root. It resolves and checks that root and keeps the
standard temporary-directory cleanup. No tool executable path is stored.
The --airfoil-tools option can repeat one workflow in a provisional run,
while retaining the other measured workflows. Final runs require all four.

Ventorum runs sequential CPU polars and float64 CPU/GPU batches of both
airfoils. Timings cover both complete polars. Throughput counts only
converged points, with the converged and attempted counts on every label.
The fixed panel counts do not establish equal accuracy. Missing coefficients
stay null; no interpolation fills them. Coefficient plots break at missing
points, with crosses at the affected angles. CL, CD and CM differences
are shown directly. The batch outputs and residuals stay in the data.

## Timing and provenance

One warm-up call is discarded before measured repeats. GPU work is
synchronized at timing boundaries. Steady device tests use CPU float64
and GPU float32; CL, CDi and Cm must meet the float32 parity bound. Unsteady
histories use float64 and compare all six coefficients. Failed or
unconfirmed GPU work has no GPU bar.

Timing boundaries follow the existing tools: AVL includes process and
file I/O per angle; VSPAERO includes geometry and analysis; Python tools
exclude imports; XFOIL includes process and file I/O. Local calls retain
normal solver cache reuse. These are workflow measurements, not isolated
kernel rankings. The JSON records machine model names, core counts,
versions and thread limits, but no host name, account, serial number,
executable path or profile fingerprint. Raw diagnostics stay outside the
repository.

The analytical figure recomputes the verification report's V1 and V2
cases. It shows the largest relative error in lift slope or span
efficiency per solver and reference family. Sources: Lanchester (1907),
Prandtl (1918-1919) and Glauert (1926), as credited in the theory manual.

## Documented external interfaces

- [OpenVSP Analysis Manager](https://openvsp.org/api_docs/latest/group___analysis.html):
  thick GeomSet and thin ThinGeomSet inputs, analysis execution and outputs.
- [AeroSandbox nonlinear lifting line](https://aerosandbox.readthedocs.io/en/master/autoapi/aerosandbox/aerodynamics/aero_3D/nonlinear_lifting_line/index.html):
  public constructor, run, CL, CDi and profile-drag outputs.
- Drela and Youngren, XFOIL 6.99 user guide: the commands already implemented
  by ventorum/aero/xfoil_runner.py. The front-page collector calls that runner.
