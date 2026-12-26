# Changelog

All notable changes to Ventorum are in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before version 1.0.0,
a minor version can change a public interface.

## [Unreleased]

### Performance

- Make the two projections of the velocity tensor of the nonlinear lifting
  line on the GPU in one kernel, not in two products of cuBLAS, which is
  slow for such thin matrices. The kernel uses the order of the operations
  of cuBLAS, so the results are bit-identical.
- Do the fixed work of a sweep and of a single solve once, not for each case
  or each kernel: the choice of the kernels, the read of the CUDA stream, the
  read of the memory of the machine for the memory checks, the terms of the
  linear lifting line that depend only on the lattice, and the strips of a
  panel mesh over several ground planes. The trust rating skips the rules
  that cannot apply to a case, and the GPU kernel of the loads finds the
  section angle of the linear lifting line. Results, ratings and texts are
  bit-identical.
- Without a machine profile, the device choice no longer imports PyTorch
  on a machine that has no CUDA or ROCm driver library: a first solve
  there takes about 2 s and 100 MiB instead of about 5.5 s and 440 MiB.
  A machine with a driver, `VENTORUM_DEVICE=gpu` and `set_device("gpu")`
  keep the PyTorch answer; `VENTORUM_GPU_PROBE=0` turns the check off.
  Results do not change.
- A free-air VLM sweep of one angle no longer keeps the induced-velocity
  tensor of the loads in its kernel cache: at 2000 panels the peak tracked
  allocation falls from about 285 MiB to about 33 MiB (measuring machine),
  and the peak working set from about 424 MiB to about 164 MiB. A sweep of
  more than one angle keeps the tensor. The results of a one-angle sweep
  change only at round-off: `CDi_nearfield`, `CY` and `Cn` (when they are
  not zero by symmetry) can change in the last digits, and in some cases
  `Cl`, `Cm`, `CL` or `e`; the largest measured change is 4.1e-14 relative.
  `CDi` (Trefftz), the circulation and the spanwise data stay bit-identical.
- The linear lifting-line batch solves its cases in chunks under a memory
  cap, and it fills the panel velocities per chunk. At 1000 unknowns and
  33 angles its peak allocation falls about four times. The batch caps of
  the VLM and lifting-line batches and of the ground sweep are the smaller
  of 256 MiB and one eighth of the available memory, so nothing changes on
  a machine with enough memory. Results are bit-identical.
- Compile the common case of the tabulated lift lookup and read the
  post-stall lift of one curve in one array call (post-stall lifting-line
  sweep about 1.57 times faster on a quiet machine). Results are
  bit-identical; every other input keeps the Python path.
- Use a specialized path in the Numba vortex kernels and the Cython
  induced-velocity kernel for bent horseshoes with straight legs, no
  kink, no chain and one core group: the leg norms are shared with the
  wake rays (two square roots less per pair) and the column map is used
  directly when it is the identity (single VLM n80 about 1.1 times and
  the ground sweep about 1.17 times faster on a quiet machine). Results
  are bit-identical; every other case keeps the general path.
- Evaluate the wake ring velocities of the unsteady lattice march in one
  Numba call over all active rows, and accumulate the wake normal
  influence with the wake strengths inside one kernel instead of building
  the influence matrix (unsteady VLM and dynamic stall marches about 1.09
  times faster on a quiet machine). Results change at round-off (at most
  about 6e-15 relative); ground effect and the numpy backend keep the
  previous path.
- Evaluate the real and the mirror (symmetry, ground, ground with
  symmetry) wake panels of the unsteady 3D panel march in one compiled
  pair-kernel call (march about 1.08 times faster on a quiet machine).
  Results are bit-identical.
- Cache the real fixed part (bound vortices and chordwise legs) of the
  ground-effect influence and load kernels for one batch call; only the
  images and the wake parts are evaluated per case (height derivatives
  about 1.2 times faster on a quiet machine). The ground cases of a batch
  change at round-off (at most about 1e-13 relative); the numpy reference
  and single ground solves keep their bits.
- Evaluate the slender-body line velocity and the ground image field for blocks of targets at once instead of one target at a time (about 1.3 to 1.6 times faster on CPU body batches, measured on a loaded machine). Results do not change, for any memory layout of the inputs.
- Compute the fold angles of the trust check for all spanwise edges of a surface at once (about 50 to 100 times faster; a cold solve of a new geometry saves about 8 to 9 ms at 80 panels per semi-span), reuse the station data of the cached Fourier system (warm single solve about 7 % faster), and skip the sign-change run search of the trust check when no step changes sign. Results, notes and trust scores do not change.
- Build the probe lattice of the ground-effect bank strike-limit search once per sweep and share it between the searches (the 54 searches of a 6 x 9 grid about 2.8 times faster; the whole sweep about 1.2 to 1.4 times faster at 4 workers, measured on a loaded machine). The strike limits and all results do not change.
- Compute the 3D panel pair influences of the Numba kernel for blocks of target points, with the panel values loaded once per block and one far-field frame for both influence matrices (about 1.4 to 1.7 times faster per pair-kernel call from about 1500 panels, measured at 1 to 4 threads on a loaded machine). Results do not change.
- Speed up the GPU path of the 3D panel method: reuse the uploaded panel geometry within a solve call, evaluate the wake strips of a configuration in one launch on the device, sum only the used source columns, and reuse the float64 blocks of the float32 assembly in the refinement products within a memory budget (single solve about 1.5 times and ground sweeps about 2 to 3.5 times faster, measured on a loaded machine). Nothing stays on the device after a call; results do not change.
- Solve all unit onsets of a 3D panel parity system in one multi-column LU solve, compute the gradients of all conditions in one superposition, reuse the wake-response gradients and the Trefftz factors of a pressure-Kutta group, and reuse the trailing-edge distances in the streamwise chord search (sweeps and pressure sweeps about 6 to 11 % faster; much faster with the PyTorch LU under CPU load). The CPU LU tuner step now times a real solve at two thread counts. Results change only at round-off (at most 3e-14).
- Load the public names of `ventorum` on first access and import PyTorch
  only when a device decision or a GPU path needs it. `import ventorum`
  is about 12 to 20 times faster, and a first CPU solve no longer pays the
  PyTorch import. The public names, `__all__` and `dir(ventorum)` are the
  same as before; `ventorum.ground_effect` stays the agent function in
  every import order. The hardware scan asks nvidia-smi when PyTorch is
  not loaded or gives no usable GPU, so the machine fingerprint does not
  depend on the import order. When the cost model keeps a solve on the
  CPU, the dispatch reason adds "GPU availability not checked", because
  PyTorch is not imported to ask for the GPU. Results are unchanged.
- Speed up the V1 viscous coupling of the vortex-lattice and lifting-line
  paths: solve equal strip sections once and keep them per lattice, share
  the load geometry of the V1 load lattices, find the crossings of the
  post-stall sweep in closed form, read the lift lookup coefficients once
  per column, vectorise the per-strip ground and polar loops, and build
  the polar interpolation curves when they are read (post-stall
  lifting-line sweep about 1.45 times faster on a quiet machine; the
  section, load and lookup steps 1.3 to 50 times faster). Results are
  bit-identical, except the Newton residual histories of the post-stall
  restarts (round-off, at most 8.3e-12).
- Share the fixed part of the vortex-lattice kernels between the cases of
  a sweep: the parallel angle sweep fills the kernel cache once before the
  workers start, `solve_vlm_batch` solves the cases of one unknown map in
  one group, and the lattice batch shares the kernel cache (sideslip and
  mixed batches 1.4 to 2.2 times faster, static and rate derivatives 1.1 to
  1.25 times faster, wing-tail alpha sweep about 1.09 times faster). The
  alpha sweeps stay bit-identical; batched sideslip and derivative cases
  change at round-off (at most about 2e-15 relative).
- Speed up the V1 viscous coupling of the 3D panel method: share the 2D
  Morino solution between the section line and the section curve,
  vectorise and cache the cut section polygons of one coupling call, and
  solve all inviscid knots of a reference section in one multi-angle
  call (single condition about 2.5 times faster, a three-angle sweep about
  5 times faster on a quiet machine). The section polygons and lines are
  bit-identical; the batched knot solves change the totals at round-off
  (at most about 1.5e-15 relative).
- Evaluate the induced velocities and the Trefftz-plane normal wash of all
  cases of a lattice or lifting-line sweep in one batched parallel Numba
  kernel call when a machine profile is active (vortex-lattice and linear
  lifting-line sweeps about 1.15 times faster on a quiet machine). The
  dispatch record says "numba-batch" for a kernel that ran batched.
  Results are bit-identical. Without a machine profile the sweeps keep
  one kernel call per case, so they do not pay the one-time compile of
  the batched kernels.
- Resolve the reference values of a Ventorum-2D batch sequence (a
  geometry check of the points) once per coordinate object and reference
  settings instead of once per angle. Results do not change.
- Speed up the Ventorum-2D Newton loop of the viscous solver: compute
  the similarity shape factors once, build the damping diagonal in place,
  keep the source matrix per structure and the outputs of the last Newton
  state, reuse the edge solve before a structure update when nothing
  changed, compute the trial residuals without derivatives, reduce only
  the right side in the refinement, and run the transition rates and the
  Newton step limit in compiled loops (2D single, polar and strip cases
  about 1.1 to 1.6 times faster; V1 live polars about 1.2 times faster).
  Results, convergence flags, counters and reason texts are
  bit-identical.
- Reduce the per-solve overhead of the GPU lattice solvers: read the
  airfoils once per solve for the polar tables, find the Warp views of
  tensors that are still in use again instead of making them anew, and
  compile the influence kernels without the ground-image code for batches
  without a ground plane (1 to 3.5 % on single and sweep solves, up to
  6 % on large meshes, float32). Results are bit-identical. The first
  call in a cold Warp kernel cache compiles the extra kernels once.
- Speed up the Ventorum-2D inviscid setup: compute only the gap-panel
  source column of a one-body section, evaluate each panel influence form
  only where it applies, keep a bounded cache of the system matrix (keyed
  on the exact node bytes, the layout and the ground setting), reuse the
  deflected flap shapes, and compute only the lift in the zero-lift probe
  (2D ground case about 1.55 times faster and 2D single case about 1.1
  times faster on a quiet machine). Results are bit-identical.
- Skip the wake-core trust scan for rays and batches that cannot reach a
  core: a band prefilter on the sorted ray origins finds the candidate
  pairs, dense batches keep the full scan, and lattices below a size limit
  and non-float64 inputs keep the scan only (alpha and sideslip sweeps of
  large lattices about 6 to 36 times faster in this check). The trust
  notes are the same as before for every lattice and ray.
- Speed up the unsteady CPU marches: contract the stationary wake ages
  with 3-index products, use direct 3-vector cross products, vectorise the
  load-point deduplication, cache the flow basis of the gust callables,
  reuse temporaries in the harmonic tail contour, precompute the segment
  vectors of the ring and relaxed-wake kernels, and evaluate the real
  rings and the ground images in one kernel call (stationary time-domain
  marches about 1.5 to 1.7 times faster in the wake contraction). Most
  results are bit-identical; the stationary marches and the ground cases
  change at round-off (at most about 5e-15 relative).
- Recover the chordwise fractions of all strips of an adjoint gradient
  call in one vectorized pass per spacing base, and make the
  precision-independent reference data (unknown map, core groups, edges,
  leg rules, wake nodes, lattice values) once per gradient call for both
  reference builds and the float64 check (gradient calls about 1 to 6 %
  faster on a quiet machine). Jacobians are bit-identical.
- Vectorize and cache the wake-core trust check on geometry content and remove repeated per-case overhead in the lattice, lifting-line, vortex-kernel and GPU engine paths; aerodynamic results, trust scores and warnings stay bit-identical.
- Batch live Ventorum-2D section polars on CPU and GPU during V1 viscous coupling and reuse identical section mappings per call while preserving per-call warnings, caller module filters, serial stopping decisions and bit-identical results.
- Reduce the GPU synchronizations and Warp launches per time-march step of the lattice and 3D panel marches and pack host and device state into fewer transfers. CPU results stay bit-identical.
- The yaw-damping numbers of the documentation solve both lattice parities in one batch and the panel cases in one batch per mesh (fewer factorizations; same numbers to round-off).
- Reduce the Ventorum-2D CPU Newton system to one unknown per station
  above Re 1e5 in compiled float64 solves. Check the full equations and
  use full LU if necessary. `NewtonResult.linear_solves` counts each
  Newton direction once, including refinement and any full LU retry.
  Each Levenberg-Marquardt trial adds one. The results agree with the
  full LU within the Newton tolerance, not bit for bit. With the output
  test below on both paths, a 284-point review grid (NACA 0012, 2412,
  4412 and 0021; Re 1e5 to 6e6; free and forced transition, ground
  effect and flaps) gives the same convergence flags and differences of
  at most 1.5e-14 in Cl, Cd, Cm and transition x/c.
- Reuse a failed angle probe when the cold attempt would reach the same
  stop. This lowers the work counters on some failed angles. The solver
  reserves the original allowance for that probe.
- Run independent Ventorum-2D sequences in parallel with the
  `panel2d_batch` setting from the full tuner. The default
  `build_polar_table(workers=None)` uses this plan when available.
  Set `workers=1` for serial calls.

- Vectorize 3D panel mesh bookkeeping and strip maps. At 1584 full-wing panels,
  mesh construction falls from 11.124 ms to 4.467 ms (2.49x);
  strip mapping falls from 6.561 ms to 1.835 ms (3.58x).
  At 6480 panels the stage speed-ups are 4.60x and 3.59x.
  These are medians of seven interleaved warm runs with 12 CPU threads.
  Mesh fields and CPU/GPU results keep their bits. Full-solve gains remain within the sample spread.

- Drop the body influence cache before evicting a panel solver that exceeds
  the host budget. Keep its solved unit fields when they fit. In a reduced-budget
  experiment at 1584 full-wing panels, repeated Numba solves fall from
  124.913 ms to 4.911 ms (25.44x).
  These are medians of five warm runs with 12 CPU threads. Results keep their bits.

- Read only the machine fingerprint inputs. Avoid the unrelated Windows
  physical-core query. The unchanged hash takes 0.143 ms instead of
  474.669 ms in five interleaved warm runs with 12 CPU threads.

- Assemble only the system in the float64 gradient boundary check. On the
  wing and tail case with 640 panels and six outputs, CPU Numba time falls
  from 1.265 s to 0.530 s (2.39x). GPU Warp time falls from
  0.439 s to 0.232 s (1.89x). The saved gradients are identical.
  These are medians of five warm runs with 12 CPU threads and float32 gradients.

- Memoize equal strip polar reads for one viscous call. A rectangular VLM
  sweep with 160 full-wing strips and 20 angles falls from
  1.048 s to 0.531 s (1.97x, CPU Numba, 12 threads).
  These are medians of five warm runs. The saved numerical outputs are identical.

- Reuse shared wake-ray pairs in cached CPU lattice assembly. For a
  wing and tail sweep of 17 angles with 2560 panels and symmetry,
  Numba falls from 2.187 s to 2.000 s (1.09x);
  Cython falls from 2.251 s to 2.037 s (1.11x).
  These are medians of five warm runs with 12 kernel threads. The
  saved numerical outputs and the source addition order stay unchanged.

- Reuse per-strip wake cores in Numba and GPU ring calls. For the measured
  pitch march (512 bound rings, 200 steps), CPU float64 time falls from
  26.945 s to 19.853 s (1.36x, 12 threads). Warp float32 time falls from
  2.463 s to 1.975 s (1.25x). Each time is the median of three warm runs.
  The NumPy reference and the summation order stay unchanged.

### Documentation

- The statement about the float32 results of the GPU comes from a script now
  (`validation/gpu_float32_difference.py`) and names the cases that it was
  measured on. It replaces "1e-7 to 1e-6 for small lattices", which was not
  exact. The other pages, the tuner and the agent tool give the tolerance of
  the GPU tests and point to the statement in the GPU guide.
- Explain how to set up the Windows compiler, including Visual Studio 2026 Build Tools.
- Show how to check both compiled kernel modules in `ventorum.aero` after installation.
- Document the main-wing root height, the ground-strike check without a bank search, the geometries that the 3D panel method refuses, its body-fixed free-air wake, the first-call compile time and the restart after a re-tune.
- Update the front page with current solver and analysis guides, a runnable
  trust example, reproducible comparison figures, and benchmark data from a
  quiet-machine run, with explicit accuracy and timing limits.
- The verification report prints a percentage that rounds to zero as
  "+0.000 %" on every platform.
- The ground-effect page describes the effect of the section thickness near
  the ground, with its sources. `validation/panel3d_ground_spread.py`
  compares the ground lift gain of the vortex lattice and of the 3D panel
  method at three lift coefficients and generates the table of the page. The
  page also says that the measured lift of a thick wing lies between the two
  inviscid solvers. The lifting-line page has a table of the lift increment
  near the ground from `validation/lifting_line_ground.py`.
- The ground-effect page gives the rating rule of a thick wing at low lift and
  the measured lift coefficients at which the section thickness changes the
  lift by 5 %. `validation/thick_wing_ground.py` measures them with the vortex
  lattice and the 3D panel method.
- The ground-effect page says how each solver treats a section polar of a ground
  height, with and without a viscous coupling.

### Added

- The agent tools `ventorum_panel_analysis` (in `settings`) and
  `ventorum_error_bars` (in `panel_settings`) take the body mesh counts
  `panel_body_n_rings` and `panel_body_n_circ`. Before, the solver refused a
  slender body or a body with many stations above its cap of 2000 panels for
  one body, and the message named two settings that the tools did not take.
  When a call gives no body counts, the tools now solve such a body with
  smaller counts that fit, and a note gives them. The solver itself still
  refuses the body. The error bars have a note that they do not include the
  error of the body mesh.
- `TabulatedAirfoil.h_over_c`: the ground height of a section polar in chords.
  `PolarTable.at` and the live 2D solver source set it, and copies, blends,
  control deflections and the JSON files keep it. None is free air. A section
  polar of a ground height holds the 2D ground effect, and the ground images of
  a wing hold it too. Without a viscous coupling:
  - The nonlinear lifting line removes the image velocity of the polar from its
    section relation, so it counts the 2D ground effect once. This changes its
    lift near the ground with such polars only.
    `validation/nonlinear_line_speed.py` measures it with the polar of an ideal
    flat plate, and the lifting-line page gives the table.
  - The linear lifting line takes the image out of the polar, at the height of the
    polar and at each of its angles, before it fits its line. It uses the
    circulation lift of the polar. The ground images of the wing then give the 2D
    ground effect once, at the height of each strip. With the section point at
    the quarter chord, the upwash of this effect stays that of the height of the
    polar. This changes its lift near the ground with such polars only: single
    solves, sweeps, batches, GPU solves, a slender body, a relaxed wake and the
    gradients. The same script measures it, also with camber and with one polar
    at other heights.
  - The vortex lattice counts it twice, as before. So does the linear lifting line
    with a polar without circulation lift.
  - The vortex lattice and the nonlinear lifting line give a warning in ground
    effect that names the number of such strips and the alternatives: free-air
    section polars, or the viscous coupling with a polar table that has a height
    axis. The linear lifting line gives a warning only for a polar without
    circulation lift, for a circulation lift that does not rise with the angle of
    attack (its strips carry no lift), and for a polar of a height h_p on a strip
    at a height h with |1/h_p^2 - 1/h^2| above a limit (0.15, or 0.06 with the
    section point at the quarter chord; heights in chords).
- The key `trust_rating` in each `irodov` dictionary: the results of
  `height_derivatives` and `derivative_matrix`, and the agent tools
  `ventorum_ground_effect`, `ventorum_stability_derivatives` and
  `ventorum_derivative_matrix`. It is the rating of the Irodov margin: the
  lowest rating of the solved cases for the vortex lattice, and `"UNRELIABLE"`
  for a lifting line. It is None (JSON null) without a margin. No coefficient
  and no other rating changes.
- The lattice solvers give a mesh warning, which is also a trust note without
  a penalty, when the strips of two joined surfaces differ in width by more
  than a factor of 4 at their common edge. This can occur with an explicit
  spacing or with very different strip counts. The theory manual explains the
  error.
- The adjoint gradients of the V1 viscous coupling (`gradients` with
  `coupling="v1"`) also cover a vortex lattice with fixed control points
  (`VLMSettings(fixed_control_points=True)`), for each section lift slope.
  Their reference copy has the matrix of the coupling on the CPU and on the
  GPU: the fixed control points without the section slope rows of the
  inviscid solve. Each V1 gradient call checks that the production state,
  and its response to one equal correction of all strips, solve the lattice
  system of this copy (componentwise backward error). Above 1e-9 for a
  float64 production solve, or 1e-5 for a float32 one, the call raises
  `GradientScopeError`. The notes of the result give the two values.
  `validation/v1_backward_error.py` measures them.
- Reference cases: a result can hold the loads of a part of the
  configuration (`component = "surfaces"` or `"bodies"`), and a geometry can
  have slender bodies without a lifting surface. The validation runner
  compares the component loads of the solver, accepts `--solver panel3d`, and
  uses the isolated slender-body loads for bodies alone with a lattice solver.
  The report names the method and what a component contains, and it refuses,
  with the reason, what the solver does not give. With `panel3d` it marks the
  drag as induced drag, names each surface without a section shape (the solver
  then uses NACA 0012) and gives the error of the solver when it refuses each
  angle of a sweep. The case template describes every field of a body. Existing
  cases and their reports do not change.
- 3D panel body trust rules, body mesh counts and a small wing-body gap note.
  `SolverSettings.panel_body_n_rings` and `SolverSettings.panel_body_n_circ`
  set the body surface mesh counts; `None` keeps the default 32 x 32 mesh,
  whose loads stay bit-identical. Counts below 4 rings or 16 circumferential
  panels are refused with `InputError`. The 2000-panel body cap stays, and its
  refusal message names both settings and gives an example count that fits,
  never below the minimum. A body-only 3D panel result gets the body mesh
  resolution rule, the panel validity rule and the closed-body pressure force
  check (a closed body without a wake has no pressure force in steady
  potential flow; a blunt base or a sharp edge gives a spurious force; the
  check measures the force on q times the largest body section area, so it
  does not depend on `S_ref`, with levels above the corner force of
  pointed bodies that `validation/panel3d_body_mesh.py --force-table`
  measures; the check advises the body mesh settings) instead of the wing
  rules, so its rating does not depend on wing settings that do not change its
  body mesh. The body mesh rule (`body_resolution`) is graded from the error
  of the enclosed volume of each body mesh, with a volume factor per body
  profile that `validation/panel3d_body_mesh.py --volume-table` measures
  against the Munk moment error; the default spheroid mesh is rated HIGH with
  a score below 1. A body alone with a blunt end gets a warning (attached
  potential flow; at a base: no base drag and no base lift, and a real base
  separates; at a flat nose: a real flow separates at the sharp rim and
  reattaches on the body side) and the factor `body_blunt_end`, so it is rated
  LOW or below (an interim rule until a base-separation model exists; a blunt
  body with a lifting surface is refused, see "Changed"). A body alone in
  ground effect is at most MODERATE, with a note of the measured ground
  suction error of the default body mesh. A body at an incidence of 10 deg or
  more gets a warning (no viscous cross-flow force, Allen and Perkins 1951);
  from 15 deg the rating is one band lower and from 20 deg also at most LOW
  (factor `body_incidence`; the band step does not make the score rise with
  the incidence). A
  body alone gets no wing sideslip penalty: the incidence rule counts beta, so
  an axisymmetric body gets the same rating in sideslip as at the same angle
  of attack. In ground effect the ground proximity rule of a body uses its
  largest diameter. Every result with bodies adds a potential-flow limits note
  (no viscous cross-flow lift, Munk moment usually larger than the moment of a
  real body, blunt base separation, and the spurious force of a blunt base or
  sharp edge). A wing-body gap below the measured small-gap threshold gets a
  trust note that the result depends on the mesh at this gap and that the body
  component loads change most, without a penalty.
- Optional kernels of the Tenuon library for the CPU and the GPU (extra
  `tenuon`, experimental): lattice, vortex-ring, adjoint (VJP), 2D panel, 3D
  panel and body kernels, and the dense LU on the GPU. Tenuon is never a
  default. A manual selection (`set_kernel_backend("tenuon")`,
  `ventorum.gpu.set_kernel_backend("tenuon")` or the environment variables
  `VENTORUM_KERNEL` and `VENTORUM_GPU_KERNELS`) and a choice of the tuner
  both need a passed parity check against the numpy reference kernels on the
  machine. The tuner can choose Tenuon for the lattice kernels, the VJP
  kernels and the CPU kernels of the 3D panel solver; on the GPU only at
  float64, where its lattice and VJP kernels run. The GPU 3D panel path, the
  2D panel kernels, the body kernels and every dense LU on the GPU use Tenuon
  only after a manual selection; a tuned Tenuon choice keeps the LU of
  PyTorch. A manual selection that cannot run refuses the GPU solves with
  the reason; `gpu.info()` and the machine tool of the agents then give it in
  the key `kernels_reason`. Without Tenuon, or with Tenuon not selected, no
  result changes.
- The dispatch records name Tenuon where it ran. In a GPU lattice solve,
  `dense_solve` is `"tenuon"` when Tenuon `DenseLU` solved a system (after a
  manual selection: the Newton steps of the nonlinear lifting line and large
  float32 systems), and `"torch"` with a tuned Tenuon choice. In a GPU 3D
  panel solve, `kernel_backend` is `"tenuon"`, and `solve` is `"tenuon"` or,
  for float64 systems of 256 rows or more, `"tenuon_mixed"`: a
  float32 factor with refinement in float64, with the keys
  `refinement_steps` and `refinement_fallback`. The device note of a GPU
  panel time march names the Tenuon dense solver. `bodies` is `"tenuon"` when
  the Tenuon body kernel ran. `GradientResult.partials` names the kernels
  that computed the partials: a float32 GPU gradient with a Tenuon choice
  runs the Warp or PyTorch kernels, and a note gives the reason.
- `Panel2DResult` has a new optional `details` dict field (empty by default).
  The 2D panel inviscid and viscous results record
  `details["dispatch"] = {"backend": "tenuon"}` only when numbers of the
  result come from a 2D panel Tenuon kernel, also when the solve took a
  matrix from the cache that a Tenuon kernel assembled earlier; other
  results have no `dispatch` entry. The other result fields do not change.
- `SolverSettings.nonlinear_low_memory` (default False) is an explicit
  opt-in for the nonlinear lifting line on the CPU: the single solve, the
  sweep, the batch, the chunked sweep and the CPU fallback of the GPU
  nonlinear solve evaluate the velocity-tensor influence in blocks of
  target rows and keep only the Jacobian and its LU copy (about 16 bytes per
  unknown squared, against the 48 bytes per unknown squared of the default
  estimate). The results are bit-identical (with the numpy reference
  kernels: equal to round-off); the path is slower, because it
  evaluates the kernel again in each pass over the blocks.
  `validation/bench_nonlinear_low_memory.py` measures the cost on a machine.
  The option is validated as a boolean and never chosen automatically; the
  default path and its results do not change. Its memory estimate adds a
  block term and a state term from the code, so it is an upper bound of the
  peak of one case with the compiled kernels. A slender body with a washed tail in ground effect keeps
  the full tensor, and its memory check uses the default estimate. The
  memory warning of the default nonlinear estimate names the option on the
  host warning and on the GPU host-term warning, not on the GPU device
  warning. The agent tool schema does not accept the option yet.
- A result note says when a solve ran on the CPU because the GPU had too
  little memory. It gives the memory estimate, the free memory and the
  device, or the out-of-memory error. It is in `details["notes"]` and in
  the trust warnings of a solver result, and in the notes of a time march.
  The derivatives (static, rate, height, control and dynamic) and the
  derivative matrix, the gradients of the lattice solvers, the trim, the
  mesh studies and the numerical error bars have it once in their notes.
  `RelaxedWakeResult`, the result of `PanelSolver.solve_relaxed`, has the
  new field `notes` for it. Coefficients, trust scores and ratings do not
  change.
- Steady stall hysteresis and asymmetric seeds are options: `hysteresis=True`
  of `analyze_sweep`, the nonlinear `solve_sweep`, the V1 and 2D viscous
  solvers and the agent polar tools, and `SolverSettings.asymmetric_seed` in
  [0, 1) (relative for the nonlinear lifting line, an absolute offset in
  degrees for the V1 coupling). The three solvers return the up branch in
  input order with one `details["hysteresis"]` schema (`branch`, `other`,
  signed `difference`, `differ`, `tolerance`, `range_deg`, `differing_deg`,
  `start`, `other_result`); the trust rating follows the solver's existing
  rule for a second root, the note goes into the trust warnings, and one
  record per root is kept. The down branch uses the selected device and the
  up branch is a continuation pass in ground effect; the asymmetric seed
  reports `details["asymmetry"]` and a note. Defaults leave every result
  bit-identical.
- Slender bodies in the 3D panel solver under the release rule: a body alone
  and bodies clear of every lifting surface are solved with the default
  `mesh_body` mesh merged after the lifting-surface panels, in free air and
  in ground effect; a wing-body junction is refused by `check_body_support`
  with a clear message, and two contacting bodies are refused by the mesh
  builder. The totals include the body pressure loads, `details["component_loads"]`
  gives the force [N], the moment [N m] and the coefficients of each surface
  and body, and trust notes report that a body has no wake in the Trefftz
  induced drag and that body carry-over at a junction is not modelled. A
  centreline body with a symmetric flow uses the half mesh; other body cases
  use the full mesh. The body mesh has a cap of 2000 panels, a trust warning
  above 8000 solved panels and a hard cap of 10000 solved panels; a body mesh
  below the default counts gets the `body_resolution` trust warning and
  penalty; the mesh error estimate includes the bodies (with a note, and no
  study for a body-only case); the exact body ground clearance is checked
  with `probe_gap`; the GPU backend agrees with the CPU in float32 and
  float64; and the 3D panel agent tool accepts bodies and counts their panels
  in the mesh and work estimates. Cases without a body do not change, bit
  for bit.
- Slender bodies in ground effect now run on the GPU path of the lattice
  solvers (the ground image wash and the image loads of the bodies), give
  adjoint gradients (`gradients`, `gradient_vjp`, `check_gradients`, and
  the input error bars of the height), and are accepted by the agent
  tools. Before, the GPU fell back to the CPU, the gradients were refused
  and the agent tools refused the case although the Python API solved it.
  The GPU results agree with the CPU to round-off in float64. The
  automatic device choice counts the body work in ground effect: a body
  case below 480 panels in float64 stays on the CPU, and the float32 cost
  model adds the body time of each device. CPU results do not change.
- `SolverSettings.panel_gust_froude_krylov` (default False) adds the
  Froude-Krylov force of a uniform gust to the 3D panel time march: the
  pressure-gradient force rho V dw/dt on the closed mesh of the current
  pose, with its moment about the reference point (J. N. Newman, Marine
  Hydrodynamics, 2018, section 4.17). It is about 1.4, 4.2 and 8.8 % of
  the unsteady lift of a wing of 4, 12 and 24 % thickness at a reduced
  frequency of 0.5. A non-uniform gust gets no term and a trust note. The
  agent time-response tools accept the setting. With the setting off,
  results do not change.
- The V2 strip boundary layer of the 3D panel method (`solve_viscous`
  with the strip layers) now works in ground effect (the strip response
  carries the ground images of the body and wake sources, and the strip
  wake follows the free stream), with body rates (the rotation onset
  reaches each strip section), and with several conditions at one height
  (an alpha or bank sweep). A blunt trailing edge and its base drag are
  supported on the internal strip path; the public panel mesh closes the
  trailing edge, so the option is not public yet. Free-air results with
  a sharp edge and no rates do not change.
- The V2 strip boundary layer of the 3D panel method accepts the pressure
  Kutta condition: the trailing-edge pressure equality joins the coupled
  strip solution, and the outer convergence test includes its residual.
  The panel source responses of V2 also run on the selected device, with
  the strip layers, the field assembly and the Kutta Newton on the host
  in float64; the automatic device choice keeps the CPU because the host
  strip work dominates. The V2 results with the Morino condition do not
  change.
- The 2D coupled viscous solve checks a closed sharp trailing edge for a
  second converged solution (`check_two_solutions`, default True, on
  every 2D entry point, the live polar source and the agent airfoil
  tool). When a second start converges to other loads, the result keeps
  the primary loads and gets a two-solution rating: UNRELIABLE when the
  spread is above max(1 % of the value, 0.01) for Cl, 1e-4 for Cd or
  2e-3 for Cm, else MODERATE with the spread as an uncertainty. The
  details give both solutions, the work of the check and, for
  information only, the result of a minimally opened trailing edge. A
  flagged angle stays in the live polar with its rating, and the V1
  coupling lowers the trust of the strips that read it and names them in
  a warning. A polar blend keeps the worst rating of its inputs. Loads of
  an angle without a flag do not change.
- `gradients()` gives adjoint gradients of the 3D panel solver for the
  flight-condition inputs (alpha, beta, V_inf, rho, p, q, r, and h in
  ground effect) and the outputs CL, CY, CDi (Trefftz), Cl, Cm and Cn, on
  the CPU and the GPU. The adjoint uses the factors of the production
  solve; in ground effect the derivative of the system for alpha, beta
  and h comes from central differences of the float64 assembly with the
  far-field mask frozen at the base geometry, and a note warns when a
  panel pair is near its far-field switch. `gradient_vjp`, geometry
  inputs and the pressure Kutta condition are refused with a clear
  message. Results of a solve without gradients do not change.
- Ventorum-2D: a converged viscous result has `details["near_wake"]`: the
  A4 measure of the near-wake source oscillation and of theta and ue, and
  the first ten values of each trace. It is a mesh-review aid only; it does
  not change a load, a flag or the trust rating. For an array of angles
  `details` is a list with one dict per angle.
- The 2D theory page has a Reynolds-number table (NACA 0012 and 4412,
  4 deg, Re 1e5 to 3e6) generated by `validation/document_numbers.py`.
- Slender bodies in ground effect for the vortex lattice and the linear and nonlinear lifting lines: ground images of the body sources and doublets, image-source suction, the pitched-body ground moment, the image-doublet added-mass change and the wash of the image body on surfaces clear of the body. Body skin clearance and ground-strike checks apply to ground placement, sweeps, height derivatives, uncertainty trials and derivative-mesh probes with the exact tilted-plane support. Bodies stay refused in Fourier, the 3D panel solver, the viscous coupling and the unsteady entry points; cases without bodies do not change.
- Slender bodies on the GPU path of the vortex lattice and lifting-line solvers, in the discrete adjoint gradients for flight inputs and wing nodes in free air, and in the agent tools, which accept strict body station tables and report per-body loads and the surfaces that receive wash. The body terms use float64 with either lattice precision, and the derivative uses the shared trailing-edge wake-core rule. Cases without bodies do not change; ground effect keeps its gradient refusal.
- Add a trust note without a penalty for an explicit vortex-lattice grid with fewer than 16 chordwise panels per side on a cambered main surface, and keep the camber-moment warning for cambered non-main surfaces. Flat symmetric mean lines such as NACA 0012 do not warn, and all scores, ratings and results stay unchanged.
- Add a strip-spike trust warning and the same 0.40 numerical penalty as the saw-tooth rule for the converged primary post-stall root of the lifting-line viscous coupling (not alternative branches or attached flow) whose strip angles have a sharp turn or a one-strip stall region, and record the spike strip indices in the result details. The saw-tooth and strip-spike penalties are independent and add when both apply. Loads, convergence, verification numbers and stored expected values do not change.
- Tests of the flap ground factor of the V1 coupling against Ventorum-2D in ground effect and the VLM, with the comparison in the theory manual.
- A trust warning and a theory note for the pitch-moment change with height of low-aspect-ratio wings at high incidence, where the VLM and the 3D panel solver disagree in sign with the Fink and Lastinger data (NASA TN D-926).
- An experimental relaxed wake for the 3D panel solver (PanelSolver.solve_relaxed), with both Kutta conditions, ground images, convergence checks and the wake geometry for plots. It is a sensitivity tool: the effect depends on where the wake sheet ends. The rigid wake stays the default.
- The 2D viscous result reports the requested and achieved trip, the side minimum and an earlier natural onset (displaced trips), and load suitability apart from convergence. The 3D panel thickness warning and the section documentation are corrected.
- Add `decambering="fixed_lift"` to the viscous coupling of the 3D panel, vortex lattice and lifting-line models. It corrects the section quarter-chord moment at the original strip lift, keeps the wing forces and their moment arms, and flags a nonfinite or unavailable section moment. The default path does not change.
- An experimental opt-in relaxed wake for the vortex lattice and the lifting lines, with convergence diagnostics, a trust note, a wake plot and wake-surface contact checks. It is a sensitivity tool: only part of the flap cases converge, and it is not suitable for reliable drag corrections. The rigid wake stays the default.
- Slender bodies in the free-air vortex lattice and the linear and nonlinear lifting lines: the Munk moment with Multhopp's elliptic-section weighting and the slender-body side force are added to the totals, the loads per body are in `details["body_loads"]`, and surfaces clear of the body (for example a T-tail) get the body upwash and sidewash. Surfaces that cross a body stay continuous like the wing and get no body wash. Fourier, the 3D panel solver, the viscous alpha correction, the unsteady entry points and ground effect refuse bodies for now. Cases without bodies do not change.
- An optional helper in `ventorum.viscous.polar_refinement` retries an
  incomplete live section polar once on a finer section mesh. It keeps every
  solved angle, accepts only a whole table with better coverage toward zero
  lift, and never selects a mesh from measured forces. Defaults do not
  change.
- Optional Sheng-Galbraith-Coton deep dynamic stall model for the strip time march, the indicial response and free flight. It adds the leading-edge vortex lift and moment, fed from the lagged attachment, with a centre of pressure that moves aft only. The state carries through free flight and the GPU march. Warnings are given in ground effect, for an onset angle above the polar lift peak, and above a local Mach number of 0.3, which also lowers the trust score. The theory and user documents state the known limits.
- Experimental strip integral boundary-layer coupling of the thick 3D panel wing (`coupling="v2_strip_ibl"` of `solve_viscous`). Each strip solves the Drela-Giles integral equations on the panel edge speeds, and the displacement returns to the panel solution as wall and wake sources. The option warns at each call, refuses quarter-chord sweep outside -5 to 20 deg, and gives NaN wing loads when it does not converge. The default coupling does not change.
- The agent and MCP time-march tools accept the pressure Kutta condition for
  the panel march, with its convergence diagnostics and trust; the airfoil
  polar tool passes the `base_drag` option to Ventorum-2D (refused for
  XFOIL). The docstrings of the time-domain functions describe the GPU panel
  march, the device fallback and the lattice-only `polars` and
  `dynamic_stall` inputs.
- The unsteady 3D panel march accepts the pressure Kutta condition
  (`panel_kutta="pressure"`) on the CPU and the GPU: a Newton iteration per
  step drives the trailing-edge pressure jump of the unsteady Bernoulli
  equation to zero, with the backward-difference doublet rate and the
  tangential motion of the control grid in the Jacobian; it reduces to the
  steady pressure Kutta condition in the steady limit. Morino stays the
  default. With automatic device choice, a march that does not fit in GPU
  memory now falls back to the CPU and records the reason. A failed
  pressure Kutta step gets the same trust penalty as a steady solve that
  does not converge.
- The automatic device choice of the unsteady 3D panel march counts one
  body configuration per sample in ground effect or with moving controls,
  and one configuration for rigid motion in free air. Such marches, also
  with Morino Kutta, can now run on a different device than before. The
  results on a given device do not change.
- Ventorum-2D gives one `TransitionResolutionWarning` per call (per
  sequence in the batch solver) when the change of the shape factor H or
  of the edge speed between stations near transition exceeds the panel
  density guidance of the XFOIL user primer (Drela and Youngren) at one or
  more angles. It lists the angles, the sides and the x/c intervals and
  recommends a mesh check. The new result fields `transition_H_drop` and
  `transition_ue_change` give the values of each angle. The class is
  exported by `ventorum.panel2d`. The loads and distributions do not change.
- The unsteady 3D panel march runs on the GPU for `time_response`,
  `time_response_batch`, `indicial_response`, `free_flight`,
  `free_flight_batch` and the agent tools, with the automatic device choice:
  device-resident wake, doublet history and factors, a matrix-free sum of
  the older wake rows, Woodbury updates of the moving first wake row and
  GMRES with the previous factors after a control or ground change. Float32
  solves use float64 residual refinement; a missed refinement floor caps the
  trust rating. A CPU fallback records its reason.
- The lattice time march accepts section polars and an optional
  Goman-Khrabrov dynamic stall model (one attachment state per strip,
  Goman and Khrabrov 1994, with the Leishman and Beddoes static inversion):
  `time_response`, `time_response_batch`, `indicial_response`,
  `free_flight`, `free_flight_batch` and the agent tools take `polars` and
  `dynamic_stall`. The strip correction is solved by Newton at each step on
  the CPU and the GPU; without these inputs the results do not change.
  Trust warnings report stalled strips, the peak dynamic lift excess, the
  uncalibrated constants and the use of free-air constants near the ground.
- The viscous coupling (V1) runs its influence solves on the GPU for the
  vortex lattice, the linear lifting line and the 3D panel coupling, with the
  automatic device choice. The strip iteration and the polar reads stay on the
  CPU. Float32 solves use float64 residual refinement. When the refinement
  does not reach the floor of its method (1e-12 for the lattice, 1e-8 for
  the panel coupling), the result gets a trust warning and a rating of at
  most MODERATE, or UNRELIABLE above a residual of 1e-3. Memory limits give
  a refusal.
  Before, the panel coupling refused GPU requests.
- The viscous coupling of the 3D panel solver has the option
  `decambering="moment_only"`: it reads the section polar at the inviscid
  section angle and adds only the change of the quarter-chord section couple
  (Düssler and Palacios, AIAA Journal 2024), so the lift, the pressure load
  and the wake stay inviscid. It is a published post-process, not a better
  pitch prediction: no improvement against reference data is shown yet.
  The default does not change.
- `complete_post_stall` extends a section polar past its last point on both
  sides with a Kirchhoff separation blend and the Viterna and Corrigan
  post-stall branch (to 90 deg), with Cm from the Rayleigh pressure centre
  where the input gives Cm. It is off by default. Completed points carry a
  flag, and a wing result that reads them gets a trust note and a penalty
  that grows with the share of span or lift on completed points.
  The automatic flap shift keeps the flags. The stall limits of the
  trust score use the input points only.
- The unsteady 3D panel method is public: `time_response`,
  `time_response_batch`, `indicial_response`, `free_flight` and
  `free_flight_batch` accept `solver_type="panel3d"`, with the same agent and
  MCP tools. The time step is tied to the chord mesh by one resolution
  factor (default 20 chordwise panels from a convergence test); an explicit
  step off the tie gets a trust note. It runs on the CPU in float64 with the
  Morino Kutta condition, and the known incidence-rate moment error of the
  thin-wing check is a stated limit.
- The private unsteady 3D panel stepper moves sealed control surfaces on a fixed
  panel mesh: hinge velocity in the onset with the normal velocity of the moving
  grid, grid slip in the pressure, updates of the moved influence blocks and
  gradient stencils, and the ground images. Controls with overlapping side
  transitions are refused. A
  static deflection equals the steady panel solver to round-off, and a moving
  flap in ground effect equals an explicit mirror pair. There is no public API
  yet.
- The private unsteady 3D panel stepper supports spatially varying gusts (the
  gust objects of the lattice march; a uniform gust has no Froude-Krylov term,
  so it equals rigid motion) and flat-ground effect with images of the body and
  the wake, a direct refactorization at each new relative pose, a ground-strike
  check and symmetry folding for longitudinal runs. There is no public API yet.
- `ventorum-tune --max-threads N` and `--no-gpu` cap the tuning load (for thin laptops); every progress line is flushed. The agent tool `ventorum_tune_machine` takes the same limits (`max_threads`, `no_gpu`).
- The AVL comparison harness compares the rate derivatives in stability axes.
- Multi-row VLM can hold the control points fixed and match the section lift
  slope with a calibrated strip feedback instead of the control-point shift:
  `VLMSettings(fixed_control_points=True)`, also from the top-level `ventorum`
  package. For any slope ratio, the section keeps its zero-lift angle, its
  moment at zero lift and its centre of incremental lift at the quarter chord.
  With a Mach number, the stretched section gets the physical slope a0 / beta.
  The CPU, Warp, PyTorch, adjoint, harmonic and time-domain paths support the
  option. In ground effect, a case is refused when the feedback crosses a
  singular system or amplifies a strip mode by more than 10, and an
  amplification from 2 to 10 gives a trust warning and a penalty. A one-row
  lattice keeps the shift and says so in a note. The default stays the shift.
- The 3D panel trust notes give the chordwise count per side that puts three cosine panels within the fitted nose radius (76 for NACA 0006, 51 for 0009, 38 for 0012) when the mesh has fewer, so that thin sections get a resolved nose pressure; the default spacing and all results do not change.
- The spanwise mesh-convergence study checks its reference level against the trend of the finest levels and says when the reference is a possible outlier, instead of advising more refinement.
- The mesh-convergence study reports the chordwise counts it holds fixed and warns when they are below the solver guidance; it is a spanwise study only.
- The mesh-convergence study accepts lateral coefficients and their sideslip derivatives as targets (Python API).
- `GroundEffectResult.totals` returns the solver totals, so ground-effect and solver results share one interface.
- Static derivative results name the moment reference point and say that the static margin is a CG margin only when that point is the CG.
- Error bars flag an observed order clamped at its lower limit (`order_clamped_low`) and report the raw spread of the mesh values; the bar is unchanged.
- Agent tools: a wing or section `shape` accepts airfoil coordinate text (Selig or Lednicer) as the 2D airfoil tools do; file paths are documented. The parser checks the outline of the text, so each solver refuses a bad outline with the same message.
- Agent tools: the 3D panel analysis accepts the pressure Kutta condition, settings accept the spanwise spacing schemes of the Python API, and the panel analysis can return the node coordinates (rounded to 6 decimal places) and panel indices (`return_mesh`). `settings_used` repeats the spacing, with a note when the Fourier solver ignores it.
- Agent tools: a null condition estimate comes with `condition_number_reason`; `get_tool_schemas` has a compact export for clients with a small context.
- Estimate the work of dynamic derivatives, time histories and indicial responses before a solve (`estimate_only=True`).
- Report completed frequencies and time steps of long unsteady solves through a callback or a flushed line on stderr (`progress=`).
- Show a trailing-edge panel to wake row length ratio outside [0.8, 1.25] in the trust warnings of unsteady results.

- `AirfoilShape.problems()` gives advisory notes for irregular leading-edge spacing, curvature sign changes and slope jumps, a reversal of x near the nose (in the surface-order note), and local oscillation of the mean line (with its ratio to the limit), so a bad coordinate file is seen before a polar sweep.
- Add optional elliptic bodies to aircraft geometry, copies and JSON.
  The new `ventorum.bodies` package computes isolated loads, ground clearance
  and geometry inputs for parasite drag. Solver totals still cover the lifting
  surfaces alone.
- Add a private CPU time stepper for rigid 3D panel meshes in free air. It sheds
  the new wake line a quarter step behind the trailing edge, as the lattice
  time march does. Refine the time step together with the chord mesh: a
  smaller step alone can increase the error.
  It reuses the body factorization and sheds a prescribed Morino wake.
  The public time-response and free-flight functions are unchanged.

- Set `profile_drag=True` to include section drag and its moment in time
  response, indicial response and free flight. Free-flight trim uses the
  same option. Batch cases and agent tools accept it. The default is off.
- Set `decambering="two_variable"` in `solve_viscous` to match section lift
  and quarter-chord moment with a vortex lattice that has at least two
  panels along the chord. The default still matches lift only.
- Agent flight conditions accept optional `mach` where the Python path accepts it.
  The solver correction, trust rating, scope refusal and speed mismatch note follow
  Python. Tools without Mach support keep a refusal that states the reason.
- Time histories report the peak local onset Mach number and its time. At or
  above the incompressible limit, prescribed, free-flight, batch and indicial responses
  give one warning and apply the steady compressibility trust rule. Loads
  and coefficients are unchanged.
- Set `base_drag=True` in `solve_viscous`, `solve_viscous_flapped`,
  `ViscousCase` or the Ventorum-2D polar source to add the base pressure
  loss of a blunt trailing edge (Hoerner; two-dimensional increment as
  given by Grasso, 2014) to `Cd` and `Cd_pressure`. The moment transfer
  to other reference points then uses the corrected pressure force. The
  correlation is for a fully separated turbulent base and gives too much
  drag for a gap thinner than the boundary layer. The default is off,
  because the term made the drag agreement worse on the studied sets.
  Default results do not change, so the solver revision stays the same.
- Add a closed wing-body mesh for `PanelSolver`
  (`ventorum.panel3d.junction.mesh_wing_body`): one mid wing on one body of
  revolution with pointed ends, in free air. The wing root nodes are body
  nodes, the surface gradient ends at the line where the root wake lies
  against the body side (`PanelMesh.cut_edges`), and the root wake follows
  the body to its tail. The automatic spanwise spacing limits how narrow the
  root strip can be beside the body panels (`JUNCTION_ROOT_STRIP_LIMIT`). The
  relaxed wake, sideslip, body rates, the unsteady march and the viscous
  couplings refuse this mesh. `validation/panel3d_wing_body.py` measures the
  mesh. Other results do not change.
- `PanelSolver` solves the closed wing-body mesh above a level ground plane. The
  root wake follows the side of the body to its tail and then runs along the free
  stream, as the other strips. Bank, sideslip, body rates and a plane that is not
  below the aircraft are refused, and a body or a wing that touches the ground
  gives advice. Results in free air and results of wings and bodies alone do not
  change.
- `vt.analyze` with the 3D panel solver solves one mid wing on one body of
  revolution above level ground, with the shapes that it accepts in free air. The
  clearance ratio and the thick-wing rule of the trust score use the smallest
  clearance of the wing and the body. The result has trust notes on the wake, on
  the height derivatives and on the range of the checks. The agent tools accept the
  height. `validation/panel3d_wing_body_ground.py` measures the loads: all checks are
  inside their limits except the change of the height centre with the mesh, for a
  small body near the ground.
- `vt.analyze` with the 3D panel solver solves one mid wing that crosses one
  body of revolution, up to a body radius of 0.2 of the semi-span
  (`JUNCTION_RATIO_LIMIT`), without sideslip and body rates. The
  result has the loads of the wing and of the body, the strips of the exposed
  wing and its own trust notes, and the drag comparison of the trust score
  includes the load on the wake along the body. Each other contact of a surface
  and a body is refused with its reasons and with advice. The agent tools
  accept the same aircraft. `validation/panel3d_wing_body.py --analysis`
  measures the acceptance table through the analysis, on two bodies.

### Changed

- The section moment of a strip without a mean-line mesh is now a pure couple
  about the span axis of the strip. With flow along the span (sideslip,
  dihedral at incidence, body rates), the couple turns normal to the onset,
  as the torque of a stream on the closed loops of the camber vortices. It has
  the dynamic pressure of the onset in the section plane and the sweep factor
  of the mid-chord line (the flap part: of the hinge line). It applies to the
  lifting lines, the lattice with one chordwise panel, lattice surfaces without
  a mean line, the panel-method and viscous couplings, the harmonic solver, the
  time march and the relaxed wake, on the CPU and the GPU. Before, it had the
  whole onset speed and no sweep factor, and its axis was in the plane of the
  onset and the bound vortex. A wing without sweep, taper, dihedral, sideslip
  and body rates does not change. A tapered wing changes a little, because its
  mid-chord line has some sweep. On swept and sideslipping wings, the couple is
  much closer to that of the vortex lattice on the mean line. The total moment
  at zero lift of some cambered swept wings moves away from the lattice, in
  particular in large sideslip, because the former couple hid the basic load
  that this lifting line does not have. In sideslip, the rolling moment of a
  cambered wing with polar couples changes on swept wings. On unswept wings at
  zero lift, it stays near that of the mean-line lattice (table in the theory
  manual). The lift and both drags do not change. `Cm_section` holds the applied coefficient about
  the span axis (theory manual, Forces and moments, Section couple of a strip).
- The hinge moment of the section mode (lifting lines and the lattice with one
  chordwise panel) has the dynamic pressure of the onset in the section plane,
  and the sweep factors of the hinge line: one cosine on the part that follows
  the lift, two on the part of the flap at zero lift. Before, it had the whole
  onset speed and no sweep factor. On a swept wing or in sideslip, it is much
  closer to that of the chordwise lattice (theory manual, Control surfaces,
  Section mode). A wing without sweep, sideslip and dihedral does not change.
  The chordwise lattice does not change.
- **Early stall warning of the lifting lines (rating only).** The stall rules
  of the linear and nonlinear lifting lines now read the section lift on the
  speed of the section relation, `|W_s|`, not the strip `Cl` on the whole
  onset speed. In sideslip on a swept wing, the old rule could miss the stall:
  on a wing of aspect ratio 8 with 30 deg of sweep at 20 deg of sideslip, it
  saw 71 % of `Cl_max` half a degree before the stall of the nonlinear line,
  where the section had 96 %. On 140 random wings with a stall polar (both
  lines, 4 to 22 deg in steps of 0.5 deg), the old rule warned before the
  first stall on 108 (nonlinear) and 112 (linear) wings, and the new rule on
  all 140. On these wings, each new warning is followed by a stall within 3
  deg, as the warnings without sideslip are; on other wings a warning can come
  more than 3 deg before the stall. 4 % (linear) and 1 % (nonlinear) of the
  points change their rating. Loads do not change.

- **Profile drag at the local speed of each section (results change).** The
  profile drag of a strip is now `1/2 rho |W|^2 c ds Cd`, with `W` the local
  velocity at the section: the onset plus the velocity that the vortices and
  their ground images induce there. Before, the dynamic pressure was that of
  the onset. `CDp` and `CD_total` change, and the moments from the profile
  drag with them. The lift, the induced drag, the section moment and the hinge
  moments do not change, and no rating changed in the cases below. `CL`
  changes by less than 2e-6 with body rates, from the lift part of the profile
  drag. Measured change of `CDp` on straight, swept, bent and winglet wings
  and a wing with a tail: free air -0.8 to 0.0 %; sweep, dihedral and winglets
  -2.2 to +0.9 %; sideslip -0.3 to -0.1 %; body rates -0.5 to 0.0 %; ground
  `h/c` 1 to 2 -6.2 to -1.4 %; ground `h/c` 0.3 to 0.5 -17.9 to -7.4 %.
  `CD_total` changes by -8.2 to +0.4 %. Single surfaces can change more: in
  biplanes (gap 0.5 to 2 chords) the lower wing by -13 to -3 % and the upper
  wing by +2 to +9 %, the fin of a T-tail by -12 to -6 %. Past the stall (40
  random wings at 18 and 22 deg), `CDp` changes by -8 to +13 %. In sideslip,
  the drag follows the whole speed, not the speed in the section plane. A
  lifting line takes `W` at the section points of its section relation. A
  vortex lattice takes it at the Weissinger points of a lifting line of its
  strips, not at its force points, whose velocity grows without limit at a
  sweep or dihedral break. A strip at a kink can still take a speed that
  depends on the mesh, with very different strip widths or in sideslip (see
  the theory manual). A polar of a ground height holds the image of its
  section, so `W` leaves it out. The CPU, GPU, batch, sweep, relaxed-wake,
  coupling and gradient paths use the same speed. A time march multiplies its
  onset speed by the ratio of this speed to the onset speed in its steady
  state at the t = 0 controls, so it agrees with the steady solve; this is
  meant for small motions near the ground, and there the steady incidence
  derivative includes the change of this ratio. A direct lifting-line solve
  gives `W` itself, so its profile drag needs no extra kernel evaluation. The
  classical lifting line keeps the free-stream speed, and the 3D panel method
  and its couplings are not changed.
- The rating of a body mesh in the 3D panel method follows the corners of a
  body with straight lines between its stations. The predicted error of the
  Munk moment is 1.25 times the volume error of the mesh plus 0.08 times a sum
  over the convex corners. A corner counts with the square of its turn, with
  its section, and with the axial length of the panels near it, and more on a
  short body. Before, the predicted error was 3.3 times the volume error, and
  the rule did not see the corners. On the default mesh, a body with a steep
  corner goes from MODERATE to LOW, and a body with small corners only goes
  from MODERATE to HIGH. With few axial intervals, a rating can go up or down.
  The rule acts on a body alone and on a wing with bodies. The manual gives the
  counts of right and wrong ratings from 4 axial intervals on (Ventorum-3DP,
  body mesh).
- The trust score has a rule for a free-stream wake that lies over the surface that
  sheds it. On a rounded tip and on a strongly swept trailing edge, a wing in
  sideslip can let the stream in through the trailing edge. The flow equations do
  not determine the circulation of these strips. At some angles that depend on the
  mesh, the loads have no bound, for example a lift of the wrong sign with the
  rating LOW. The rule (factor `inflow_wake`) measures the solved circulation and
  the wake lift of these strips. Past a limit the rating is UNRELIABLE, and near it
  or with a long inflow edge at most LOW. It applies to the vortex lattice, the
  lifting lines and their viscous coupling, on the CPU and the GPU. The loads do
  not change. The manual explains the cause and gives a table for a circular wing
  (Vortex-lattice method, Wake outflow in sideslip).
- The pressure force check of a body alone in the 3D panel method has one
  level for each body profile, on q times the largest section area. Before, all
  bodies had a warning level of 0.07 and a strong level of 0.21.
  - A spheroid gets the penalty 0.40 above 0.01. Its mesh is the same at the
    nose and at the tail, so a correct solution has such a force only on a
    coarse mesh in a very small gap to the ground or to another body. Before,
    a wrong solution of a spheroid could have the rating HIGH.
  - A body with straight lines between its stations has a corner at each
    station. A corner gives a force also on a correct solution. The level of
    the penalty 0.40 grows with the square of the largest corner. At 40 deg it
    is 0.3 for a convex corner and 0.2 for a concave one (the start of a flare,
    the end of a rear step), and the larger level counts. Below the level, a
    force above 0.07 gives a note without a penalty.
    Before, a body with a steep nose could be LOW or UNRELIABLE on one mesh and
    MODERATE on the next one.
  - With body rates, and above a ground plane that is not parallel to the
    stream, a body has a real drag. The check no longer reads it as an error.
- The nonlinear lifting line takes the section lift at the local speed and the
  local angle in the section plane: `G = 1/2 c W_s Cl(alpha_s)` (M. Drela,
  "QPROP Formulation", 2006, equation 16; A. van Garrel, ECN-C--03-079, 2003).
  The chordwise speed of the section is the speed normal to the bound vortex,
  divided by the cosine of the sweep. Before, the section lift used the
  free-stream speed and the vortex force used the local speed. The circulation
  was then wrong in sideslip, on a swept wing with dihedral, and near the
  ground, where the lift increment was too large. The relation is the same in
  free air and in ground effect, with body rates, on the CPU and the GPU, in
  the low-memory path and in the gradients. It gives the circulation of very
  long wings with sweep, sideslip, dihedral, twist and camber within the error
  of their finite aspect ratio. For sections without camber, the lift increment
  near the ground agrees with the vortex lattice.
  `validation/nonlinear_line_speed.py` measures this, and the lifting-line page
  gives the tables. The results of this solver change:
  - In free air without sideslip, CL and CDi change a little. The change
    increases with the angle of attack, the sweep and the camber. It is larger
    on a swept wing with dihedral. On a wing with a large sweep, CL is nearer
    to that of the vortex lattice. On a flat wing with little or no sweep at a
    high angle of attack, CL is a little further from it: the former error
    partly hid the lift deficit of one vortex per chord.
  - In sideslip, the lift changes, and the rolling moment of a swept wing
    changes strongly.
  - Near the ground, the lift increment is smaller. The Irodov margin of a wing
    with a tail is nearer to that of the vortex lattice. It stays UNRELIABLE.
  - Past the maximum lift, the equations have more than one solution. The solver
    can find another one than before, so CL at one angle can change strongly, in
    both directions.
  - `alpha_eff` and `alpha_i` use the chord axis of the relation.
- The linear lifting line has the same section relation for a linear section and
  small angles: `2 G / (a0 c) = W . (n - alpha_L0 a_s)`, with the local velocity
  `W`, the strip normal `n` and the chord axis `a_s`. Before, it had the
  equation of W. F. Phillips and D. O. Snyder (2000), which uses the free-stream
  speed in the section lift. The matrix, the right-hand side, sweeps, batches,
  the GPU, slender bodies, the experimental relaxed wake, the gradients, the
  error bars and the viscous coupling (`solve_viscous(..., model="llt")`) use the
  new relation. The circulation of very long wings now agrees with the exact value
  within the error of their finite aspect ratio, also with sweep, camber and
  sideslip together. For a linear section, the two lifting lines have the same CL
  at small angles, also in sideslip. `validation/nonlinear_line_speed.py` measures
  this for both solvers. The results of this solver and of the coupling change:
  - In free air without sideslip, the change is small. In the check `former` of the
    script, CL changes by at most 0.62 % at 4 deg and 1.49 % at 10 deg, on a swept
    wing with dihedral and camber. On the other wings it changes by at most 0.15 %
    at 4 deg and 0.86 % at 10 deg. A level strip without induced velocity has no
    lift at `tan(alpha) = alpha_L0` (before: `sin(alpha) = alpha_L0`).
  - In sideslip, the lift changes, and the rolling moment of a swept wing
    changes strongly.
  - Near the ground, the lift increment of a wing with camber is smaller, because
    the lower speed under the images now lowers the lift of the camber too. It
    agrees with a lattice with a turned normal. An unswept wing without camber
    keeps its increment. With section polars of the ground height, the section of
    a strip in the coupling has the velocity of the image along the chord too, so
    the coupling still counts the 2D ground effect once.
  - `alpha_eff` belongs to the new relation: `alpha_eff - alpha_L0 = 2 G / (a0 c |U_s|)`,
    with the onset `U_s` (without the induced velocity) in the section plane.
    Before, it used the speed of the whole onset. The coupling reads the polar at
    this angle, and its correction turns `U_s`. `alpha_i` uses the chord axis of the
    relation. The two speeds differ when the onset has a part along the bound
    vortex: in sideslip, with a yaw rate, on strips with dihedral, and on swept
    strips with incidence or twist. In these cases `alpha_eff`, `alpha_i`, the
    profile drag, the section moment, the hinge moment of a control in section mode
    and the stall warning change. In sideslip up to 20 deg, the stall warning now
    comes at the angle of attack of the nonlinear lifting line, within 0.25 deg, and
    the profile drag in attached flow is within 0.5 % of it (check `section_angle`
    of the script). The strip `Cl` stays on the speed of the whole onset, and so
    does the dynamic pressure of the hinge moment in section mode.
  - Past the maximum lift, the coupling can find another solution than before.
- The nonlinear lifting line on the GPU projects the influence matrix in another
  order. Its results on the GPU change at round-off. Its results on the CPU do not
  change.
- The Newton solve of the nonlinear lifting line needs less host memory on the
  default path. The estimate is 6 dense matrices (48 bytes per unknown squared,
  before: 88).
- The automatic spanwise spacing makes no narrow strips at the root or the tip
  of a surface that meets another surface there, and it gives all surfaces at
  one joint the same strip width. Before, a tip kept its narrow strips where
  another surface started, and the step of the strip width gave wrong loads
  that did not converge: with the default settings a rectangular wing in three
  parts had about 4 % less lift and 20 % less induced drag than the same wing
  as one surface. The results of the vortex lattice and of the numerical
  lifting lines change for wings in parts, wings with winglets, T-tails, fins
  on a tail and other joined surfaces with the automatic spacing. A surface
  with an explicit spacing, a single surface and surfaces that do not meet
  keep their results bit for bit. Node displacements that were made for the
  old strips of a joined surface no longer fit the mesh: make them again with
  `undeformed_nodes`. The planform gradients include the motion of the strips
  with the spans of the neighbours. The 3D panel method does not change.
- All strips at a joint of two surfaces have the vortex core of the narrowest
  strip there. Before, each strip had the core of its own width. With strips of
  different width the two trailing legs at the joint then did not cancel. The
  lift was too low and the induced drag was wrong, also with more strips. The new
  core applies to the near field and to the Trefftz plane of the vortex lattice
  and of the numerical lifting lines, on the CPU and on the GPU, and to the
  viscous coupling, the unsteady solvers and the gradients. The error of the
  loads now falls with the strip width. The results change for joints with
  strips of different width: an explicit spacing, very different strip counts,
  or a strip edge that moved to a section or to a control limit. A single
  surface, strips with widths equal to 1 % at a joint, and surfaces that do not
  meet keep their results bit for bit. A lattice that has no data of its joints
  (`VortexLattice.strip_joint`) finds them. The theory manual gives the reason
  and a table.
- The notes on folds are right. The near-field lift and lateral loads at a fold
  (a winglet, a fin on a tip) change by about the same step at each halving of the
  strip width, because the bound vortex has a corner there. More chordwise panels
  make the step smaller, and narrower strips do not help. The old note named the
  force on the chordwise legs, which is zero at a fold. The note of the lifting
  line no longer says that the induced drag does not converge at a winglet: it
  converges to one value for all spacings. The mesh warning about the strip widths
  at a joint names the side force, the roll and the yaw.
- The linear and nonlinear lifting lines rate their height derivative of `Cm`,
  their height centre `x_h` and their Irodov margin UNRELIABLE at every height,
  with and without a tail and under the viscous coupling. These solvers keep the
  lift of each section at its quarter chord, so the aft shift of the lift near
  the ground is missing. The margin of a flat, unswept wing alone is zero or a
  very small number, where the vortex lattice gives a negative margin, so the
  result was on the unsafe side without a note above h_min/c 2. The note is in
  the results of `height_derivatives`, `derivative_matrix`,
  `compute_stability_derivatives`, `input_error_bars` and `gradients`, below the
  printed tables of the derivative matrix (`as_table()`) and of the error bars
  (`summary()`), in the plot of the pitch stability and in the agent tools;
  `gradient_vjp` gives a `RuntimeWarning`. In `ventorum_ground_effect`, each
  Irodov row of a lifting line has `trust_rating` `"UNRELIABLE"` and
  `trust_score` 0. No coefficient, margin or rating of CL and CDi changes, and
  the vortex-lattice results do not change.
- The trust score lowers the rating of a thick main wing near the ground at low
  lift. The rule applies to the vortex lattice and to the 3D panel method:
  steady solves, sweeps, batches, GPU solves, unsteady runs and the viscous
  coupling. The rating of the vortex lattice is at most MODERATE below
  h_min/c_max 0.45 and at most LOW below 0.3. The rating of the 3D panel
  method, also with a viscous coupling, is at most MODERATE below 0.7 and
  UNRELIABLE below 0.3. The mean thickness ratio must be 0.06 or more. The
  lift coefficient must be below a limit that depends on the height, the
  thickness, the aspect ratio and the sweep. The new factor is
  `thick_wing_ground`. A note says that the lattice gives too much lift, or
  that the panel method gives too little, and advises to take the lift between
  the two results (Kjelgaard and Paulson, NASA TM-80199, 1981; Paulson and
  Kjelgaard, NASA TP-2068, 1982). Section polars at the strip height on the
  main wing stop the rule. Loads do not change.
- The ground-proximity warning of the 3D panel method says that the viscous
  coupling adds 2D viscous effects at the strip height, with section polars at
  that height (V1) or with strip boundary layers (V2). Before, it said that the
  method does not model viscous flow in the gap. Three-dimensional viscous flow
  in the gap stays outside the model.
- Two-solution check of a closed sharp trailing edge in the 2D viscous
  solver: the check tries start angles from 1 to 4 deg below the angle, and
  it compares float32 solves with a larger limit. A check that stops before
  its last route says so in the reason of the angle and in
  `details["two_solution_check"]`. The work estimate counts the check. Flags
  can appear at more angles. The loads of `solve_viscous` do not change.
- The agent airfoil tool solves a closed sharp trailing edge at the
  tolerance 1e-6, so that the check runs there. It gives the solution with
  the higher lift of a flagged pair and names both in its warnings. With
  `hysteresis=true` it keeps the first pass. The rule is provisional.
- Below h/c 0.3 (before: only below h/c 0.1), the ground-proximity warning of
  the vortex lattice says what a real thick section does there. At low lift
  it gains less lift than the sheet of the lattice, or loses lift (Paulson
  and Kjelgaard, NASA TP-2068, 1982). The viscous coupling with section polars at
  the strip height gets its own text: the polars include 2D thickness and
  viscous effects, and the three-dimensional viscous flow in the gap is not
  modelled. Loads, trust scores and ratings do not change.
- The viscous coupling of the lifting line (`solve_viscous(..., model="llt")`)
  with section polars at the ground height counts the 2D ground effect once.
  Before, the image of the bound vortex gave this effect in the wing model,
  and the polar gave it again. The section relation of a strip with such a
  polar now holds the bound vortex and its image, as in the vortex-lattice
  coupling. The results change near the ground for polar tables with a height
  axis and for sources with ground support. Example with an ideal flat-plate
  polar (AR 8, 4 deg, h_min/c 1): the lift increment is 10.28 % of the
  free-air CL (before: 13.97 %), and the inviscid lifting line gives 10.46 %.
  The gradient with respect to the height (`coupling="v1"`) uses the same
  relation. Free-air polars, free-air conditions and the vortex-lattice
  coupling give the same results, to the last bit.
- V1 viscous coupling (one-variable and fixed-lift modes of the vortex
  lattice, the lifting line and the 3D panel solver): a final state with an
  angle correction of 90 deg or more on a strip is now reported as not
  converged. Before, a solve could close the strip equations with such a turn,
  mainly with polar reads outside the table, and the result had
  `converged=True`. A strip needs a correction of about its own incidence to
  lose all its lift, so the turn is not physical. The change applies to
  post-stall states and to a wing with more than one half of its span outside
  the table. The note gives the largest correction and the number of strips.
  The result follows the rule of each solve that did not converge: the trust
  penalty, no branch search, no start for the next angle of a sweep or of a
  hysteresis pass, and no gradient. A solution of the branch search above the
  limit is no longer a branch, so `non_unique`, `branches` and the trust of a
  post-stall result can change. The iteration does not change: the loads of
  one condition stay the same, and a state below 90 deg on all strips is
  bit-identical. In a sweep, the angle after a refused state starts from the
  last converged state, so its result can change.
  An attached wing whose tip strips read outside a table that is too short
  keeps its result and `converged=True`. The trust score now rates it
  UNRELIABLE (new factor `short_polar_table`). A new note names these strips,
  says that the induced drag and the total drag are not usable, and says to
  extend the table past the zero-lift angle.
- V1 viscous coupling of the 3D panel solver: a result whose estimated lift
  error is above 5 % because strips are outside their polar table is now rated
  UNRELIABLE. Such a strip holds the end lift of the table. The solve converges,
  also with small corrections, and the rating was LOW or MODERATE. The coupling
  now estimates the lift with a longer table: it continues the lift curve of each
  held strip with the end slope of the table and makes one Newton step. When the
  estimated error is above 5 % of the lift and above 0.015 in `CL`, the result gets
  the factor `short_polar_table` and a note with the estimated lift coefficient and
  the advice to extend the table. The angle of the correction does not show the
  error, so the rule does not use it. `validation/v1_panel_short_table.py` compares
  both with the error. The loads and `converged` do not change. The rule does not
  see a stall past the end of the table, and it does not check the drag, the side
  force and the moments. The note on the coverage of the section polars (all V1
  couplings) now says so for each result with strips outside their table.
- The V1 viscous coupling of the vortex lattice and of the lifting line has the
  same rule for the lift, also with the two-variable mode, with polars that have a
  circulation lift, and on the GPU. Before, a table that did not contain the angles
  of the strips could give a wrong lift with the rating MODERATE. For example, a wing
  of aspect ratio 8 at 10 deg with a table to 6 deg had 23 % too little lift. The
  rating is now UNRELIABLE, and a note gives the estimated lift coefficient. The
  loads and `converged` do not change. A time history with section polars does not
  have this rule.
- The two-variable mode of the V1 coupling (`decambering="two_variable"`) has
  the same limit. A final state with a turn of 90 deg or more on a strip is
  reported as not converged. The turn is the largest change of angle on the
  chord: the absolute `delta` plus one half of the absolute `delta2`. Before,
  such a state had a note only and `converged=True`. The exception for a polar
  table that is too short, its note and its UNRELIABLE rating also apply. The
  iteration does not change, and a state below 90 deg on all strips is
  bit-identical.
- `validation/run_validation.py` has the option `--panels N` for the panels per
  semi-span of all cases (default 40, as before). Each case section of the
  report now ends with the trust notes of the solver, each note once. When a
  solver refuses each angle of the sweep that finds a lift coefficient, the
  report gives the error of the solver. Before, it said "not reached (nan to
  nan)" for each solver but `panel3d`. The runner ignores a `README.md` in the
  folder, as `load_database` does.
- The 3D panel solver closes a blunt body end with a radially resolved base
  disk: rings clustered at the rim, at least 8, half the axial count by
  default. The former fan of triangles kept the stagnation pressure and gave a
  false thrust of about q times the base area. The loads of a body with a
  blunt end change; the loads of a body with pointed ends do not change.
- A 3D panel configuration of a lifting surface with a blunt body (a body
  with a flat nose or a base disk) is now refused with `InputError`. Before,
  the solver accepted it, and a wing over a blunt-base body was rated LOW.
  Attached potential flow gives no base drag and no base lift at a base and
  does not separate at the sharp rim of a flat nose, while a real flow
  separates there, and the blunt end changes the moment of the
  configuration. The refusal is an interim rule until a separation model of
  the blunt end exists. Use a pointed or rounded end, or solve the body
  alone (a blunt body alone is rated LOW or below).
- The graded body mesh penalty (`body_resolution`, see "Added") also acts
  on a 3D panel result of a wing with bodies: it enters the sum of the cap
  penalties, as the former count rule did. With the default body mesh the
  former rule gave no penalty; the graded rule gives about 0.1 (0.096 to
  0.111 for a spheroid of fineness 2 to 40). Where the cap sets the score,
  a wing + body score is therefore lower by up to this value, and a rating
  near a band limit drops one band. Example: a rectangular wing with a
  spheroid fuselage in ground effect (12 spanwise and 64 chordwise panels,
  h 1.6 m) was MODERATE 0.7319 and is MODERATE 0.6890. Where the
  calibrated error model sets the score (the same case in free air), the
  score does not change. The loads do not change.
- V2 strip coupling: one rule for the profile drag with and without body
  rates. The profile-drag force of each strip acts at its quarter chord along
  the local onset, and its moment enters `Cl`, `Cm` and `Cn`. Without rates
  this changes `Cm`, and in sideslip, with dihedral or with a fin also `Cl`,
  `Cn` and `CDp`; with rates it adds the profile-drag force and moment. The
  base drag uses the local stream of the strip. A note states that part of
  the form drag can be counted twice in the moments. The reported section
  wake follows the wake of the panel solver also with body rates.
- Trust rule of polars with two converged solutions: an UNRELIABLE flag never
  gives a higher score or narrower uncertainty bands than a lower flag on the
  same strips, also with reverse flow at the trailing edge. A blend of two
  polars keeps the flagged intervals of its inputs and does not widen them.
- The machine profile has schema 5; profiles of schema 2, 3 and 4 still
  load. The tuner times the GPU kernel backends separately for float32 and
  float64 and stores one choice per precision in
  `settings.gpu.kernels.<precision>`. It does the same for the GPU kernels
  of the adjoint gradients (VJP) in
  `settings.grad_vjp.<size class>.gpu.<precision>`. One name of an older
  profile applies to both precisions (`tenuon` to float64 only).
- Every float64 case of the GPU Tenuon parity check has the tolerance 1e-12
  (it was 1e-11), and the check covers every Tenuon operator of the GPU
  paths, also the float32 output of every matrix of the 3D panel path
  (tolerance 2e-7). The GPU check suite has version 2, so a GPU parity record
  of version 1 is stale.
- Without an active machine profile, the CPU and GPU Tenuon parity records
  are stored in `tenuon_parity.json` in the Ventorum configuration folder
  instead of memory only or a new minimal machine profile. A missing
  configuration folder is created for this file only (never a machine
  profile); a folder that cannot be created or refuses new files gives one
  warning and keeps the record in memory. A failed check is
  saved and reused until `ventorum-tune` runs again or the file is deleted;
  the tuner always measures again and replaces the record. A tuner run that
  saves the profile also removes the file entries that it measured again,
  so an older file record does not apply again when the profile is ignored
  or deleted. Results do not change.
- Every CPU and GPU Tenuon parity record (in the machine profile and in
  `tenuon_parity.json`) now holds the Ventorum version and the version
  number of its parity check suite (`CHECK_SUITE_VERSION` in
  `ventorum.utils.tenuon_parity` and in `ventorum.gpu.tenuon_parity`; it is
  raised when a check changes). A Ventorum update or a changed check suite
  makes saved ok and failed records stale, and records without these keys
  (from an older Ventorum) are stale too: the next Tenuon selection runs
  the parity check again, and a tuned `tenuon` entry needs a new
  `ventorum-tune` run or one manual Tenuon selection that passes the check.
  Results do not change.
- With `VENTORUM_DISABLE_AUTOTUNE=1`, a manual GPU Tenuon selection no
  longer reads the GPU parity record of an existing machine profile file.
  As for the CPU record and as the environment variable page says, the
  profile is ignored: the GPU record comes from and goes to
  `tenuon_parity.json`. The first GPU selection with autotuning disabled
  thus runs the GPU parity check once (about 10 s) when the file has no
  matching record.
- The last Tenuon parity check of a process decides in that process, for the
  CPU and for the GPU kernels. Before, a matching record of the machine
  profile came before a newer record in memory: when the profile could not
  be written, a failed new check did not stop Tenuon, and a passed one did
  not clear a failed record. A write of one record no longer loses a newer
  record of the other backend.
- `ventorum.gpu.check_tenuon_parity(families=...)` with some families only
  no longer replaces a complete parity record when it passes. Before, the
  incomplete record counted as failed and refused Tenuon. A partial check
  that fails is recorded and stops Tenuon.
- The GPU Tenuon parity check runs on the GPU of the lattice pipelines
  (`cuda:0`), and its record names this GPU, also when another CUDA device is
  current in PyTorch. Before, it ran on the current device. A check on
  another device (`device="cuda:1"`) gives a report and no record. The
  report has the new key `device`.
- The Tenuon parity records also hold the date of the check (UTC, key
  `date`). A refusal from a saved failed record now gives this date, says
  that no new check ran, names the place of the record (the file, the
  machine profile or the memory of the process) and tells how to check
  again.
- The matrix caches of the 2D panel solver and of the viscous coupling now
  use the kernel backend that computed an entry as a key. Before, a solve
  with the default kernels after a Tenuon solve of the same section in the
  same process could take the Tenuon matrix. It now gives the default
  numbers bit for bit, and a repeated Tenuon solve gives the numbers of a
  new Tenuon computation. Default results without a Tenuon selection in the
  process do not change.
- With the CPU Tenuon kernels selected, a viscous 2D solve in ground effect
  changes at round-off: the coupling now assembles its matrix with the
  Tenuon kernels. Before, it took from the cache the matrix that the
  zero-lift probe had assembled with the default kernels.
- The 2D coupled Newton solve in float32 (the PyTorch batch on the CPU
  or on CUDA, and a float32 caller of `newton_solve`) now stops at a
  tolerance floor: its tolerance is at least `FLOAT32_TOL_FLOOR` (2e-6,
  above the measured converged float32 residual of the test workloads),
  and the result reason states the floor when it applies. A smaller
  requested tolerance made the convergence of a float32 case depend on
  the host CPU arithmetic. More float32 cases converge (62 workload
  cases: 45 instead of 33 on the CPU and 47 instead of 40 on CUDA, none
  lost), and the loads of cases that converged before change by at most
  3e-7 in Cl. Float64 results do not change.
- The memory warning of a solve uses the dense work space that the solver
  really builds, on the unknown count after the symmetry fold: about 2,
  4, 11 and 4 float64 n-by-n matrices for `vlm`, `linear`, `nonlinear`
  and `panel3d`, and 7 per case for the linear batch path (see the user
  guide, "Work space of one solve"). The
  early check before the lattice exists uses the smallest work space that
  the geometry allows, so a symmetric case no longer gets a warning at
  half the memory it needs, and the nonlinear solver gets its warning
  before its real peak. A nonlinear sweep builds its velocity tensors in
  chunks under the batch cap: at 256 angles of 1000 strips the peak falls
  from about 6 GB to about 0.5 GB. Results do not change.
- The 3D panel time march gives the expected error of Cm_alpha_dot at the
  chordwise panel count in use (from a chord refinement study: about 30 %
  at 8 panels, 10 % at 24, below 3 % from 48) instead of a qualitative
  note, below 48 chordwise panels. Loads and trust scores do not change.
- The GPU path of the lattice and lifting-line solvers compares its memory
  estimate with the free device memory before it allocates. When the memory
  is too short, the path releases the cached GPU data and tries once more.
  Then the CPU solves the case with one warning, and the dispatch record
  gives the reason. A case that cannot fit also without the cached data goes
  to the CPU at once. A forced GPU follows the same rule. Before, only an
  out-of-memory error of the GPU started this fallback. The results are
  those of a CPU solve.
- The device memory estimate of the GPU lattice solvers (the lifting lines
  and the vortex lattice) comes from measured device peaks with a margin of
  5 % (`validation/gpu_memory_peaks.py`). It has a value for each solver,
  precision, kernel backend and kind of solve. It counts the data that stay
  on the GPU between two solves, the section polar tables, and each case
  that a batch holds together. For the vortex lattice it also counts the
  velocities at the load points. A vortex lattice that does not fit now goes
  to the CPU before the GPU allocates; before, the GPU ran out of memory
  twice first. The estimates of the CPU solves do not change.
- A GPU sweep or batch of a lattice solver that does not fit in the free
  device memory runs on the GPU in parts, each with as many cases as fit. A
  nonlinear sweep starts each part from the last case of the part before it.
  A part that runs out of memory twice is halved. Before, the CPU solved the
  whole batch; now it does so only when one case alone does not fit. The
  dispatch reason gives the number of parts. A batch that fits is not
  divided, so its results do not change.
- The tuner adds the one-time PyTorch import to the time of the PyTorch LU
  of the 3D panel solver when the import has no other use: on a machine
  without a GPU driver and in a `--no-gpu` run. It measures the import in a
  new process and records it in the profile. PyTorch then wins only when it
  saves more time than its import costs.
- A case that needs more memory than the machine has is no longer refused.
  The dense-matrix and Fourier set-up guards, the relaxed-wake array check
  and the new one-case check of the lattice and lifting-line sweeps give a
  `RuntimeWarning` with the memory estimate and the limit, and the solve
  continues (it can be slow because memory is short). If the allocation
  itself fails, the `MemoryError` names the estimate and the memory.
- The default far-field ratio of the 3D panel solver is 6 (it was 5). On
  the 72-case accuracy set (AR 4, 8, 16; NACA 0012 and 2412; free air and
  h/c 0.2, 0.1; 20 to 160 spanwise panels) the largest difference against
  exact integration is 0.03 % in CL and CDi and 0.09 % in Cm (ratio 5:
  0.07 % and 0.27 %). The assembly takes 1.04 to 1.14 times as long. The
  trust notes state the measured agreement. `far_ratio` stays a public
  setting, and `far_ratio=inf` gives exact integration.
- The experimental relaxed wake of the lattice solvers now reports `converged=False`, with a warning, when the peak face leakage is above 25 % of the flight speed (`FACE_LEAKAGE_LIMIT`). The wake geometry and loads do not change. The study numbers in the relaxed-wake documentation now come from `validation/document_numbers.py`, and the documentation states the low-clearance limit.
- The separation trust penalty of the experimental strip boundary-layer coupling applies only to separation that does not reattach before the trailing edge; closed laminar bubbles give a note.
- Define `__all__` on `ventorum`, `ventorum.solvers` and `ventorum.agent` and export the documented top-level names; keep generated Cython C sources in source distributions while omitting them from binary wheels; document the CPU-only PyTorch wheel installation route.
- Tests for the moment of thin cambered wings in the 3D panel method, and the envelope numbers of the 3D panel theory page generated by the document number script.
- The vortex lattice and both numerical lifting lines add the load of each
  slender body in the field of the lifting surfaces. Before, a body had the
  moment of the isolated body only, without the upwash ahead of the wing,
  the downwash behind it and the pressure field of the wing. The model has
  two terms (added-mass momentum and buoyancy) and no fitted constant; the
  covered part of a wing goes around the body on its skin
  (`docs/theory/bodies.md`). A surface that crosses a body changes only
  `Cm`: the lift, the side force, the drag, the span loads, the circulation
  and the lateral moments keep every bit. A surface that clears a body, such
  as a T-tail, also gives the body a force along the lift direction, so `CL`
  changes too. This is also true if the surface is on a fin or a pylon that
  passes through the body.
  The neutral point, the trim, the ground sweeps and all derivatives of `Cm`
  of an aircraft with bodies change. The load is always on and has no
  setting. `details["body_induced_loads"]` has one record per body, and the
  agent tools give it as `body_induced_loads`; `body_loads` keeps its
  content. Single, sweep and batch solves, the GPU path, ground effect (with
  the images of all vortices) and the gradients with the flight inputs
  include the load. The gradients with the surface nodes refuse `Cm`, also
  `CL` if a surface clears a body, and also `Cl` in wind axes with sideslip;
  the other outputs keep their node gradients. New trust notes give the
  range of the comparison with a panel model
  (`validation/body_field.py`); the score does not change. Aircraft without
  bodies, bodies alone and the 3D panel solver keep their results.
- The isolated loads of a slender body in the lattice solvers and in
  `isolated_loads` use the finite-length factor `k2 - k1` at the fineness of
  the body for every profile. Before, only `profile="spheroid"` had this
  factor, and the linear profile used the slender limit (factor one). The
  moment of a closed body with the linear profile is multiplied by the
  factor: 0.778 at fineness 4, 0.872 at 6, 0.915 at 8 and 0.940 at 10. The
  3D panel method confirms the factor for closed round bodies that are not
  spheroids (table in `docs/theory/bodies.md`). The GPU path and the
  gradients follow. Closed bodies with `profile="spheroid"`, the body wash,
  the ground image terms and the 3D panel solver do not change.
- The isolated force of a slender body with an open end, or with
  `separation_x`, has no finite-length factor: it is the slender-body force
  of the section at this station. The factor `k2 - k1` acts on the moment
  about the middle of the body, and the moment of the force goes to the
  reference point. This changes the moment of each body with an open end or
  a separation station, and the force of `profile="spheroid"` with
  `separation_x`. Single, sweep and batch solves, the GPU path, body rates,
  ground effect and the gradients use this rule. A closed body without
  `separation_x` keeps every digit, and the load of a body in the field of
  the lifting surfaces keeps its factors.
- A tail plane, a canard or a wing with an end of a slender body inside its
  chord gives the body a part of the force of the model in the lattice
  solvers: the part of the chord outside the body, times the force minus the
  lift of the covered strips. The factor of the couple decreases to one in
  the same way. Before, the body got no force until the surface was
  completely clear, so the slope of `Cm` had a step of up to 0.5 per rad
  when a surface left the body. The step of the lift of a tail plane that
  starts to receive the body wash there stays. A surface that passes through
  the body with its complete chord keeps every digit.
- Vertical surfaces that pass through a slender body beside its axis, such
  as twin fins or canted fins with their roots in the body, give the body a
  force in the lattice solvers. Before, the body got a couple only, as from a
  wing, although the strips of the fins do not carry the lift of the body
  between them. The body now gets the force and the moment of the two-term
  model minus those of the covered strips. `CL`, `Cm` and their derivatives
  change for these aircraft, on the CPU, on the GPU and in the gradients, and
  the node gradients of `CL` are refused, as with a surface that clears the
  body. A trust note names each fin beside the axis. Wings, V-tails with
  their root on the body axis and fins in the plane of the axis keep every
  digit.
- A slender body with a first station that has a size has a solid front
  face. There is no transverse momentum ahead of it. Before, both body loads
  of the lattice solvers (`isolated_loads` and the load in the field of the
  lifting surfaces) took this station as an open end and subtracted its
  momentum, so the lift was too small. The lift of the body alone now
  depends on its end only, and a closed body with a blunt nose has no lift.
  A boundary solution confirms it for three front faces
  (`validation/open_end.py`, table in `docs/theory/bodies.md`). The CPU, the
  GPU path and the gradients use this rule. A trust note names a blunt nose.
  Bodies with a pointed nose keep every digit.
- The isolated moment of a slender body with elliptic sections uses the
  exact factors of the ellipsoid with the length, the largest width and the
  largest height of the body, in pitch and in yaw. The load in the field of
  the lifting surfaces already used this ellipsoid. Before, both moments had
  the factor of the round body with the same section area. A round body
  keeps every digit. The square of the local width still sets the moment in
  pitch, and the square of the local height the moment in yaw. A table in
  `docs/theory/bodies.md` compares the factors with the 3D panel method.
- Hinge moments of controls on surfaces clear of a slender body, such as a T-tail elevator, include the body wash, as the solve does.
- The document number check builds the yaw span table from one panel setup per mesh, and the README benchmark uses quarter-chord points in its classical lifting-line cases, as the verification does.
- The 2D viscous Newton iteration reuses evaluated closure terms and needs about half the Python calls per polar, with bit-identical results.
- The experimental strip boundary-layer coupling recovers more swept strips that fail on the base path; cases that converged before keep their results, and the sweep refusal threshold stays.
- Limit the trust score in sideslip (at most 0.80 above 5 deg and at most 0.60 above 10 deg, with an uncalibrated-loads warning above 20 deg) and report static stability conditions at trim in ground-effect analysis summaries.
- Refuse nonzero `LiftingSurface.node_displacements` (including small trailing-edge displacements) with a clear `InputError` across 3D panel entry points and agent tools, while keeping all-zero displacements bit-identical to `None` across solvers and automatic mesh fitting.
- The opt-in Sheng-Galbraith-Coton deep dynamic stall model lags the separation point with T_f before stall onset, and the agent time-march and free-flight tools accept the model with strict keys, units and work-budget accounting.
- The post-stall restart of the lifting-line alpha correction breaks ties in a fixed order and uses a small round-off margin for its acceptance decisions, so other platforms or libraries do not flip which restart root it accepts. Results on the reference machine do not change.
- Move the shared VLM wake-node core rule into `_trefftz_core_data` with the shared panel node tolerance, drop stale GPU and Trefftz caches on replaced lattices, and make slender-body VLM induced drag independent of cache state.
- The VLM Trefftz operator uses one core radius per physical wake node, set by the shortest adjacent strip, so opposite trailing vortices of equal circulation cancel on unequal strips. Induced drag and span efficiency change on cosine spacing (the cosine span efficiency no longer drifts with refinement); meshes whose strips all have equal width keep their results. Eleven verification rows change by 1e-5 to 1e-4.
- The viscous alpha correction of the lifting line now restarts a failed post-stall solve. It tries trajectory-line start values first, then the stalled-section tags of Wu, Gopalarathnam and Kim, and accepts only roots without saw-tooth circulation or isolated strip spikes. A short continuation from the neighbouring angle reports branch changes. Roots that converged before do not change.
- The agent and MCP work estimate of the unsteady panel march counts the
  per-step work of the pressure Kutta condition (Newton iterations, singular
  value check, strip sensitivities, edge updates and a dense bound on the
  surface gradient), so a pressure run is refused before assembly when it
  exceeds the budget. Morino estimates do not change.
- The viscous 3D panel coupling inherits the closed-edge closure of the 2D
  solver through its fine section lift reference: with a fixed polar, panel
  V1 results of sharp-edged sections change by up to about 1 %. An AR 40
  check of the section reference under mesh bisection guards this path.
- The numerical lifting lines (linear, nonlinear, viscous coupling, CPU and
  GPU, gradients) use Weissinger section points (three-quarter chord) on all
  surfaces by default: the two-dimensional section velocity is removed once
  and the loads stay on the physical bound line. Swept wings now converge
  with the strip count and agree with the vortex lattice; straight wings
  move toward the vortex lattice. The new option `section_point` of
  `LLTSettings` selects "weissinger" (default), "quarter_chord" (the
  classical Phillips and Snyder line, for elliptic-wing and Glauert checks)
  or "auto" (Weissinger only above 1 deg of quarter-chord sweep). All
  lifting-line results change; the verification report is regenerated (V4,
  V5 and the lifting-line rows of later cases). Up to 45 deg of sweep the
  trust limit becomes a note, and the error model does not apply its sweep
  factor to Weissinger surfaces until a recalibration. `LLTSettings` is
  available as `ventorum.LLTSettings`. The agent and MCP tools take the
  rule as `settings.section_point` with solver "linear" or "nonlinear" and
  echo it in `settings_used.section_point`. The mesh-convergence diagnosis
  of a swept wing now names only the quarter-chord line.
- The numerical lifting lines (linear, nonlinear, their GPU batches and the
  viscous lifting-line coupling) rate a wing LOW or worse when one
  quarter-chord segment of the main surface has more than 1 deg of sweep
  (`ventorum.core.trust.LLT_MESH_SWEEP_DEG`). The warning says that the
  method is not mesh convergent with sweep and names the vortex lattice.
  Before, a slightly swept wing could be rated MODERATE although the loads
  drift with the strip count. Dihedral and tail folds do not change the
  rating. A direct call of `evaluate_aerodynamic_trust` with `surfaces`
  takes this sweep from the quarter chord of the main surface.
- Results carry a separate drag rating (`trust.drag_rating`) for CDi,
  CD_total, L/D and other drag-derived outputs. When the trailing-edge gap
  or the ground clearance is at most 0.10 chord, the drag rating is
  UNRELIABLE and the CDi and L/D bands widen; lift and moment ratings and
  all coefficients do not change by this rule. The trailing-edge clearance
  warning (0.15 local chord) now applies to the 3D panel and viscous
  coupling paths too, with the actual skin and wake trace, and appears in
  the agent tools, MCP and JSON output. The warning now includes the limit
  (0.15 or less, before: less than 0.15). The vortex lattice ratio now
  divides the height of each trailing-edge end of a strip by the chord at
  that end (before: the smaller end height divided by the strip mean
  chord). Near 0.15 on tapered and anhedral wings, the warning can thus
  appear or disappear. The unsteady results also report `drag_rating`.
- The viscous coupling (VLM, lifting line and 3D panel) extends a section polar
  that Ventorum built (Ventorum-2D polar sources and live polar tables) to the
  angles each strip needs, with the same section settings, and keeps only
  validated points. Tips that unload below the original table no longer read
  held end values. The result lists the new knots in
  `details["polar_extended"]` and has a note. For a fixed user table the
  result reports the span and lift fractions held at table limits or inside
  failed intervals. A held end value keeps the full trust range penalty; reads
  inside failed intervals alone get a penalty that scales with their fraction.
  A copy of a live table keeps its source link; a pickled or saved table is
  fixed. Interior-only solutions are unchanged.
- The 3D panel mesh fits each section side with a monotone cubic Hermite curve through the input points (square-root coordinate near the nose, split at corners and slope breaks) instead of straight segments, so a sparsely sampled section no longer gives a flat, badly shaped nose. On a 45 deg swept AR 5 NACA 0012 wing at 10 deg the first lower root Cp with a 25-point section was -11.0 and is now 0.54, the value of the analytic section; 21, 25 and 161 input points give the same loads to about 1e-5. Panel results of curved sections change between input knots; the changed stored values are listed in the tests.
- The swept-leading-edge note of the 3D panel method appears only when, on a symmetric surface, the leading edge moves aft by more than 5 root nose radii across half of the root strip (for example wide uniform root strips). Wide root strips can give a false suction peak on the first root nose panels. A side of a section with a reversal of x keeps the polygon, and the other side keeps its fit. A small smooth turn near an inflection is no longer a corner.
- Smooth the spanwise station shifts at chordwise vortex-lattice controls.
  Use the area mean of the sealed join for the control point and its normal.
  This reduces changes in lift and hinge moment between nearby strip counts.
  The control adjoint uses the same weights. If a control cuts a strip,
  hinge loads and their normalization use the covered width when the grid
  resolves the hinge. Regenerate node displacements for the new stations.

- Performance: reuse displaced-tail scalar quadrature across harmonic motions and identical
  filaments. Keep the numpy reference, add a parallel Numba kernel, and reuse the CUDA
  complex128 integrals. On the measured 512-ring wing and tail case with four frequencies,
  the CPU speed-up is 2.38x to 4.84x; the GPU speed-up is 1.20x to 1.58x.
  These ranges cover free air and ground effect, with and without an elevator.
- Performance: solve direct pure pitch-rate responses as an extra harmonic right-hand side.
  Reuse the wake-load matrices. On the same loaded ground-effect cases, this gives a further
  CPU speed-up of 1.71x to 1.76x and GPU speed-up of 1.75x to 1.82x.
- Performance: merge coincident harmonic load evaluation points when all targets share one
  core group. Keep the original force, moment and strip-load weights. On a 512-ring single
  wing in free air and ground effect, the CPU speed-up is 1.29x to 1.31x; the GPU speed-up
  is 1.25x to 1.27x. All three changes retain results to round-off.
- Performance: Ventorum-2D viscous polars (`solve_viscous`, `solve_viscous_batch`) compute the
  boundary-layer equations, their exact Jacobians and the marches of the first estimate in compiled
  (Numba) kernels with the order of operations of the numpy code, which stays the reference path.
  The edge-velocity system is solved in its rank-2 form (Woodbury formula), the Newton matrix with
  the LU factorization of torch on the CPU, and unchanged matrices are reused (free-air inviscid
  matrix, coupling matrices, equation lists, Jacobian memory). The CPU batch in float64 runs on
  numpy arrays; on a GPU and in float32 the equations run on the host and only the nonzero Jacobian
  entries go to the device. The polars agree with the former code to round-off, with the same
  convergence flags and Newton iteration counts. In float32 the equations are evaluated in float64
  from the float32 state; at the default tolerance 1e-6 only part of the angles converge (the
  tolerance is near the float32 round-off of the residual), and the converged angles agree with
  float64. Use float64 for a full polar.
- Performance: the float32 GPU kernels (vortex rings, steady wake and the fixed part of the
  horseshoe lattice) compute the collinearity-sensitive cross product `(b - a) x (P - a)` of a
  segment as a compensated float32 product of the float32 pairs (error-free transformations
  TwoSum and TwoProduct with FMA; Dekker 1971; Ogita, Rump and Oishi 2005), and not in float64.
  The ring steady-wake rays use compensated float32 products for `d x r` and `d . r`. Points
  on segment lines keep the accuracy of the guard. The float64 kernels do not change.
- Performance: fuse CPU ring velocity evaluation with circulation weighting in
  the time march. Numba returns the summed velocity without a per-ring tensor.
- Performance: the GPU time march sums the circulation-weighted ring velocities of the wake and the
  bound rings in fused Warp kernels (float64 and float32). One launch covers all active wake rows and
  all points, so the march makes no per-ring velocity tensor and has much less host overhead per step.
  The wake normal velocity of the right-hand side is the normal component of the same fused sum, so
  the march also makes no wake normal influence matrix.
- Performance: the time-domain march reuses tiled wake core radii and their packed
  squares across wake calls and ground images. CPU histories stay bit-identical.
- Performance: batch chordwise flap rotations, hinge mean-line evaluations and leg-force fold checks
  in the lattice build. Lattice arrays and warning text stay bit-identical.
- Performance: the join search of the vortex-lattice leg-force rules tests all candidate leg pairs at once
  (NumPy) instead of one pair at a time in Python. The rules are bit-identical. This step took most of the
  lattice build time of aircraft with controls, and so of control and derivative sweeps.
- Performance: the derivative matrix reuses one base solve for the derivative groups
  of the lifting-line solvers.
- CI also runs the two airfoil examples. The wheel test checks that both compiled kernel modules have OpenMP and
  runs one vortex-lattice solve with the installed wheel.

### Fixed

- The trust score takes the stall of a tabulated section polar at its first
  real lift peak from zero lift, not at the largest lift of the table. A table
  of wide angles can reach a larger lift in the deep stall, for example near
  45 deg for a thin section at a low Reynolds number. Strips past the stall
  then counted as attached, and a stalled wing could get the rating HIGH. A
  peak is real when the lift falls below it by at least 0.5 %, does not rise
  above it again within 2 deg and is at least 25 % of the largest lift of its
  side. Both stall sides use the rule. A table over +-180 deg whose lobe of
  reverse flow is as large as its lobe at 45 deg counted every strip as
  stalled; it does not now. A table whose largest lift is its first real peak
  keeps its ratings. The loads do not change.
- The hinge moment of a lifting line near the ground with a section polar of a
  ground height takes its section angle from the polar without its image, as the
  lift does. Before, it took the slope of the ground polar, and near the ground
  the change of the hinge moment was much smaller than that of the vortex
  lattice (theory manual, Control surfaces, Section mode).
- The one-variable viscous coupling of the vortex lattice with more than one
  chordwise panel counted the 2D ground moment of a section polar of a ground
  height twice, on strips without a mean line: once from the polar and once from
  its own images. It now takes the ground part out of the polar couple (theory
  manual, Viscous alpha correction, Section moment near the ground). Gradients
  of the coupling follow it. A ground polar with only zeros as Cm counts as a
  section without moment; the result now has a note about it.
- The vortex-lattice coupling with strips past the stall converges in many
  cases that did not. Past the lift maximum the strip equations have many
  roots, and the line search of the Newton iteration can stop at a point that
  is not one of them. A failed solve now restarts from the corrections of the
  neighbour condition of a sweep and from zero correction, with a nonmonotone
  line search, and from the stalled and attached starts. A solve with an
  asymmetric seed does not restart. For
  example, a wing of aspect ratio 8 with a flap of 10 deg on 60 % of the span
  at 8 deg and h/c 0.5 did not converge (residual 2.7e-6) and now converges to
  the same tolerance. A state that converged before keeps every digit. A
  restarted result has a note. It counts the strips past an earlier lift peak
  of their polar as past the stall, so it is LOW or UNRELIABLE when a strip
  is.
- The 3D panel coupling with strips past a short polar table finds the
  solution of many cases that did not converge, in free air and near the
  ground, also with polar tables with a height axis and with one polar of a
  ground height. Past a table end, the target lift of a strip falls slowly as
  its angle rises, and the line search of the Newton iteration stopped at the
  end although the strip equations have a solution. When a solve with such
  strips fails, the coupling now continues in the share of the section
  correction past the end of the table. A state that converged before keeps
  every digit. A continued result has a note. The note of a failed solve with
  held strips says that the strip equations can have no solution.
- The lift estimate of a short polar table in the vortex lattice and the
  lifting line near the ground. The estimate added the change of the
  circulation lift. Near the ground, the images of the bound vortices lower
  the speed along the chord when the circulation rises, so the change of the
  lift force is smaller. The estimate now computes the loads of the solver at
  the circulation after its Newton step. In the ground cases of
  `validation/v1_panel_short_table.py`, the estimate of the lift error was up
  to 7 % of CL from the error, and it is now at most 2 %. A result with a lift
  within the limit of the rule no longer gets the rating UNRELIABLE from it.
  The loads and free-air results do not change.
- The two tips of a spheroid are pointed ends at each station of the nose in
  the 3D panel method. Before, round-off in the radius at a tip could make a
  blunt end, for example with the stations 1.05, 1.55 and 2.05 m. The solver
  then refused the body at the default mesh, and it refused each wing with
  the body. With a smaller mesh the result had the warning of a blunt end and
  was at most LOW. A spheroid with its nose at x = 0 does not change.
- A swept wing with vertical winglets had a trust note for a wake that turns back
  over the wing, and at most the rating MODERATE, for one sign of the sideslip
  only. The check used the plan view, where a vertical strip has no width. It now
  uses the surface of each strip, so the two signs of the sideslip give the same
  rating. The loads do not change.
- The vortex lattice did not check for a wake that turns back over the wing
  without sideslip. A winglet below the wing with a rounded tip then had no note
  and could have the rating HIGH, but MODERATE at 0.01 deg of sideslip. The
  check now runs for each case. The loads do not change.
- The check for a wake that turns back over the wing compared only strips that
  follow each other in the lattice. At a joint of two surfaces, for example a
  wing and a winglet, the note then depended on the order of the surfaces, and a
  wing with mirrored winglets could get it for one sign of the sideslip only.
  The check now takes each pair of strips with a common end of the trailing
  edge. The loads do not change.
- The nonlinear lifting line converges on wings with round, elliptic and pointed
  tips, with far fewer false states at their tip strips. Since the
  section relation has the local chordwise speed, many of these cases did not
  converge in attached flow, and the lift could be much too low. Many others
  converged to a state with a very large section angle at a tip strip, where
  the linear lifting line gives a few degrees, and were often rated UNRELIABLE
  without need. The outer trailing leg of the last strip can pass over the
  section point of this strip and give a negative chordwise speed there. Now
  the strips where the induced velocity takes more than one half of the
  chordwise speed in the linear solution take the chordwise speed of the free
  stream, from the first solve on. When a strip without this rule is past its
  stall, the solver keeps the solution of the full relation, as before this
  change, and a note says so. A note and
  `details["onset_speed_strips"]` give the strips. States of wings with such
  strips can change: in attached flow their loads change little, and many
  ratings go from UNRELIABLE to LOW. States of other wings keep their results to
  the last bit. In sweeps past the stall, another branch of the solution can be
  found. A state of a sweep whose stalled strips are all at the ends of the
  surfaces is compared with a solve of the case alone, and takes that state
  when it has no stall, so a sweep does not keep a false state of a tip
  strip. A state with strips of this rule, or of the last solve, with a strip
  lift far from that of the linear lifting line is not a solution: it is not
  converged, with a note. In sideslip, a trailing leg also disturbs the normal
  speed at a tip strip. The rule does not remove this false state, and the
  linear lifting line has the same limit. The last solve can also move
  one strip that stops the iteration at the maximum of its lift curve, so more
  cases converge past the maximum lift on all wings. A second note marks such a
  state: the solution may not be unique. The sweeps, the batches, the low-memory
  path, the GPU solves, ground effect and the gradients have the same rule. The
  lifting-line page gives the cause and a table.
- The edges of the surfaces at a joint are on one line. The join accepts edges up to
  one strip width apart: a tailplane with an incidence on its fin, a winglet on a
  wing with washout, or rounded coordinates. Each edge stayed on its own chord line,
  so the large circulations at the joint did not cancel. This also happened with
  equal chords. With the default mesh a T-tail with a tail incidence of 0.3 deg had
  38 % too much side force, and with 0.5 deg a negative induced drag. A tailplane
  3 mm too low lost 36 % of its lift. A winglet on a wing with 0.3 deg of washout had
  a third of its induced drag. Most of these results had the rating HIGH and no note.
  Now each surface is trimmed or extended in its own plane up to one common line, and
  all wakes of the joint leave it at one point. The loads agree with closed vortex
  rings as well as those of a joint without an offset. This holds for equal and
  different chords, in all lattice solvers, the lifting lines, the gradients and on
  the GPU. **The loads change for each aircraft whose edges part at a joint.** Edges
  on one line keep every bit. A small gap between two parts of a wing is closed too:
  a gap of 10 mm at strips of 0.1 m cost 6.5 % of the lift. The slit of a deflected
  flap stays. The result gets a note when the lattice closed a gap of more than 0.5 %
  of the chord. Wings side by side, such as a biplane with a gap below one strip width,
  keep their edges.
  The join still ends at a distance of one strip width, and at most 10 % of the
  chord. The loads have a step there.
- Two surfaces with different chords at their common edge are joined: a winglet with
  a shorter root chord, a tailplane on a fin with a longer tip, a chord step in a
  wing. The join needed equal chords. Above a chord difference of about one strip
  width the surfaces were separate. The end-plate effect was lost, and the loads had
  a step there, with the rating HIGH: a wing with winglets of half of its tip chord
  lost 4 to 5 % of its lift, and the side force of a T-tail was 12 to 16 % too small.
  Now the circulation continues in the other surface on the common part, the wake of
  the shorter surface stays on the edge of the longer one, and the part ahead of it
  is a free edge. The loads agree with closed vortex rings as well as those of equal
  chords, and they are smooth from a chord ratio of 0.3 to 3. This holds for all
  lattice solvers, three or more surfaces at one joint, the ground effect, the
  viscous coupling, the unsteady solvers, the gradients and the GPU. The lifting
  lines join such surfaces too. **The loads of most aircraft with winglets or a T-tail
  change, also without a deflected control.** The loads of joints of equal chords keep
  every bit. Their derivatives with respect to the chords and to the nodes at the
  joint change, because the wakes now leave the joint at one point. The automatic
  spacing gives the strips at such a joint one width. The mean lines go to the chord
  line there. When a cambered surface is at the joint and the fold is above 30 deg,
  the rating is at most MODERATE, as for one-sided camber. A control holds its edge at
  the joint. The relaxed wake refuses these aircraft, as it does for equal chords.
  With three or more different chords at one joint the control points on narrow strips
  move away from it. The loads are less accurate there, and the result gets a note. A
  surface that goes on past the joint needs a strip edge there. A fin on a wing in one
  piece stays separate, and the result gets a note: make two surfaces of the wing that
  end at the fin.
- A control that ends at a joint of two surfaces gives the loads of the same wing
  as one surface. There were two errors. The strip of the control has a hinge node
  on its legs and the strip of the other surface had none, so the forces of these
  legs on each other did not cancel. A rectangular wing with a flap up to the
  joint had a `CL` of 0.59 in place of 0.33 at 0.5 deg of flap, and the gradient
  gave a `dCL/ddelta` of 44 per rad in place of 1.44, with the rating HIGH. The
  rule for the legs at a joint removes this error in all solvers. The deflected
  control also opened a slit between the two trailing edges. At 15 deg of flap the
  lift was up to 10 % too low and the induced drag up to 24 % too high, and more
  strips made it worse. The sealed edge of a control, a join of 0.2 chord, now
  continues across the joint, as at an edge inside one surface. Two controls with
  different hinge fractions turn the nodes at the joint about the mean fraction.
  With one clean strip between a control and the joint, each edge of the strip
  turns about the fraction of the control on its side. Each surface keeps the
  chordwise rows of its own controls. With one hinge fraction, a wing in parts
  and one surface with the same strips agree to round-off, when each control ends
  at the joint or at least 0.1 chord from it: loads, hinge moments, gradients,
  viscous coupling, march and harmonic solver. When a join ends exactly on a
  strip edge (for example strips of 25 mm on a chord of 1 m), round-off decides
  whether the next strip is in the join, and `CL` can differ by up to 0.05 %.
  With a sealed edge inside one part,
  the march and the harmonic solver differ a little. With two hinge fractions the
  chordwise rows of the two models can differ, and the loads then differ by the
  mesh error.
  The results change for each lattice with a chordwise control that ends at a
  joint of two surfaces. At zero deflection the strips of the other surface get
  the hinge row, and the lift changes by less than 0.02 %. One exception is a
  cambered section on one side of the joint and a flat section on the other. The
  two strips there divided their common leg line in different ways, and the
  near-field lift was up to 2 % off the lift of the circulation. They now use
  the same leg nodes. So `CL` changes by up to 2 %, to the lift of the
  circulation, and `CDi` stays. One control that goes on across a joint keeps its
  results.
- The vortex lattice gives the right lift where two controls with different
  hinge fractions meet on a cambered wing. Where the chord grids of two
  neighbour strips need two leg nodes on one segment, their legs stayed apart
  and pushed on each other. An undeflected NACA 2412 wing with the hinges 0.65
  and 0.75 had a `CL` of 0.87 with 6 chordwise panels in place of 0.49, rated
  HIGH. A wing in two parts with one or two clean strips between the controls
  had the same error. The rule for the legs at a joint now acts at these edges,
  in all solvers. Also, a strip without camber that shares edges with a
  cambered strip now takes the leg chain. The near-field lift at such an edge
  was up to 1 % off the lift of the circulation. A flat fin on a cambered
  tailplane now has a side force closer to a closed reference lattice. The
  change grows with the camber of the tailplane and as the strips get narrower.
  In sideslip it is up to 13 % with strips 0.023 chord wide on an NACA 4412
  tailplane. Other lattices keep every bit.
- The vortex lattice rates a near field that is far from its circulation (trust
  factor `near_field`). Where the legs of two parts come close, the near-field
  force can be many times the right one, and the result could be rated HIGH.
  One case is a cambered T-tail with thin strips at the joint. Another is two
  controls with different hinge fractions on a cambered wing. The rule reads
  each group of joined surfaces: its near field and the legs at its strip edges
  whose two sides have other bound points. So a wrong tail behind a large right
  wing is also rated. Only the trust score and its notes change.
- The vortex lattice gives the right loads for a T-tail with a deflected rudder.
  The trailing edge of the rudder left the root edge of the tailplane, and its
  trailing vortex lay on the tailplane next to the control points or on them. With
  the default mesh a rudder of 1 deg in a sideslip of 5 deg gave a `CL` of +0.045
  in place of -0.007, with the rating HIGH. A rudder of 5 deg gave a negative
  induced drag. The same happened to an elevator above a fin in sideslip, to an
  elevator between two fins (`CDi` 41 % too low at 10 deg) and to a control at a
  joint of three or more surfaces. The control now holds its edge there: the edge
  nodes go back to the other surface over 0.1 chord, and the flow condition keeps the
  full deflection. A flap that ends at a fin on the wing does the same. The loads
  agree with an independent vortex-ring lattice to about 1 % up to 15 deg and,
  for unswept tails, to 2.5 % at 20 deg. With a swept fin and tail the error at
  20 deg is 5.4 to 5.9 %, rated LOW. This holds in all solvers, for the viscous
  coupling, moving controls, the gradients and the GPU. An elevator above a fin
  without a load changes by 0.1 % at 10 deg and by 0.5 % at 20 deg. Undeflected
  controls keep their results, with one exception: two controls with different
  hinge fractions that meet at a tailplane now keep their own hinges. The forces
  change by less than 1 % there. A flap that ends at a fin on a wing in one piece
  also changes at rest, `CL` by up to 0.006 %.
- A rudder and an elevator with the same hinge fraction keep their own hinge axes
  when the tailplane has two halves. The fin tip took a mean of the two axes.
- The trust score has the penalty `joint_slit` for a deflected edge at a joint that
  nothing closes, also in the viscous coupling and for a control that moves in a
  time history. The lattice now closes the joints that it finds. A slit stays only
  where the gap between two controls with different hinge fractions is too narrow
  for a strip of its own. The theory manual gives the error of an open edge.
- The vortex lattice gives the right total load for two surfaces with a joint
  that is slightly off, for example with joint coordinates of three decimals.
  The chordwise legs of the strips at a joint are one vortex, so the forces
  between them cancel. The code took these forces with different cores and at different
  points. An offset of a fraction of a millimetre then gave a large false lift,
  with the rating HIGH and without a note. Cases of the last release: a wing in
  two parts with a dihedral of 2 deg and strips of 50 mm and 100 mm had a `CL` of
  -0.26 in place of +0.32 (the wrong sign), and +0.91 with the strips the other
  way round. With equal strips a tapered wing had up to 36 % too much lift. Two
  parts with the sections NACA 4412 and 0012 and an offset of 0.2 mm lost up to
  44 %. The two strips next to such a joint had up to 200 times their lift, also
  when the total was right. The circulation, the Trefftz-plane drag and the
  lifting lines did not have this error. The rule now also covers a flap that
  ends at a joint, the viscous coupling, the march in time, the harmonic solver,
  the GPU and the gradients. A joint without an offset, a fold and a single
  surface keep their loads bit for bit. The derivatives of the loads with respect
  to the nodes of a flat joint change, because the false force had a slope there.
- A control that goes on across the roots of two surfaces, for example a rudder on
  an upper and a lower fin, got a note about an open slit. The strips of the two
  surfaces run in opposite directions there, and the rule compared the signs of
  their angles. Now the gap of the trailing edges decides. No load changes.
- A slender body whose centre line is on or below the ground filled the host
  memory without an end when the device was "auto" (the default) or "gpu", and
  also in the agent tools. The work estimate divided the centre line into ever
  smaller parts. The solve now gives the error of a ground strike, as on the CPU.
- Two rules lower the trust rating by one band: two converged solutions, and
  reverse flow at a trailing edge with the pressure Kutta condition. Their
  step now keeps the order of the scores. Before, each LOW score became 0,
  while an UNRELIABLE score did not change, so a LOW result ended below an
  UNRELIABLE one and got the wider uncertainty bands. The step is now that of
  the body incidence rule: a score below MODERATE is multiplied by 0.40/0.65.
  The ratings do not change; the scores and the uncertainty bands of LOW and
  UNRELIABLE results with one of the two rules do.
- A rule that acts on a finished trust score never improves the result.
  Three cases were wrong:
  - After a rule of one band, a second branch from a hysteresis pass or from
    a seeded search of the viscous coupling could give a higher score and
    narrower uncertainty bands.
  - The stall, Mach number and convergence rules of a time history gave an
    ill-conditioned lattice the rating of its score, for example HIGH in
    place of UNRELIABLE.
  - Open separation of the strip layers on the 3D panels gave the drag a
    narrower band at a small ground clearance, where the drag rating is
    UNRELIABLE.
- The stall rule of a wing no longer acts on a body alone in the 3D panel
  method. The rule read 1.25 times the total lift coefficient as the load of
  a wing section. A body close to the ground with a small reference area
  could thus get a stall warning and a lower rating, and the rating changed
  with the reference area.
- The viscous coupling of the vortex lattice counts the loss of camber lift
  near the ground once. The ground images lower the speed along the chord. The
  lattice and a section polar of a ground height both hold this loss, and the
  section relation did not take it out, so the lift was too small with positive
  camber. At 4 deg with a zero-lift angle of -4 deg, the lift of a long wing
  was 1.4 % below its own ground polar at h/c 1.2 and 4.6 % below at h/c 0.3
  (now 0.14 %). At aspect ratio 8, `CL` was 0.8 % and 3.2 % below the lattice
  without polars (now less than 0.4 % above). The change applies to sections
  with camber (a zero-lift angle or a mean line) and ground polars, also in
  unsteady runs. It also applies to a deflected flap on a lattice with one
  chordwise row of panels, with or without camber: the normal of the strip holds
  the flap there, as it holds a zero-lift angle. A long flat wing with a flap of
  10 deg was then 1.9 % (h/c 1.2) to 5.9 % (h/c 0.3) below its ground polar (now
  within 0.13 %). Free air, free-air polars, sections without camber and without a
  flap, and the lifting line keep every digit.
- The same coupling counts the loss of flap lift near the ground once, also with
  more chordwise rows and in unsteady runs. `CL` of a wing of aspect ratio 8 without camber at 4 deg was
  2.2 % too small with a flap of 5 deg at h/c 0.3, and 4.3 % with 10 deg. It now
  agrees with the lattice without polars within 0.4 % (5 and 10 deg, h/c 0.3 to
  1.2). The ground factor of the flap shift now belongs to the deflection. When
  the coupling adds the flap to one polar of a ground height, it takes out the
  ground effect of the section at the angle at which it reads the polar.
- The viscous coupling counts the 2D ground effect of one section polar of a
  ground height once. Such a polar (`PolarTable.at(..., h_over_c=...)`, with the
  field `h_over_c`) was read as a polar of free air. A wing of aspect ratio 8
  with flat-plate polars at 4 deg and h_min/c 1 then had a lift gain of 13.65 %
  (vortex lattice) and 13.97 % (lifting line). With the polar table the gain is
  10.30 % and 10.28 %, and one polar now gives the same. The coupling takes the
  2D ground effect of the section at the height of the polar out of it, and the
  images of the wing give that of each strip. One polar thus also works at other
  heights, in free air, and on a fin or a winglet. With ideal polars made at
  h/c 0.4 to 2, `CL` agrees with the table within 1.2 % from h/c 0.3 to 3. The
  effects of the thickness and of the viscosity stay those of the height of the
  polar, and such a result has a note. All couplings with such a polar change,
  also unsteady runs: with thin sections the lift is lower, by about 3 % with a
  polar of h/c 1 and 15 % with one of h/c 0.4.
- The gradient of the viscous coupling with respect to `h` holds the whole change
  of the inviscid lift when a polar table with one height entry gives the section
  data. The images of the section relation moved with the strip, but the polar
  did not. `dCL/dh` had no 2D part, and at aspect ratio 20 and h/c 0.4 it had the
  wrong sign. `alpha` and the reference point are now available with such a
  table too.
- The viscous coupling refuses a section polar with a ground height that is not
  positive and finite.
- Solver instances that use the GPU from parallel threads
  (`run_parallel_instances`, or your own threads) give the results of serial
  runs. Before, a sweep of a small lattice (a few tens of unknowns), or another
  solve at the same time, could have a wrong lift without a warning: the
  batched LU factorisation of PyTorch gives wrong pivots now and then when
  several threads call it together. A height sweep near the ground could
  also give NaN or a very large lift: the GPU had not yet read the data of a
  large float64 batch when the next thread changed them. On Linux, instances
  could also stop with
  "lazy wrapper should be called at most once", because the first dense GPU
  solve of a process is not safe for threads in PyTorch. All dense GPU solves
  now go through `ventorum.gpu.linalg`, which lets one thread at a time call
  PyTorch. Runs without parallel GPU threads keep their bits.
- The viscous coupling with the vortex lattice or the linear lifting line
  (`solve_viscous`, models `"vlm"` and `"llt"`) goes to the CPU when the GPU
  runs out of memory during a condition. It gives one warning, and the result
  has the note and the dispatch reason of the other memory fallbacks. Before,
  the error stopped the call, also in a sweep. The 3D panel model had this
  fallback already.
- A GPU batch with the PyTorch kernels no longer runs out of memory, and then
  goes to the CPU, when the device memory check has just passed (seen on a GPU
  with more memory than the one of the measurement). These kernels copy the
  matrices of several cases to float64 in one block. A block that does not fit
  in one free part of the memory now runs with half the number of cases.
  Batches with enough memory keep their bits.
- The trust of an unsteady run with ground polars adds its penalties in the
  order of the steady rating. Before, the sum could differ in the last bit in
  Python 3.11, and a reported uncertainty could change by one unit in its
  fourth digit.
- The load of a slender body in the field of a tail plane is steady if the
  body ends in a horizontal edge (a flat tail) or in a thin section and the
  tail plane is close to this end. Before, the vortex around the body passed
  through the centre of the edge, where its field is singular, and `Cm` had
  peaks: its slope changed by up to 0.6 per rad when the tail plane moved by
  2 mm. Behind a thin end the load was too large, without a limit for a
  height that tends to zero. The core of the vortices near an end now has at
  least the difference of the two radii of the end as its radius. Ends with a
  ratio of height to width between 0.5 and 2 keep every digit.
- An unsteady run with section polars reads the clean section of a wing with a
  mean line correctly when a control moves from 0 deg. The lattice had no
  separate normals of the section without the flap, so the coupling counted the
  camber as a part of the flap. The lift of a NACA 4402 wing with a flap at 5 deg
  was about 44 % too large in free air, also near the ground. The result is now
  that of a lattice that is built with the flap at 5 deg. Free-flight runs use the
  same coupling. Wings without a mean line, fixed controls and lattices that are
  built with a deflection keep their results.
- `ventorum-tune` runs also while a manual Tenuon selection is refused (the
  setting or `VENTORUM_KERNEL=tenuon` or `VENTORUM_GPU_KERNELS=tenuon`, with
  Tenuon absent or after a failed parity check). Before, the tuner stopped
  with the refusal, whose text sends the user to the tuner. A manual Tenuon
  selection does not apply during a tuner run. The kernel settings, the GPU
  precision and the device are the same after the run as before it, also
  after an error. With `VENTORUM_DEVICE=gpu` on a machine without a usable
  GPU, the tuner no longer loses its profile at the end of the run.
- On Windows, a process no longer misses the machine profile when another
  process replaces the file in the same moment (a tuner run, or the write of
  a Tenuon parity record). Windows refuses the read for a few milliseconds.
  The process then used the built-in defaults until its end. The reader now
  tries again for less than 0.1 s. The reader of `tenuon_parity.json` does the
  same.
- The first use of the CPU and GPU Tenuon kernels from parallel threads no
  longer refuses one of them. While another thread imported PyTorch, the
  capability probe of the CPU kernels could fail for the life of the process,
  and a CPU solve on Tenuon could stop with an `AttributeError`. The Tenuon
  calls now wait for the import, and threads share one probe. A Tenuon parity
  check uses the numpy reference kernels in its own thread only. Before, it
  set numpy for the whole process: a CPU solve of another thread ran on the
  slower numpy kernels during a check, and numpy could stay selected after
  it.
- Ventorum-2D: a case setup outside a solver
  (`ventorum.panel2d.viscous.prepare_case`) no longer changes the last bits
  of a later free-air solve of the same section in the same process. The
  setup factorized the inviscid matrix with all BLAS threads and left the
  factors in the cache that the solvers use, and the solvers factorize on
  one thread. The factorization of this cache now always uses one BLAS
  thread. The results of the solvers do not change.
- `validation/benchmark_suite.py` measures the Fourier solver again. The
  solver refused the benchmark wing, whose quarter-chord line is swept, and
  the script hid the error behind nan in each Fourier column. The Fourier
  solver now gets a wing with the same chords and an unswept quarter-chord
  line, and a solver that gives no time gets a line with its error.
- The record and compare modes of `validation/perf_history.py` say that
  `ventorum` cannot be imported when neither the tree under test nor the
  Python installation has the package. Before, the child process stopped
  with a traceback before it reached its import check.
- The V1 viscous coupling of a vortex lattice with fixed control points no
  longer refuses a wing airfoil table with a falling lift curve. The
  coupling takes the lift law from the section polar, not from the section
  lift slope of the wing airfoil. The loads still computed the section slope
  rows of the inviscid solve, which need a positive slope, and did not use
  them. The change applies to the solve on the CPU and on the GPU, to the
  hinge moments of its result and to its adjoint gradients. The inviscid solve
  uses the rows and still refuses such a table. All other results are
  bit-identical.
- Disk cache of the Ventorum-2D section polars: the key now holds the name
  and the capability key of the kernel backend when the 2D solver uses the
  optional Tenuon kernels. Before, a run after a switch of the kernels or
  after an update of Tenuon could read the polar of the other kernels, which
  differs in round-off, so the run did not repeat bit for bit. The source does
  not store a polar when the kernels changed during its solve. The key of the
  default kernels does not change: the cache files of the default kernels stay
  valid. A former run with Tenuon stored its polars under this same key. If
  you ran the 2D solver with Tenuon before this change, clear the cache once:
  `ventorum.aero.polar_cache.PolarCache().clear()`.
- The band `uncertainty_CL` of a result with the ground rule for a thick wing
  is not smaller than an estimate of the thickness effect. The effect does not go
  to zero with the lift, so the former band was too small at low lift. The
  estimate comes from the lift limit of the rule and from the half thickness in
  the gap. `validation/thick_wing_ground.py` shows the part of its cases that the
  band covers, and it stops below 95 %. The loads and the ratings do not change.
- An unsteady run of the lattice (`time_response`, `indicial_response`,
  `free_flight`) with section polars at the strip height has the thick-wing
  ground rule and the ground warning of its coupled steady state. Such polars
  hold the thickness effect, so the rule does not apply. Before, the run had the
  rule of the steady solve without the polars, and its rating was too low. The
  rule stays with free-air polars. The loads do not change.
- A trust score of exactly a rating limit gets the rating of the manual. The
  penalties 0.20 and 0.40 (for example a strong ground effect and a saw-tooth
  in the circulation) give the score 0.40, the lowest LOW score. Before, the
  round-off of the sum gave 0.3999999999999999 and the rating UNRELIABLE. The
  same applies to other sums of exactly 0.60, for example 0.20 + 0.20 + 0.20.
  No other sum of the fixed penalties changes its rating, and the scores do not
  change.
- The V1 viscous coupling no longer flags a strip as stalled when its angle is below
  a polar table that starts above the zero-lift angle and loses more lift past the
  stall than the first point has. The lowest lift of such a table is past the positive
  stall, but the flag read it as a negative stall. The false flag started a branch
  search, and its extra solutions lowered the rating: a vortex lattice of aspect ratio
  5 at 10 deg with a table from 4 deg went from MODERATE to UNRELIABLE. The flag, the
  branch search and the count of stalled strips of a time history now use a common
  rule. The main solution does not change. The lift error of such a table has its own
  rule (see the factor `short_polar_table` above).
- The bands `uncertainty_CDi` and `uncertainty_LD` of a time history with the
  drag rating UNRELIABLE near the ground (a clearance of 0.10 chord or less) also
  use the score of zero after a later penalty. This applies to the 3D panel method
  whose pressure Kutta condition did not converge, and to the lattice with section
  polars (strips that did not converge, or a local Mach number above 0.3).
  Before, the penalty made the two bands narrower. The loads, the scores, the
  ratings and the lift band do not change.
- Machine profile: when the system refuses the file (a folder that denies new
  files, a full disk, a folder that cannot be made), the tuner now gives one
  warning after one attempt and returns the measured profile with the entry
  `saved` set to `False`. The former profile stays. `ventorum-tune` then ends
  with exit code 1, and the agent tool says that the profile is not saved.
  Before, the run lost its measurements: the writer tried new file names
  practically without end on Windows, or gave an error.
  `ventorum.hardware.profile.save_profile` returns `None` for a refused write.
  The profile, the record file of the Tenuon parity checks and the disk cache
  of the section polars now use one writer. Its temporary file has a shorter
  name, so on Windows the path of the configuration folder can be longer.
- Disk cache of the section polars: when an entry cannot be written (a
  folder that denies new files, a full disk) or when the cache folder cannot
  be made, the solve now gives a warning after one attempt and returns the
  polar. Before, the error ended the run. A process gives the warning once for
  each folder and kind of failure. On Windows the writer took the refused
  write for a name that exists and tried again, practically without end. The
  name of the temporary file is now shorter than the name of the entry. Thus a
  long folder path that can hold the entry can also hold the temporary file.
  `PolarCache.clear` also removes the temporary files of stopped writes.
- `load_database` ignores a `README.md` in the folder of the reference cases
  (upper or lower case). Before, this file stopped the load of all cases.
- The backward-error check of the adjoint gradients no longer refuses a correct
  float32 state very near the ground. A matrix entry is the sum of the influence
  of the lattice and of its ground image, and very near the ground these two
  parts almost cancel. The check compared the float32 round-off of an entry with
  this small sum. The scale is now the sum of the magnitudes of the two parts, in the
  inviscid check and in the check of the V1 coupling. The limits come from
  measured values (`validation/gradient_check_scale.py`), and both checks now
  have the same ones: 1e-5 for a float32 production solve (1.9e-6 before in the
  inviscid check) and 1e-9 for a float64 one (1e-6 before). The inviscid check
  also accepts lattices with a leading-edge sweep of about 80 deg, whose
  float32 round-off can be larger. A float32 state above 1.9e-6 gets a
  note that recommends to repeat the call in float64. No gradient changes.
- The backward-error check of the adjoint gradients accepts a surface without
  load beside a loaded one, for example a wing at zero lift with a small fin
  in sideslip. In float32 on the GPU the check refused such correct states.
  The equations of the wing then have a very small scale, and their round-off
  is relative to the largest scale of the system. The scale of each equation
  now has a floor of 1e-4 of the largest one. An error of the reference copy
  in these small equations is visible only above this level.
- The note on the boundary-condition check of the nonlinear lifting line gives
  the limit that the check uses (at least 100 times the solver tolerance).
  Before, it gave the limit of the linear solvers.
- The adjoint gradients of the 3D panel solver on a half mesh give the
  right lateral derivatives where the perturbed production solve needs
  the full mesh: beta in ground effect, and the roll and yaw rates p and
  r with a reference point off the symmetry plane, in free air and in
  ground effect. Before, a beta step turned the two wake halves as a
  mirror pair instead of to one side (on a wing and tail at h 0.7 m,
  dCY/dbeta was 58 % too large and dCL/dbeta was 0.125 instead of zero),
  and the rate onsets about an off-plane point lost their symmetric part
  (on the same wing and tail in free air with the reference point at
  y 0.2 m, dCL/dp was +1.1e-4 instead of -3.2e-2). The adjoint now takes
  the residual derivative of these inputs from the full-mesh assembly and
  keeps the half-mesh factors. The other derivatives do not change
  (bit-identical).
- With `panel_gust_froude_krylov=True` the 3D panel time march applies
  the Froude-Krylov term to uniform gusts only: a spatially varying gust
  field skips the term and gives the trust note. Before, a convected
  sharp-edged gust got a spurious term when the backward difference of
  the gust rate held the front (+103 N, 20 % of the lift, then -34 N on a
  wing with the pivot at x = 3 m), and when the front crossed every body
  sample inside one long time step (+5.7 N, then -2.9 N). The march now
  checks the samples at every time level of the difference and inside
  the steps between them. Uniform gusts keep their values (bit-identical).
- The ground effect note of the lifting lines said that they under-predict
  the lift increment compared with the vortex lattice. The measurement shows
  that both solvers agree with the lattice for sections without camber (the
  nonlinear solver with its new section relation, see Changed). The note now
  gives the measured difference. With camber, the difference can be larger.
  The note also says that a lifting line keeps the section lift at the quarter
  chord. Use the vortex lattice for the pitching moment near the ground. Only
  the text changes.
- The inviscid 2D solve checks the LU factors of its influence matrix
  for an invalid pivot before a factor is cached or used (free air and
  ground), and gives an error that names the matrix. A GPU
  out-of-memory error of the PyTorch solve keeps its type, so the memory
  fallback of the solvers sees it.
- Large GPU lattice and lifting-line solves no longer fail with "an
  illegal memory access" or give wrong values: Warp stores the byte
  stride of an array dimension as a 32-bit integer, and one case of the
  velocity tensor (n x n vectors of three float64) passes 2^31 bytes at
  about 9,461 unknowns (13,378 in float32). Such matrices are now passed
  to the kernels in two-dimensional form, also when the stride is exactly
  2^31 bytes (a float64 matrix of 16,384 unknowns). Results below the limit
  do not change.
- When the PyTorch build has no kernel for the compute capability of the
  GPU, Ventorum names the capability and the architecture list of the
  build and solves on the CPU (`auto`), or `set_device("gpu")` raises a
  clear error.
- NVIDIA Warp is used only when its build can run on the GPU. The CUDA 13
  build of PyPI needs sm_75 or higher, so on a Pascal or Volta GPU (below
  sm_75) the Warp kernels are now unavailable, with a reason that names the
  GPU, the Warp build and the CUDA 12 wheel to install; the GPU pipelines
  use the PyTorch kernels, and the tuner skips Warp and still saves a
  profile. On a GPU where Warp runs, the choice and the results do not
  change.
- The tuner measures the CPU LU of the 3D panel solver also on a machine
  without a usable GPU and in a `--no-gpu` run, and writes the `cpu_lu`
  choice to the machine profile. Before, that step was skipped.
- Ventorum-2D: a closed sharp NACA 4412 at 200 panels (2 deg, Re 1e6) now
  converges. The first estimate of the angle probe kept a state with a
  negative edge velocity behind the wake join after its six relaxed
  sweeps. The probe now runs more sweeps of the same sequence when none of
  its sweeps has a finite residual. Cases that converged before keep their
  loads and work counters.
- Ventorum-2D: the continuation path of a far angle (post-stall or deep
  negative) has a total work cap (25 Newton iterations per step plus 250).
  Before, each step had its own budget, so one failing angle could spend
  thousands of iterations. Angles that converge keep their results; a
  failing angle stops earlier and its reason names the cap.
- The available-memory reading returns None on macOS, as its docstring
  says. Before, it read the free pages, which can be very small on a busy
  Mac and would shrink the memory caps.
- The post-stall sweep of the lifting-line V1 coupling no longer drops a
  crossing of the lift curve when the roots of one curve interval come in
  descending order (a quadratic piece). Before, the duplicate check on
  the unsorted roots removed a genuine root, so a restart could miss a
  branch.
- The CPU torch path of `solve_viscous_batch` (Ventorum-2D) now runs its
  LU solves under the same single-thread context as the numpy path. A
  multithreaded MKL LU returned invalid pivots for the float32 batch and
  stopped it with a RuntimeError. Results of the other paths do not
  change.
- A 3D panel solver object that raised in the middle of
  `solve_conditions` gave wrong results on the next call (pressure Kutta)
  or failed with an AttributeError (Morino). A failed call now drops the
  configurations that it did not finish, so a retry gives the result of a
  fresh solver.
- An edit of `ref_point` on a `PanelSolver` now also moves the rate
  onsets (p, q, r) and the cached GPU post-processing arms, as a fresh
  solver with that point does. Before, only the Trefftz arms followed the
  edit.
- The PyTorch float32 developer path of the 3D panel kernels computes the triangle solid angles in float64 and rounds them to float32, as the Warp path does. Near panel corners its error fell from about 0.1 to the size of the Warp error. The public float32 refusal and all float64 results do not change.
- The GPU 3D panel time march checks the argument types of the shared Warp doublet function when it builds its kernels, so a signature change gives an error instead of wrong loads. The GPU memory estimate of the march now uses the allocated wake workspace (304 B per wake panel instead of 288 B). Results do not change.
- A body lattice keeps the geometry cache type of its surface lattice, so the trust wake-row cache is reused. Results do not change. New tests cover the GPU body cache history and a plateau in a custom lift curve of the fixed-lift option.
- Key the wake-row cache of the trust check on the two core-radius fractions, check the number of solver records in the ground-effect grid summary and its plot slices, and correct the thickness texts of the trust notes. Loads and verification numbers do not change.
- At a lattice joint of three or more surfaces, unwrap the branch angles around their circular mean (Mardia and Jupp), so that the common normal and the loads do not depend on the order of the surfaces. Wide joints whose branches spread over more than 180 deg change back to the order-independent values; the approved wrapped joint keeps its loads. A joint whose branch directions cancel keeps the first-branch reference and gets a mesh note. The float32 reference copy of the gradients reuses the turns of the float64 build.
- Correct the common direction of multi-surface vortex-lattice joints when the branch angles cross the angle cut by unwrapping them around the first branch. The wrapped three-branch case gets the corrected root normal and loads; the 47 earlier joint cases stay bit-identical, and the verification numbers do not change.
- Evaluate the triangle solid angles of the float32 Warp 3D panel kernel in float64 from the float64 target and panel coordinates, rounding the output to float32, so targets near panel edges and the shared diagonal agree with the NumPy reference and the analytic rectangle integral. The on-plane band, source sums and far-field formulas keep the kernel precision. The public float32 assembly refusal stays, float64 results are unchanged, and no verification number changes.
- Correct the hinge moments of controls on surfaces clear of a slender body in ground effect: pass the result ground plane to the hinge onset speeds with rates and include the direct and image body wash in the section and chordwise vortex-lattice hinge loads. Surfaces that cross the body get no wash, and cases without bodies or ground stay bit-identical.
- solve_viscous_batch solves blunt and sharp sections of the same panel count in one batch on the CPU and the GPU. The theory manual states the branch ambiguity of closed sharp trailing edges.
- The harmonic lattice derivatives resolve the wake-tail integrand near the contour endpoint on the CPU and the GPU: the low-frequency tail error falls from 2.6e-6 to 1.1e-13, and derivatives above 1e-6 change by at most 1.1e-3 relative. Wide batches are split by the memory budget.
- Classify the float32 3D panel edge and near-wake influence tests in panel-local coordinates on the NumPy, Numba, PyTorch and Warp backends, so a translated mesh keeps straight edges straight. The public float32 assembly refusal stays, and float64 results stay bit-identical.
- The agent time-march and free-flight work estimates share the strip-step decisions with the solver and count only reachable work, so automatic meshes and static or Goman-Khrabrov calls are no longer refused when the real work fits the budget.
- Ventorum-2D: a free-air section whose coupled solve stalls just above the
  tolerance at full coupling (a flat residual window or an alternating
  transition interval) gets one retry with the last straight panel split at
  its midpoint. The retry has its own allowance of one angle work budget,
  and the work fields include it. The new result field `edge_retry` marks
  each angle that comes from the retry; its reason names the side and the
  panel count. Loads and diagnostics use the solve mesh, and the surface
  fields keep the input nodes unless `return_solve_mesh=True`. For free-air
  NACA 0015 at Re 161000 (180 panels), single-angle solves at 6 and 8 deg
  now converge; the former 6 deg solution was a false branch. In a sweep
  from 0 to 10 deg at 1 deg steps, 6 deg converges but 8 and 9 deg still
  fail: the probe after the warm path gets only the rest of the angle
  budget and stops before it identifies the stall. In a batch of 4, 6 and
  8 deg, 8 deg converges and 6 deg fails for the same reason. At 6 deg the lift
  coefficient differs from XFOIL 6.99 by more than the comparison limit
  (the known low-Re model difference). The solver revision changes.
- A Ventorum-2D flap polar that returns no converged angle is solved again
  once by deflection continuation from the clean section, with the same
  height, references, transition and limits. Before, a 10 deg flap on NACA
  4412 at zero angle could give an empty polar on the mesh that keeps the
  clean nose. The polar name then ends with "; deflection continuation",
  and the source keeps the first reason of the failed direct sweep in
  `last_notes`.
- VLM: at a joint between two surfaces with different mean lines (for
  example a cambered wing and a flat or less cambered winglet), the larger
  camber profile blends to the smaller one at the shared chord over a length
  that scales with the height mismatch, so the vortex legs share the chord;
  section slopes and ground clearance are kept and the planform gradients
  include the blend. Before, such joints diverged with the strip count.
  Matched profiles do not change. Above the winglet fold note angle the VLM
  rating is at most MODERATE, because the joint approximation is not
  verified. This also changes coplanar joins of two different profiles,
  because the loads must be continuous in the fold angle. Before, the
  shared chord used the mean of the two profiles. Now it uses the smaller
  profile. The lift of such a split wing becomes a little smaller when the
  larger profile is on the inner half.
- VLM in sideslip: when the tip rays of a free-stream wake fold back over the
  planform (faired, strongly tapered tips; geometry of Miranda, Elliot and
  Baker, NASA CR-2865), the result has a trust note and its rating is at most
  MODERATE, because the tip loads then depend on the mesh. Use the body-axis
  wake or a relaxed wake. Before, such cases gave arbitrary loads rated HIGH
  (CL -1289 on a faired tip of aspect ratio 0.9).
- On narrow cambered tip strips, the camber height is reduced continuously
  toward the chord plane over a spanwise window, with a factor from the loss
  of normal influence (chord-plane approximation, Mason); section slopes and
  inboard heights do not change. Faired tips now give mesh-converged loads
  with the body wake (before: CL -108 at 80 strips). Results of such tips
  change slightly (CL by 0.2 % or less in free air); ordinary wings are
  unchanged. Planform gradients include the reduction factors.
- The VLM strip-lift jump trust rule uses a limit that does not depend on the
  mesh, so ordinary cosine meshes are no longer rated UNRELIABLE; a large jump
  or an ill-conditioned solve still gives UNRELIABLE. A wake ray that passes
  within one core radius of a control point gives a trust note.
- The span axis of planar swept twisted sections no longer tilts (VLM and 3D
  panel strip metadata), so a pure section moment adds no spurious roll or
  yaw. A joined root with an acute opening (for example 80 deg dihedral with
  incidence) is refused.
- The GPU post-processing test of wide swept root strips no longer rebuilds
  the pressure Kutta result on the trailing-edge panels from the body gradient
  only. The edge potential corrects these panels, and this correction is host
  code that both backends share. The test rebuilds all other panels from the
  returned doublets and checks the pressure jump on the trailing-edge pairs. A
  separate test compares the independent CPU and GPU solves with a bound from
  the condition of the unit system. The strict round-off bound is a strict
  expected failure.
- Ventorum-2D on closed sharp trailing edges: the edge keeps one averaged
  stream-function equation and extrapolates the mean outgoing speed with the
  panel lengths, in the inviscid and the coupled solver alike; the wake
  sensitivity adds the local source-difference term; a sharp-wake velocity
  jump above twice the larger end speed is rejected as a candidate. After a
  rejection, one retry warm-starts from a cold start at a smaller angle. A
  gap inside the sharp-edge tolerance is closed at the mean end point. NACA
  4412 at 0 deg and Re 1e6 now gives Cl 0.462 (XFOIL 0.4655; before: a false
  branch at 0.341). Solver revision 2026-12-13.7.
- The vortex lattice puts a chordwise panel edge exactly at every control hinge
  and at the stored hinge station of a flapped section, for uniform and cosine
  spacing, with the requested chord count. A hinge no longer snaps to the
  nearest edge: on a NACA 0012 wing with a hinge at 0.85 chord and 16 uniform
  panels the control flap derivative was 13 % low before. Control and shape
  flaps now agree within about 3 % and converge with refinement. Results of
  controls whose hinge was not on an edge change; clean wings and one-row
  lattices do not. Where a set of flap strips with more than one hinge
  meets a clean strip or a joined surface, each strip moves one node, so
  that the legs at the strip edges coincide on cambered sections. Two hinge
  rows on one strip closer than 0.25 times the local panel give an input
  error with a chord count that resolves them. Short fitted panels, large
  spanwise length jumps and long fitted panels in ground effect give
  warnings.
- The steady 3D panel mesh refuses two deflected controls on one surface whose
  nominal transitions would overlap across a small positive gap, or leave a
  strip narrower than a quarter of the smaller transition width between them;
  the error names both controls and gives the minimum gap. Before, the
  builder made a narrow sliver strip and could return loads wrong by orders
  of magnitude. The moving-control rig applies the same minimum gap. Exactly
  shared edges and explicit gap closures are unchanged.
- Ventorum-2D predicts laminar onset inside the coupled transition interval
  (Drela and Giles 1987; Drela 1989; Fidkowski 2022), so the interval no longer
  alternates between two stations at a low critical amplification factor.
- Ventorum-2D solves sparse or unevenly spaced coordinate files on an internal
  spline mesh with curvature-based spacing when the input panels are too
  uneven near the nose, and maps the results back to the input nodes. The
  returned coordinates keep the input node count. A second, finer internal
  mesh gives an uncertainty of the loads in the result details and reasons.
  Public sections with 61 and 97 points that failed at every angle now
  converge; dense clean sections are unchanged.
- Two-variable decambering of the VLM viscous coupling matches the equivalent
  airfoil moment (Stadlberger 2016) instead of the polar moment, so the free
  wing tips can unload. It now converges with mesh refinement on rectangular,
  tapered and swept wings with a polar Cm0, where it stopped at the tip guard
  before. Interior strips of cases that converged before change by up to 0.008
  in Cl and 0.015 in Cm. One-variable coupling does not change.

- The planform adjoint differentiates the moving camber points through the strip
  lift slope (it was 5 % to 18 % wrong on cambered wings whose section slope
  varies along the span), and the nonlinear lifting-line adjoint uses the
  circulation lift of polars that have it (gradients and input error bars
  raised an error before).
- The section twist axis of a symmetric wing or a mirrored pair blends from the
  y axis at the root to the dihedral-tilted axis over a span distance derived in
  the theory manual. A symmetric wing and the same wing built as a mirrored pair
  now give the same loads to round-off, and the root strip no longer folds on
  wings with dihedral and incidence or twist. A strip whose edges point in
  opposite span directions is refused. Wings without dihedral or without twist
  and incidence give bit-identical CPU results.
- Steady control seals between touching controls use the hinge of each edge for
  the control point, the normal, the leg bends and the leg forces, and the
  normal of a panel turns with its control point when that point lies on the
  flap. Results change where a flap side edge meets a seal (up to 7 % in CL on a
  coarse test wing) and for plain flaps with a section slope above 3 pi per
  radian. The unsteady control rig uses the same rule; its sealed flap slopes
  agree with the steady difference to about 1e-3 (time march) and 4e-4
  (harmonic limit).
- One-row VLM pitch damping and section hinge moments scale with the
  Prandtl-Glauert factor on all backends. The Warp float32 leg moment uses a
  compensated cross product; GPU float32 results move toward the CPU float64
  result by 6e-8 to 1e-5.
- The lift-slope clamp warning is kept on cached lattices and reaches the trust
  warnings.
- Ground validity, the lifting-line ground refusal and the ground trust rules use
  the largest physical chord, so a small reference chord no longer hides ground
  proximity. The ground results keep h_over_c on the reference chord and report
  the physical ratio in h_min_over_c.
  For a tapered wing with the default reference chord (the mean aerodynamic
  chord), the lifting-line refusal now uses the root chord and starts at a
  larger height.
- Two-variable decambering of the viscous coupling is bounded at the tip, and a
  trust warning reports the remaining tip moment error when it grows with
  refinement.
- The viscous 3D panel coupling keeps the pressure moments when a polar has no
  Cm data, follows the attached branch of the section curve near its peak, and
  uses the actual main strip count for its trust checks.
- The 3D panel time stepper includes the transition strips of part-span flaps
  and starts a steady case from the converged solution.
- The slender-body crossflow factor applies at every separation station, and
  slender-body forces are reported in wind axes.
- `AirfoilShape.max_camber()` returns the camber of largest magnitude with its
  sign and position: an inverted section can give a negative value, and a
  deflected flap can move the maximum aft.
- The repanel tolerance scales with the chord. The 2D boundary-layer march gives
  a transpiration value at each station and uses the onset of amplification
  for free transition in the direct march.

- Ventorum-2D detects an isolated coordinate error near the leading edge (a
  displaced station) and corrects it locally before the solve, with an input
  note. The outlier test is the studentized deleted residual of a local
  least-squares fit. The check covers only one displaced point or a local
  abscissa defect near the nose, and it skips a broadly irregular contour.
  `check_input=False` on `solve_viscous` and `ViscousCase` turns it off. A
  NACA 0009 with one nose station displaced by 0.13 % of the chord now
  converges at every angle, in free air and in ground effect, with loads within
  2e-6 of the clean section. Clean sections give the same results as before.
- The tuner checks the free memory (and the free commit on Windows) before each batch trial and reduces or skips the trial instead of failing with a MemoryError; a MemoryError ends the larger trials and keeps the completed ones. Without a memory reading (macOS) it tries all worker counts.
- The tuner self-check compares thread counts in interleaved pairs with a minimum sample time and a noise allowance (two noise standard deviations from the median absolute deviation, divided by the square root of the pair count), so timing noise at millisecond case times no longer drops good entries; the profile records the proposed, confirmed and kept counts.
- A serial `run_cases` keeps the forced or tuned single-case thread count instead of the plan count.
- A ground-effect sweep refuses heights or angles that are not in increasing or decreasing order, or that repeat, before solving: `np.gradient` over an unordered grid gave wrong height and angle derivatives without a warning.
- The agent payload `max_alpha_eff_deg` gives the signed effective angle of largest magnitude (it took the signed maximum, wrong at negative incidence).
- The mesh-convergence plot no longer draws the recommended panel count on the error axis; the sweep summary plot reads its angles from the results; the distribution plot title names the solver of the result.
- The inviscid and viscous 3D panel solvers impose equal pressure for the edge-reconstructed trailing-edge velocity at a common edge. Ventorum extends the auxiliary potential of Bose (1994) to three dimensions. The Newton step uses the positive speed root near a reversal on the selected side. Near the ground, a tip strip can now converge on the outflow root instead of the reverse root: its wake strength changes, but CL and CDi change only slightly. Meshes with separate corners retain the ordinary panel gradients. The default Morino solution does not change.
- The common-edge fit can change pressure Kutta lift by several percent on coarse meshes. Relative to the ordinary panel gradients, CL rose by 5.4 % in the 6 x 6 sideslip test. On the rectangular NACA 2412 wing in free air at 4 deg, the increase fell from 1.2 % on a 20 x 40 mesh to 0.33 % on a 40 x 80 mesh.
- The result gives the ordinary panel-gradient jump separately. The viscous solver keeps this diagnostic in the trust notes. Reverse flow lowers the trust rating and gives a warning with the strip indices. A pressure refusal in a batch leaves the other conditions available.
- Unsteady ring lattices keep both steady vortex legs at a sealed control join
  where the edge hinge and the strip hinge differ, and use the same vortex core
  on both copies of each sealed return leg, also when a hinge lies between
  chordwise grid lines. Time-domain and harmonic control derivatives at
  incidence now follow the steady VLM difference (before: CL_delta 0.74 instead
  of 1.78, and Cm_delta with the wrong sign, for a flap at 6 deg on 6 chordwise
  panels).
- The harmonic solver adds the section quarter-chord couple (polar Cm0 and
  dCm/dalpha) to the mean and perturbation moments. Rate, control and
  finite-frequency moments change; forces and ring strengths do not.
- The section stall checks of time, indicial and free-flight histories use the
  criterion of Leishman and Beddoes (1989): the potential normal-force
  coefficient (circulatory and apparent mass, at the local dynamic pressure)
  passes through a first-order lag with the NACA 0012 time constant and is
  compared with the static stall limits. A short gust can now pass without a
  stall penalty; a note says when the nominal strip_cl alone crosses a limit.
  Stall penalties, warnings and ratings can change. The forces and strip_cl do
  not change.

- Ventorum-2D checks its boundary-layer station set against the stagnation rule at full coupling and restores a dropped node when the converged state requires it, so the converged result no longer depends on the start path or the precision (station disagreements between converged paths: 46 of 255 to 0 of 245 on a survey grid; float32 and float64 Cd on NACA 0012 at Re 1e6 and 2 deg: 0.2 % apart before, equal now). Some converged values change; a few direct Newton paths that converged on an inconsistent station set now fail and fall back. Cold and warm starts keep their station set, and the next angle of a sweep starts from the state before a correction. A result whose own set passes the rule stays valid when the other set does not converge; the reason then states that the gap is unavailable. On a 284-point review grid (NACA 0012, 2412, 4412 and 0021; Re 1e5 to 6e6; free and forced transition, ground effect and flaps) no convergence flag changes. The largest changes on converged points are 3.9e-5 in Cl, 2.2e-6 in Cd, 2.3e-5 in Cm and 3.8e-4 in transition x/c; 38 of 250 change by more than 1e-6.
- The vortex-lift trust penalty of low-aspect-ratio wings also applies above
  55 deg of sweep and names leading-edge vortex lift. A negative stall warning
  names Cl_min.
- The Raymer wing form factor follows the published equation (section 12.5):
  the sweep factor multiplies the whole factor, so a thin swept surface can have
  a form factor below 1. `DragComponent` accepts any finite positive form
  factor, and the Raymer method accepts zero thickness.
- A flapped airfoil made with `with_flap` keeps the original section nodes ahead
  of the hinge, the nose node included, in the default repaneling, and splits
  its surfaces at the stored nose. The spurious camber and the divergent
  first-panel tilt at the nose are gone. Flap loads and derivatives can change
  slightly (dCL/ddelta 0.3 % on a NACA 0012 wing with a 25 % flap).
- `with_flap` stores the hinge station in the reference geometry
  (`SectionReference.hinge_x_c`, optional; JSON files and pickles without it
  still load), and the vortex lattice uses it to map the flap chord. For
  section points without a stored hinge, the corner search of the lattice also
  finds a corner that a fine grid spreads over two nodes, and a deflected
  section without a hinge gives a mesh warning in the trust notes. Before, a
  large flap deflection on a fine grid could lose the hinge, and the lattice
  then mapped only the last chord interval and gave much less flap lift.
- A table blend keeps the circulation lift when only one table has it.
- The mesh study with a supplied reference result solves the reference sweep,
  builds counts below the reference, and states when the chosen mesh failed a
  safety check.
- Trim refuses non-finite alpha bounds. Control-derivative results record the
  convergence of each case, and the derivative matrix reports CD_total when a
  group uses it. A nonlinear restart replaces a non-finite first residual.

- The GPU nonlinear lifting line uses the circulation lift and slope of a polar that has both lift definitions, as the CPU does; it used the pressure lift (1.6 % lower CL on the test wing).
- The free-flight trim moment is transferred to the centre of gravity with the near-field drag in all cases, so it no longer depends on the aircraft reference point when profile drag is off.
- A linear section next to a tabulated section gives its analytic lift to both the pressure and the circulation channel, so the blend keeps the circulation curve.
- The private unsteady 3D panel stepper refuses a positive Mach number before the factorization, as the steady panel solver does.
- The float32 GPU solve of the 3D panel method adds one step of mixed-precision iterative refinement with the same float32 factors. The residual uses the float64 system. The step applies to the unit onset solutions and to the wake strip sensitivities of the pressure Kutta condition. The surface gradient uses the refined float64 doublets before rounding. Against the float64 CPU solve the relative error of Cp falls from up to 3e-4 to below 4e-7 on an AR 8 wing and from up to 1e-5 to below 4e-7 on swept test wings. The relative error of mu, CL, Cm and both induced-drag values is below 1.3e-6. With the pressure Kutta condition the relative error of Cp on the AR 8 wing falls from 5e-4 to below 1e-9.
- All panel kernels (numpy reference, Numba, Warp and PyTorch) regroup the denominator of the van Oosterom and Strackee solid angle when its terms cancel, for a target near a thin panel. The cancellation test uses the machine epsilon of the kernel arithmetic. On a set of thin rectangles the relative error of the float64 doublet potential falls from up to 3e-7 to below 1e-12. Float64 panel results change by at most 1e-10 relative, and the float64 GPU and CPU results now agree to 1e-11.
- The 3D panel surface gradient on the first three nose rows of a wide swept root strip uses panel-centred directional differences along the grid (Maskew, NASA CR-4023, 1987; five-point quadratic fit along the chord arc), instead of a node fit that extrapolated the doublet strength across the nose. On a 45 deg swept AR 5 wing at 6 x 36 uniform panels the first root nose Cp was -19.0 / -13.9 and is now -0.86 / -0.26. Only those panels change. The directional rows enter with a weight that rises from 0 to 1 as half the leading-edge offset across the root strip increases from 0.7 to 0.9 nose radii. Meshes with narrow root strips (for example the default cosine span with 16 or more strips at 30 deg sweep) keep their results bit for bit; uniform meshes with many strips now also use the directional rows.
- The two-variable viscous lattice coupling uses the clean control points for the second mode in both the section and the lattice, after Mukherjee and Gopalarathnam (2006); on flapped strips the lattice used the turned points, which added an onset change with no matching section term. The section chord at the control station is the projection of the clean edge vectors on the strip chord axis, so the linear identity holds to round-off on twisted wings (it held to about 1e-4).
- Continue installation with Numba and numpy if compiler setup or the Cython kernel build fails.
- Add the repository root to the pytest search path so tests can import `validation` from another folder.
- Probe XFOIL before the runner and agent integration tests. Report missing or unusable polars with the XFOIL output.
- A ground-effect sweep refuses the 3D panel and Fourier solvers before it starts, with the same message as a single case (it returned NaN with the message in its errors).
- The viscous lattice coupling projects each strip section at its control station with one chord scale. On swept wings with non-uniform spanwise spacing the vortex and the control point were projected at different span fractions, which added a false chordwise offset and changed the section slope (up to 0.64 per rad on a 45 deg swept cosine mesh). Unswept and uniform meshes do not change.
- The control schema gives `hinge_x_c` an exclusive maximum of 1, as the parser requires.
- Each trim record in `surface_deflections` gives the zero-based `control_index` of the control in its surface. Two controls with the same name on one surface of the Python interface then give records that can be told apart.
- The 3D panel theory manual and the compressibility page state the current GCI range and Mach limits.
- Check the change in lift, drag, pitching moment and both transition
  positions before Ventorum-2D accepts a Newton solution. A small
  residual alone could give inconsistent lift near stall. An angle
  that exhausts its attempts returns a failure reason and NaN loads.
  The change of a damped or Levenberg-Marquardt step is scaled to the
  full Newton correction, so a short step cannot confirm the test.
  Converged loads change within the tolerance. On the 284-point review grid the flags do not
  change, and the largest changes are 7.5e-7 in Cl, 1.2e-7 in Cd,
  7.7e-8 in Cm and 1.9e-7 in transition x/c. The final Newton solve
  takes one more iteration at 141 of 250 converged angles. NACA 2412
  at Re 6e6 and 18 deg (120 panels) changes from Cl 1.73268302 to
  1.73268271. The former solve stopped with a lift change of 4.6e-6
  in its last step.
- Use both mesh changes for numerical error bars above the formal order of
  two. Give no interval when the three mesh values oscillate.
- Use 400 odd terms in Glauert's monoplane reference to resolve the printed
  lift slope of tapered wings.
- Report fixed trim settings by surface when controls with the same name
  have different deflections. Keep a single setting when they agree.
- Check the dense LU work of Ventorum-2D polar calls against a separate
  budget. Include retries, damping trials and continuation steps.
- Tune independent cases through `run_cases`. Store a separate worker plan
  for sweeps on one lattice. Limit automatic plans to the process affinity
  mask and the Numba thread limit.
- Include the GPU name in the machine fingerprint. Ventorum now ignores
  old profiles and gives a reminder to retune once on a quiet machine.
- Generate the README quick start, flight examples, 3D panel yaw damping
  and spanwise convergence values with `validation/document_numbers.py`.
  Use `--check` to detect stale results.
- Resolve panel lift in the strip section plane and pitch about the strip
  span axis. The stall check now sees the loads on fins and V tails.
- Weight the trailing-edge gradient equations by inverse distance to reduce
  the pressure Kutta error at a root kink.
- Keep full-rank panel node fits to prevent pressure spikes at swept wing roots.
- Report a panel wake below two main surface spans in the trust notes.
  Refuse a wake below half a span because it can reduce lift and induced drag.
- Include the zero-lift shift of both decambering modes in the section
  angle and its derivative. A change in the polar moment alone could
  cause a large error in lift, even on a straight wing.
- Reject two-variable decambering for the lifting line and for a vortex
  lattice with `n_chord=1`. Their single bound vortex cannot give the
  section pitching moment about the quarter chord.
- At severe stall risk, the steady viscous coupling now warns that a
  linear section polar has no stall and the coupling over-predicts lift.
  The penalty stays the same.
- The steady viscous coupling now warns that the post-stall solution can
  depend on the starting angles. It no longer recommends a change to the
  nonlinear lifting line. All trust penalties stay the same.
- The nonlinear lifting line matches the strip circulation to the circulation
  lift of a polar that holds it (Ventorum-2D), in free air and in ground effect,
  as the viscous coupling does.
- Use surface pressure for Ventorum-2D lift in free air and in ground effect.
  This changes free-air `Cl` in both `solve_inviscid` and `solve_viscous`.
  Both solvers and their polars keep circulation lift separately.
  The 3D panel viscous coupling now uses inviscid pressure lift for its
  section reference curve in free air as it already did in ground effect.
  For a NACA 0012 with 161 points at 4 deg, the free-air reference lift
  decreases by 0.05 %.
- Use circulation lift when available in the lifting-line and vortex-lattice
  viscous couplings at all heights. This restores the free-air result and
  removes the spurious lift increment far from the ground.
- Check both 2D lift values against the exact Karman-Trefftz solution.
  Compare pressure lift with circulation lift in the verification report.
- Warn when a saved Ventorum-2D free-air table records an old solver
  revision that used circulation lift for `Cl`. Rebuild it for pressure lift.
- Explain failed trips when the last iterate has a low momentum-thickness
  Reynolds number at forced transition. A trip at zero remains valid.
  If the flap solver uses up its work budget at zero deflection, the
  message now includes the original reason for the failure.
- Warn below a chord Reynolds number of 1e5 in viscous section solves.
  Keep the warning for converged angles in `ventorum_airfoil_polar`.
  Give the measured convergence counts in the Ventorum-2D manual.
- A clean section whose side ends just short of the chord (the lower side of a
  cambered NACA section in the unturned frame) gets the same end mapping of the
  mean line as a deflected flap; default 161-point designations do not change.
- Keep the section angle and reference chord in the VLM mean line.
  The zero-lift angle depends much less on the section point count.
  Include the stored reference geometry in the lattice cache key.
- Map each short side of a deflected section to the last panel edge.
  Keep the forward part and hinge station fixed. This preserves the
  flap drop and prevents a false slope reversal.
- Sample both sides of a section on one grid and merge close stations.
  Give the nose its own cubic on the resampled grid to limit oscillations
  in the VLM mean-line height and slope.
- Identify shared leg segments in gradients to avoid cancellation errors
  on cambered wings.
- Use at least 16 automatic chordwise panels for a VLM mean line.
  Add a trust note when a smaller mesh can miss the camber moment.
- Flag a control point shift that can change camber lift, flap effectiveness
  or the aerodynamic centre on a chordwise lattice.
- Clarify in the solver and compressibility guides that the penalty
  starts above Mach 0.3. At the limit the rule gives no penalty.
- Include profile drag in rate and height derivatives when it occurs
  only at a stepped condition.
- Check the effective lattice size before mesh construction. A large
  unused spanwise default no longer prevents a small solve.

- Reject unknown Ventorum-2D polar options before checking their values.
  Only the flap solver accepts the continuation step.
- Accept `double` and `float` again as batch precision names for float64 and float32.
- Check the Newton tolerance and iteration limit in `finish_angle` and
  `restart_false_branches`.
- Describe the lattice, panel and Fourier memory checks in the solver guide.
- Check the effective surface counts for panel and Fourier solves so a larger
  unused default does not prevent a solve.
- Allow a direct panel solve without a default spanwise count when every
  surface supplies its own count.
- Include the additional eigenvalue work matrix in the Fourier memory check.
- Check the real lattice size after the automatic chordwise count, also for a cached lattice.
- Keep the base flight condition of static, rate, height and dynamic derivatives
  when the caller reuses the input.
- Reuse section designations and unchanged shape files in the lattice cache.
- Use the projected main-wing aspect ratio for trust in the 3D panel solver
  and viscous coupling. Keep coefficient references unchanged.
- Match viscous panel states to the input conditions before returning the
  results with their own copies.
- Keep the main-wing aspect ratio when a rigid transform moves the lattice.
- Include profile drag in control derivatives when it occurs only on a step.
- Give the peak Mach time in seconds as `peak_local_mach_time_s` in the
  indicial response agent tool.
- Give the actual step amplitude in the float32 indicial response note.
- Describe the dispatch field `profile` as a boolean in both guides.
- Report whether a machine profile was active in each 3D panel dispatch record.
- Keep library paths out of GPU availability messages. Give the exception type.
- Report positive zero for rounded airfoil moment reference coordinates.
- Use the same ground input for the 3D panel solve and its result. A bank
  angle near a rounding boundary could prevent a configuration lookup.
- Check the size of the 3D panel mesh before dense assembly, including
  surface counts, control panels, tips and symmetry.
- Include the quadrature matrices and sine tables in the Fourier memory
  check for the selected term count.
- Use the free-air chordwise default in the automatic lattice size check.
- Refuse a single chordwise panel on the 3D panel path. Stop the SciPy
  solve on a zero pivot before it returns non-finite strengths.
- Check settings and the moment reference point on direct 3D panel calls.
- Keep the pressure force and moment coefficients when the reference
  force is positive and very small.
- Clarify the round-off agreement of cached ground solves with GMRES.
- Refuse a panel kind count that differs from the surface panel count.
- Describe the 3D trailing-edge length used for the Trefftz node core.
- Report the device and precision in each 3D panel result so that trim
  applies the float32 tolerance floor on the GPU.
- Include the PyTorch work tensors in the panel GPU memory estimate.
- Update the far-field yaw damping values for the current Trefftz rule.
- Give the default lift bias from the chordwise panel rule in both manuals.
- Keep a copy of the solved flight condition in each result. A later
  change to the input no longer changes the moment axes or the summary.
- Use the projected main wing for the aspect ratio in lattice and Fourier
  trust checks. Keep the user references for coefficients and span efficiency.
- Check the Fourier station lift and effective angle against each local
  polar. Warn when the fitted lift law extends past stall or the table.
- Integrate Fourier profile drag, its moments and the section moment
  across changes in the tabulated law between wing sections.
- Include the stated Mach number and the correction status in agent
  condition records.
- Reject invalid section outlines before the lattice uses their mean lines.
- Use section coordinates in lattice cache keys so changes to a shape
  file take effect on the next solve.
- Blend linear and tabulated sections on the table angles along the span.
- Keep the mean-line boundary condition in planform gradients for
  symmetric sections with a flat mean line.
- Explain that the strip angles on a mean line use the polar zero-lift angle.
- Correct the description of round-off with the 3D panel ground solver cache.
- Give the measured difference in induced drag of rectangular wings at
  equal lift with the aspect ratios of the comparison.
- Keep the bank angle and stated Mach number in each Fourier sweep result.
- Reject repeated section span fractions before the Fourier sweep check.
- Accept a single angle in a direct Fourier sweep.
- Check instance inputs before type conversion. Check all instance objects
  and worker settings before parallel execution.
- Report GPU pipeline availability and the reason for a CPU fallback
  separately from GPU detection. Warn once when `VENTORUM_DEVICE=gpu`
  requests an unavailable GPU.
- Report an active profile as a boolean in CPU and GPU lattice dispatch
  records. Return only the profile file name from the tuning tool.
- Refuse tuning when `VENTORUM_DISABLE_AUTOTUNE` prevents candidate
  settings from taking effect.
- Describe the loaded profile and its Ventorum version in the machine
  report. Flag a newer file. Include detected GPUs in new profiles and
  warn if a cost model belongs to a different GPU.
- Correct the tuning duration guidance and remove the fixed speed ratio
  for quick runs. Explain when tuning blocks the agent server.
- Document profile schema 4 and the panel cost model. Include the bound
  rings, image work and both LU factorisations in the agent work estimate.
- Correct the float32 guidance for large lattices and sweeps. Explain why
  a CPU restart past maximum lift can depend on the GPU precision.
- Correct the panel plane tolerance and the GPU lattice cache estimate.
  Document `VENTORUM_GPU_KERNELS`, optional Warp kernels and the GPU
  choices that are independent of the CPU setting.
- Record the macOS limits for XFOIL paths, memory checks, Accelerate,
  core types, PyTorch wheels and the polar cache.
- Keep the cached free-air LU factors and give each 2D case private pivot
  indices. Concurrent polar calls now give the sequential values.
- Refuse a singular trial in a float32 viscous batch. Keep the residual of
  a failed case and continue the other cases.
- Run the requested XFOIL angles and match the printed angles before
  clipping the range. Check fractional grids with XFOIL and the test double.
- Mark intervals across failed XFOIL angles on fresh and cached polars.
- Check coordinate files before starting XFOIL. Use short local file names
  and report a missing polar file separately from a convergence failure.
- Map section points to unit chord without rotation in the XFOIL source.
- Check XFOIL source conditions, angle dimensions and solver options before
  a run. Accept coordinate file paths as Path objects and document the sweep.
- Include the XFOIL runner revision in the polar cache key.
- Report invalid polar archives with a ValueError that names the file.
- Store numpy values in polar table metadata as plain JSON values.
- Refuse multidimensional table axes and invalid source return types.
- Explain how an empty table slice affects viscous coupling.
- Keep the airfoil tool wake and transition fractions in section chords.
  Check the physical wake length in single, flapped and batch solves.
- Set the airfoil polar defaults from the normalized section before
  repaneling. Check the tool against the viscous solver.
- State the iteration limit per Newton solve in the airfoil tool and guide.
- Read airfoil polar warnings from the solver rows so concurrent calls
  keep their own warnings and leave the process warning settings intact.
- Use the precision of each solve for the numerical error bars. Apply a
  float32 round-off floor and identify mixed precision.
- Check surface panel counts and use the main surface refinement ratios
  when all surfaces override the spanwise count. Flag repeated meshes.
- Validate error-bar inputs before mesh construction. Require three values
  and three panel counts for a coefficient bar.
- Limit the convergence warning to the three levels of the bar.
- Export non-finite input variance shares as JSON null.
- Describe the method used for each convergence state.
- Document the directional panel bar states and the order of the levels.
- Check error-bar coverage with the default spacing and test float32 bars.
- Show narrow intervals in summaries. Document the automatic solver and
  the spanwise error bar of the 3D panel solver.
- Accept different surface mesh overrides when both error-bar layers
  describe the same physical geometry.
- Exclude the profile-drag moment for free-flight trim and the incidence
  step response for every moment reference, so that the steady force and
  moment describe one load.
- Include hinge and intermediate chordwise nodes in each tip clearance.
- Include profile drag in static drag derivatives when it occurs only
  at a stepped condition.
- Explain the amplification of float32 round-off in indicial responses.
- Give the gust velocity and the time of peak local Mach number unit
  suffixes in single and batch time-response and free-flight tool results.
- Use the example incidence for the starting and steady lift coefficients
  in the free-flight guide.

- Check transition and Newton settings before 2D viscous solves and polar
  cache lookups. Reject invalid batch precision and flap steps.
- Check station data, Reynolds numbers and initial momentum thickness before
  a direct boundary-layer march.
- Clarify the 2D lift definitions, the meaning of separation flags after a
  failed solve, batch execution and the laminar Newton step limit. Correct
  the sources of the shear-stress lag equation and wake initialization.
- Check both stagnation similarity Jacobians, the flap iteration count and
  independent reference values for the boundary-layer closures.
- Add polar section moments to each CPU and GPU time step when the strip has
  no geometric camber. Free-flight trim and marching loads use the same term.
- Match moving control geometry and velocities to the lattice builder at
  transition seals between controls with different hinge fractions.
- Clear stationary ground-image load caches when a time step is restored,
  including the mean-pose trim probe in frozen free flight.
- State the mean-attitude moment axes of harmonic incidence derivatives and
  their roll and yaw offsets from derivatives on moving body axes.
- State the free-air body-wake limit of harmonic pitch and plunge responses
  and add the limit to the result notes.
- Use a one-sided callable rate at the last time sample and report callable
  failures as input errors with the input name and time.
- Refuse a time march before allocation when its persistent wake buffers
  exceed the documented memory limit.
- Raise `GroundStrikeError` for a mean geometry in the ground in both single
  and batch time-response calls.
- Return the finite zero-frequency pure pitch response using the same
  heave-rate limit as the dynamic derivatives.
- Correct the free-air height axis in the shear guide and docstring.
- Name the existing GPU ring kernels in the kernel module docstrings.
- Count packed core-radius squares in the wake cache memory limit.
- State that unsteady loads and their steady metadata use no compressibility
  correction in the warning about a stated Mach number that differs from speed.
- Viscous section-mode VLM keeps the Glauert flap shift once. A thin-airfoil
  polar preserves the inviscid lift with one chordwise panel.
- Viscous chordwise VLM adds only the polar moment departure from the
  thin-airfoil flap moment already in the lattice forces.
- Panel strip induced angles include local incidence, twist and onset from
  body rates.
- Panel meshes refuse clockwise sections and coordinates without a unit-chord
  leading-edge and trailing-edge reference.
- Control gradients resolve the automatic solver before a neutral-control join.
- Ground-effect gradients use the same free-stream wake as the production solve
  when the body-wake option is replaced.
- Repeated surface names now give a clear gradient scope error before the solve.
- Viscous VLM at nonzero Mach reports the missing section compressibility rule
  in a runtime warning and the result trust notes. The coupling model is unchanged.
- Viscous panel polars use partial control deflections at sealed transition strips.
- With body rates the viscous panel residual, its response, polar Reynolds number, profile drag
  and section moment use the local strip onset speed and dynamic pressure.
- Proportional panel meshes give their actual strip counts to the trust error model.
- Panel cache documentation states round-off agreement for ground GMRES solves.
- Panel backend and ground-solver descriptions match the implementation.
  Pressure-Kutta warnings give the actual completed iteration count.
- Triangle doublet potentials skip the collapsed second triangle near a closing
  edge in NumPy, Numba, PyTorch and Warp. Equivalent repeated-corner layouts use
  the same triangle projection frame.
- `mesh_aircraft(half=True)` refuses one-sided surfaces before it builds a mixed mesh.
- Panel control geometry documentation allows a rotated trailing edge aft of unit chord.
- Gradient solve-count and factorization descriptions match the implementation.
  Coupling warnings give the actual completed iteration count. The panel coupling
  docstring identifies the result keys that belong to lattice models only.
- Refuse clockwise user sections and repeated consecutive points before 2D
  panel assembly. Keep an explicit internal path for mathematical image bodies.
- Select the boundary-layer march start for each batch row, on CPU and GPU.
- Refuse invalid wake counts and lengths at every viscous 2D entry point.
- Refuse non-finite viscous 2D angles and ground heights before assembly.
- Refuse leading-edge sweep near 90 deg and solver counts whose estimated
  dense influence matrix exceeds the stated memory limit.
- Keep missing source angles as NaN in polar tables. Use an absolute angle
  match tolerance instead of a fraction of the requested angle spacing.
- Keep an empty source polar as a NaN table slice.
- Refuse inconsistent Lednicer counts unless the points form a valid Selig
  section. Keep Selig sections whose first point resembles a counts line.
- Resolve relative coordinate paths before the external airfoil process starts.
- Preserve the fitted lift slope when a section flap shifts a tabulated polar
  without a zero-lift crossing.
- Refuse conflicting flight-condition shorthand in solver instances.
- Budget ground-effect trim for the largest chordwise count of any pass.
- Warn when an atomic polar-cache replacement fails and keep the solved polar.
- Mark unsolved stagnation-node momentum thickness and flat-plate leading-edge
  skin friction as NaN.
- Refresh the 2D cache revision. Document the march acceptance tolerance and
  the two trailing-edge extrapolation rows in the node index.
- Report a singular batch host warm start as a failed angle.
- Accept odd requested panel counts for NACA section polars.
- Refuse one-angle polars for interpolation. Keep single-angle source records
  available to polar builders.
- Place a flap hinge at the specified fraction of the section's own chord.
- Preserve circulation lift when a section flap shifts a tabulated polar.
- Check parallel worker requests before early returns. Reject invalid tuned
  counts and divide kernel threads among the active workers.
- Mark direct instance analyses and sweeps as completed for case selection.
- Return the same polar row for repeated requests of the same angle.
- Name time-response and free-flight control histories with radian units.
- Use the shared control-deflection limit in the trim solver.

- `time_response`, `time_response_batch`, `indicial_response`, `free_flight` and
  `free_flight_batch` refuse a commanded control deflection above the limit of a built
  deflection (30 deg, `MAX_CONTROL_DEFLECTION_DEG` of `ventorum.geometry.controls`) with
  `InputError`. The check covers each physical control of the commanded name; an increment
  input is checked after its addition to the built deflection, and a state-dependent
  free-flight command when it is evaluated. Before, only the shape and the finiteness of a
  command were checked, so a 31 deg or a 180 deg command gave loads with a HIGH trust
  rating.

- `dynamic_derivatives`, `time_response`, `indicial_response`, `free_flight` and their batch
  variants solve their steady metadata (base state, free-flight steady imbalance, indicial
  steady limits) without a compressibility correction when `condition.mach` is stated, as
  their incompressible loads do. Before, a stated subcritical Mach number changed the
  steady base and trim (2 % of the base CL at Mach 0.25) but not the marched or harmonic
  loads, and in ground effect these tools raised `ValidityError`. The trust checks keep
  the stated Mach number.

- `AirfoilShape.max_thickness` and `AirfoilShape.max_camber` search over the chord of the
  section (leading edge to trailing edge of its reference geometry) and give the station
  as a chord fraction from the leading edge. Before, they searched x in [0, 1] of the
  stored frame, so a section moved along x gave (0, 0). The values of a section with its
  leading edge at the origin and a unit chord do not change.

- The steady force and moment imbalance of `free_flight` and `free_flight_batch` are right
  when two physical controls on one surface share a name and have different built
  deflections. Before, the steady trim kept one built deflection per surface and name, so
  the result depended on the list order (87 N in one case), and a command could give the
  steady loads of the built geometry although one control changed.
- The viscous vortex-lattice and lifting-line couplings use the local onset speed of each
  strip with body rates, as the reported strip `Cl` does (`2 Gamma / (|U_qc| c)`). The
  residual, the correction response, the Reynolds number of the polar and the output now
  use the same onset. Before, the residual used the free-stream speed, so with a yaw rate
  the reported `Cl` differed from the polar lift at the reported `alpha_eff` by up to about
  9 % in a test case, although the coupling had converged. Results without body rates do
  not change. This changes the viscous lattice results with body rates.

- The viscous 3D panel coupling gives each strip of a one-sided `mirror_y` surface its own
  panels, area, 2D section reference and polar. The panel strips of such a surface run from
  the root to the tip and the lattice strips from the tip to the root; the coupling paired
  them in the wrong order. Before, the exact mirror image of a one-sided wing changed CL,
  CDi, Cm, Cl and Cn (Cl by about 0.016 in a test case) and reported the effective angles in
  the wrong strip order. Now the mirror gives the reflected result to round-off.

- The viscous 3D panel coupling uses the full mesh when a polar dict gives a strip and
  its mirror strip different polars. Before, the automatic symmetry chose the half mesh
  from the geometry and the flight condition only, and the left strips silently got the
  polars of the right strips (CL 0.386 instead of 0.287 in a test case). The vortex-lattice
  and lifting-line couplings already used the full system in this case.

- The viscous 3D panel coupling (`solve_viscous(..., model="panel3d")`) adds the moment
  of the profile-drag force to `Cl`, `Cm` and `Cn`. The force of each strip acts along the
  free stream at the strip quarter chord, as in the lattice loads. Before, the profile drag
  changed `CDp` only, so a moment reference point away from the quarter-chord line or an
  unequal drag on the two wing halves gave wrong moments. `SpanwiseResult.Cd_profile` now
  holds the strip profile drag; it was None. This changes the moments of viscous panel
  results with profile drag.

- `time_response` and the other time marches give the right loads when two physical
  controls on one surface share a name and have different built deflections. Before, the
  last control in the list set the baseline of both, so the result depended on the order.

- The agent work estimate of a harmonic call in ground effect includes the image work
  that grows with the chordwise panel count. It was up to 10 % below the counted work for a
  short wake, so a call near the work budget could pass with an understated cost.

- `read_airfoil` reads a named Selig file whose first point has both coordinates
  above 1 (a shifted section written by `write_selig`). Before, it took that point for
  Lednicer counts and refused the file.

- The AVL output parsers of the validation tools refuse a number with an incomplete
  exponent (for example `1.234E-` in a truncated file). Before, they read its first digits.

- Blending two tabulated polars whose angles are Python lists no longer fails.
  The VLM, linear and Fourier solves of a wing with different root and tip tables
  failed with an `AttributeError`; list and array tables now give the same results.

- The 2D inviscid panel solver refuses a NaN or infinite angle, ground height or
  ground pivot with a `ValueError`. Before, it gave NaN coefficients with no error or
  warning.

- The trust score of a steady solve with body rates applies the Mach rule to the
  largest local onset speed (free stream and rotation). A yaw or roll rate can raise
  the local Mach number above 0.3 while the free stream is below it; such a case got
  a HIGH rating and no warning. The lattice solvers take the largest speed over the
  leading and trailing edges, so a pitch rate is included too.

- The Fourier lifting line gives the rolling and yawing moments about a moment
  reference point off the plane of symmetry (they were zero), and its moments
  include the profile drag at the quarter chord along the free stream (Cm left it
  out). The results agree with the linear lifting line.

- The float32 check of the batched 3D panel conditions on the GPU compares each
  scalar coefficient on the scale of the largest force or moment coefficient. A
  coefficient that passes through zero no longer gets a bound below float32 rounding.

- Tests compare float array reference moments within round-off bounds across
  platforms. Array structure, discrete values and lattice metadata stay exact.
  The neutral-control gradient check accounts for finite-difference round-off.

- RESULT CHANGE. Seal a shared vortex-lattice edge between two deflected
  controls. The open slit there did not converge with the mesh. The edge uses
  fixed hinges: the mean of the two hinge fractions at a shared node, and the
  hinge of each neighbour at the ends of a single gap strip. The hinges and
  rotation axes do not switch when a deflection passes through zero, so the
  geometry and the gradients are continuous. This also changes the neutral
  seal next to a control with a different hinge. The change is small on
  converged spanwise meshes and larger on coarse ones. Resolved gaps
  retain their previous treatment. The seal does not model flow through a
  physical slot.
- History stall checks exclude the strips beside unresolved open control slits and name those strips in one
  trust note. The other strips remain checked. Stored loads and steady results are unchanged.
- RESULT CHANGE. Seal the vortex-lattice side edge between a deflected control and a control
  at zero deflection with the control join field. The neutral control keeps its chordwise
  and hinge nodes. Edges between two deflected controls keep their open-slit treatment.
- Two controls whose gap or hinge positions differ only by round-off no longer make the lattice build search
  without end; such a pair counts as touching (gap) or as one hinge. The advice searches are bounded.
- When the stall check of a time history lowers the trust score, the uncertainty bands now follow the new score.
- The wake core cache of the time march keeps only the full wake chunks and the partial chunk of the current
  step, under the byte cap of the module caches. Before, a long march on a mesh with several surfaces could
  hold a large amount of memory.

- Trust change only: `time_response`, `free_flight`, their batch variants and `indicial_response` apply the steady
  section-stall limits to the worst stored time step and name its time; coefficients are unchanged.
- A control gap that closes on the spanwise mesh now gives a note and a `RuntimeWarning` with
  both control names, the input gap and a computed panel count that resolves it with the same spacing.
- Panel mesh studies count the solved pressure panels, including the closed surface.
- System-matrix diagnostics refuse panel3d when its matrix is not available. Mesh studies report
  an unknown condition number instead of the lifting-line condition number.
- Flapped 2D viscous results count failed angle attempts and all Newton attempts of cold deflection steps.
- A malformed thread count in the machine profile (for example `"many"`, infinity, NaN or a boolean in
  `settings.single.<class>.threads` or `settings.batch_threads`) stopped a valid solve with `ValueError` or
  `OverflowError`. It now gives one warning and the default (all cores), as the worker counts of the profile
  already did. Valid counts are unchanged.
- `hinge_moments`: look up each control by the index of its surface in the aircraft (`surface_index` in
  `lattice.control_info`), not by the surface name. Before, when two surfaces shared a name (such as the
  default `"Wing"`), a control on the later surface took the strips and hinge geometry of the first surface
  with that name. The strip-jump diagnostic of the trust score on a cambered mean-line lattice had the same
  defect (it left out the strips of the wrong control surface), and so had the built deflection of a moving
  control in the time-domain solver (an absolute input then subtracted the deflection of the other surface). With
  distinct surface names, every hinge
  moment and trust value is bit-identical.
- Add the airfoil, 2D panel, boundary-layer, viscous, 3D panel, unsteady and MDO
  subpackages to the API reference. Fix docstring markup and duplicate object entries.
- Refuse invalid physical values, mesh options, polar tables, helper inputs and solver boolean settings before calculation. Keep valid calculations unchanged.
- RESULT CHANGE. The harmonic far-wake tail uses a graded real segment for
  targets just upstream of its start, on CPU and GPU. This removes the large
  contour error in short-wake wing-tail dynamic derivatives. Other upstream
  pairs and the displaced steady tail retain their existing paths.
- Aircraft JSON preserves the optional reference geometry of an airfoil shape. Old files still load.
- The XFOIL polar cache separates executables by their resolved paths, including builds with the same banner.
- XFOIL sweeps from zero request both end angles when the step does not reach them.
- Flat-plate skin friction refuses undefined turbulent evaluations, including roughness cutoffs.
- Parasite drag applies the flight-condition Mach scope check.
- Nonlinear convergence plots label the normalized residual and start at iteration zero.
- Component drag plots use the stored strip chord for profile drag, including surfaces with negative lift.
- Span-loading root moments use the actual root of mirrored surfaces.
- Span-loading plots and dashboards use solved stability-axis strip loads and the solver total lift.
- Span-distribution plots use one reference half-span for every surface.
- Geometry and planform plots draw the discretized leading and trailing edges.
- Polar-table NPZ export returns the path of the file that was written, including an appended extension.
- Ground-effect pressure plots label body-frame coordinates in metres.
- Input error bars check the dimensionless correlation matrix, so an independent uncertainty with
  different units cannot hide invalid correlations. A propagated variance that is negative beyond
  round-off is refused.
- Error-bar combination refuses different flight conditions or geometries (the meshes of the layers may differ). Each layer
  keeps a snapshot of its case and the refusal names the part that differs.
- Input and numerical error bars refuse production solves that did not converge. This includes
  central-difference perturbations and every mesh level. The fallback for unsupported adjoint
  configurations stays available.
- `ventorum_airfoil_polar` keeps the validity warnings of the 2D viscous solver in its payload (for example a
  converged angle on a probable false branch with too little circulation). Before, the payload had an empty
  warning list and a tool client did not see the warning.
- `ventorum_batch_evaluate` ranks the candidates by the unrounded objective. Before, rounded values could tie
  and leave the winner to the input order.
- The Gemini schema text of the control maps of the time-domain tools says that the waveform key `kind` is
  required.
- RESULT CHANGE (strip moments on non-parallelogram panels). The 3D panel solver uses the panel
  area centroid for each strip force arm. Strip pitching moments now rebuild the total pitching
  moment. Total loads do not change.
- The low-level 3D panel solver uses the full mesh for roll or yaw rates about a reference point
  outside the symmetry plane. The pressures and loads now include both onset symmetries.
- The 3D panel wake check tests edges in both directions and includes coplanar overlap. It now
  refuses a narrow wake that passes through the interiors of another component's panels.
- Trust score: the fixed stall limits apply to each strip whose polar has no stall limit for its lift
  sign. A positive stall limit no longer disables the fallback for negative lift.
- Trust score: an absent optional section array on one surface or case no longer hides non-finite
  values in that field on another surface or case. The warning names the affected surface and field.
- The derivative matrix includes the control-step geometries when it selects the shared automatic
  chordwise count. The agent tool uses the same probes for its mesh and work limits. Near the ground,
  the matrix control column now agrees with the standalone control derivative on that mesh.
- Trim keeps both Jacobian samples inside a narrow alpha interval and uses their actual separation.
  A stencil outside the interval no longer causes a false ground-strike stop. Full-width stencils
  keep their previous arithmetic.
- The time-domain and free-flight solvers recover from GPU out-of-memory errors during the march.
  They release device buffers and restart the march for one retry. After a second error, they
  restart on the CPU in float64 and report the fallback in the warning and result notes.
- The harmonic solver rebuilds its matrices, mean state, loaded terms and zero-frequency limits
  on the CPU after two solve-stage GPU out-of-memory errors. A float32 GPU solve now falls back
  to CPU float64 data as reported by the result precision.
- The cambered-plate ground reference also checks its panel edges, so a plate whose trailing edge is below the
  ground is refused instead of solved. The report comparator no longer accepts a finite number replaced by an
  overflowed one (1e309).
- An instance summary gives the solver and panel count of the last single run, not the configured ones, when
  `analyze` ran with its own settings. The tuner stores the GPU batch crossover as the first case count where
  the GPU wins (it rounded to the nearest integer), and a quick tuner run passes `quick` to the kernel step.
- RESULT CHANGE (ground-effect cases with `height_ref="te"` and a deflected root control
  on a swept or tapered wing, or an antisymmetric control from the root). `analyze_ground_effect` and
  `place_ground` now place the ground from the actual rotated root trailing-edge node of the lattice (with
  the join-field deflection and the symmetry-plane hinge axis). Before, `_probe_reference` rotated the root point by the nominal control
  deflection about the hinge axis of the right-root strip alone. With `height_ref="qc"`, an antisymmetric
  root control on a symmetric surface also keeps the quarter-chord point when the hinge is ahead of it:
  the root join has zero rotation. Other quarter-chord placements and cases with no control at the root
  stay bit-identical.
- RESULT CHANGE (section-mode hinge moments with non-zero body rates `p`, `q`, `r` only). `hinge_moments` in
  section mode now integrates each strip with its local onset dynamic pressure `q_loc = 0.5 rho |U_qc|^2` at
  the quarter chord, matching the section loads (`Ch` stays referred to free-stream `q`). Before, section-mode
  hinge moments always used the free-stream dynamic pressure. Cases with zero body rates stay bit-identical.
- RESULT CHANGE (two touching chordwise controls that share a boundary strip).
  The lattice now keeps both effective hinge nodes on the shared strip, independent of control list order.
  If two distinct hinges need the same node, it raises `InputError` with both control names, the surface
  name and a chordwise count that gives each hinge its own node. `hinge_moments` now keeps
  each control's own flap panels and evaluates each control's own undeflected mean-surface hinge line on a
  shared strip. Before, `flap_of[s]` kept only the last control in `surf.controls` and `_hinge_line` returned
  the single stored `flap_hinges[s]`, so both controls used the wrong panels or hinge line and depended on
  control list order. Cases with at most one control per strip stay bit-identical.
- RESULT CHANGE (chordwise hinge moments at `Mach > 0` only). `hinge_moments` in chordwise mode now evaluates
  the bound-vortex induced velocity with the Goethert mapping (`loads._near_field_velocity`), matching the
  solve and near-field loads. Before, `_bound_forces` used the incompressible induced velocity with the
  compressible circulation. Cases at `Mach = 0` stay bit-identical.

### Documentation

- Corrected statements that the code does not follow: the README scope (the vortex lattice has a
  compressibility correction; the vortex-ring solvers model unsteady flow) and its list of agent tools and of
  the Irodov rule; the free-air height derivative in the dynamic-derivative table; the trim probe of a steady
  starting wake in the free-flight guide; the solver and the ranges of the Aerosonde example; the sweep
  warning of the stall example; the moment axes of the time-domain and dynamic-derivative agent tools and of
  the perturbed cases of the stability tool; the stale derivative-matrix example output of the agent guide;
  the GPU condition of the CPU LU tuning step; the angle in the mesh-convergence caption of the verification
  report (now taken from the case). The environment-variable reference now lists `VENTORUM_GPU_CACHE_BYTES`.
- Release review: the README lists the 3D panel solver, the 2D viscous section solver and all examples, its
  ground-effect block runs alone, its links are absolute (they also work on a package index page), and the
  install commands quote the extras. The GPU guide lists the 3D panel and vortex-ring solvers. The
  environment reference lists `PYTORCH_NO_CUDA_MEMORY_CACHING`. The package metadata has project URLs,
  Python 3.13 and a description of all methods.
- The parasite-drag theory page had a control character in place of the LaTeX approximation command (from a
  correction in 0.7.2). A new test refuses control characters in tracked text files.
- The lag-entrainment source now names its authors with the initials of the report (J. E. Green and D. J. Weeks),
  and the airfoil overview says that only the hinge treatment "none" returns a copy at a zero flap deflection.
- The verification report and the 2D panel theory page say that the node values next to a sharp trailing edge
  converge to the zero-speed limit far too slowly for the meshes, not that they do not converge.

## [0.7.2] - 2026-12-07

Fixes from a review of the whole package by several reviewers (night of 2026-12-07). Each fix has a regression
test that fails on the old code. The verification report does not change.

### Added

- Release setup: a wheel workflow (source distribution and wheels for Linux and Windows, CPython 3.11 to
  3.13, built with cibuildwheel and tested; manual start or a version tag; no upload step), a Read the Docs
  configuration, `CITATION.cff` and `.zenodo.json`.
- A cross-solver consistency test matrix (wing, wing with tailplane, wing with tailplane and fin; several
  control surfaces; free air and ground effect; steady and unsteady limits, superposition, symmetry, signs,
  refusals at the ground).

### Changed

- The lattice solvers evaluate the trust score of a batch of cases in one call. The trust result of every
  case is bit-identical to the case-by-case evaluation.

### Fixed

- The viscous alpha-correction coupling searches from the interior Cl minimum at negative stall and
  reverses its branch seeds. Mirrored plateau polars now give mirrored branches and the same branch trust factor.
- Airfoil surface properties keep the upper and lower surfaces of the Selig traversal. Unequal node
  sampling on a cambered section no longer swaps the surfaces or reverses the thickness sign.
- The 2D panel solver uses the geometric section chord to classify a trailing-edge gap. Section rotation
  no longer changes the sharp-edge classification near the gap threshold.
- `static_derivatives`, `height_derivatives`, `control_derivatives` and `derivative_matrix` refuse
  `solver_type="panel3d"` with a `ValueError` that names the supported solvers. Before, the first three
  stopped with an internal `AttributeError`, and `control_derivatives` said that the Fourier solver has no
  control surfaces.
- RESULT CHANGE (first time step only). `free_flight`: the first-step rate of a control that depends on the
  state now includes the change through the initial motion. Before, the state was held fixed in the
  difference, so a command such as `2 z(t)` got a zero initial rate while the equivalent time command got the
  correct rate. The difference uses one control snapshot, moves the prescribed degrees of freedom with
  their prescribed accelerations and the time-only controls with their rates. Commands that depend only on
  time do not change.
- Agent tool `ventorum_airfoil_polar`: each requested angle takes the closest solved angle, and a solved
  angle serves one requested angle only. Before, two requested angles closer than 1e-4 deg got the result of
  the first one.
- Agent tool `ventorum_stability_derivatives`: the work budget and the automatic span fit use the shared
  chordwise count of all the cases. Before, a call near a threshold of the automatic count could start its
  solves above the budget.
- `GroundPlane` with a normal that is not a unit vector: the normal is scaled to unit length and the offset
  with it, so the plane stays the same plane. Before, the lattice solvers used the unscaled normal (heights
  and image points scaled by its length) and the 3D panel solver scaled the normal but not the offset (the
  plane moved). A unit normal gives the same bits as before.
- RESULT CHANGE (spanwise results of `mirror_y` surfaces only). 3D panel solver: the strips of a
  `mirror_y` surface (the mirror image of its geometry, position included) now lie at y < 0 and run from the
  left tip to the root, as in the lattice. Before, they kept the +y stations of the unmirrored geometry: wrong
  `y`, wrong quarter-chord arms of `Cm_section` and, with a yaw or roll rate, the strip dynamic pressure of
  the opposite station. The totals do not change.
- `combine_error_bars` refuses a layer 1 and a layer 2 of different solvers (the two results must come
  from the same case).
- Documents: the theory page of the time domain gives the full alpha-step input
  `V_inf cos(beta) lift_direction(alpha) delta_alpha`; the OpenMDAO guide and docstring say that float32 is
  the default precision also on a machine with no GPU.
- RESULT CHANGE (`Cn_trefftz` only). The Trefftz yaw diagnostic `Cn_trefftz` of a symmetric flow was set to 0
  also about a moment reference off the plane y = 0 (vortex lattice, lifting lines and the half mesh of the
  3D panel solver, also its pressure Kutta and viscous paths). It now keeps the arm of the drag: `-y_ref CDi / b_ref` for a symmetric wing. The false
  near-field and far-field note of those cases goes away.
- The ground-effect helpers refuse `solver_type="panel3d"` before the solve with a message that names
  `ventorum.analyze` with `FlightCondition(h=...)`. Before, they solved and then stopped with `KeyError`.
- The Fourier and 3D panel solvers refuse a symmetric surface whose root is off the plane y = 0, as the
  lattice solvers do.
- `analyze_sweep` refuses an `n_panels` or `spacing` argument that differs from the given settings (the
  settings are used), as `analyze` does.
- The ground-strike check of the lattice solvers includes the nodes of the chordwise vortex legs of cambered
  and flapped strips (`a_kink`, `b_kink`). Before, a case with such a node below the ground plane was solved
  instead of refused. The reported clearance and the ground placement do not change.
- RESULT CHANGE (only where the clearance is not monotonic in bank). The bank strike limit of the
  ground-effect analysis is the first contact. Before, the search tested the end of the range first and
  could report no contact up to the limit when a point below the pivot touched the ground at a small bank and
  rose again. Cases with a monotonic clearance keep their value. The search now also includes the nodes of
  the chordwise vortex legs of cambered and flapped strips (RESULT CHANGE for such strips: the limit can be
  smaller), and a narrow contact between whole degrees is found from the closed form of the point heights.
  A reference point below the ground (a high wing over a low reference point) no longer raises an error.
- `Ventorum` instances copy the sweep angles they are given. Before, two instances made from one numpy array
  shared it, so a change of the angles of one instance changed the next solve of the other.
- RESULT CHANGE (polar dicts with different polars on the two halves only). `solve_viscous` solves the
  full system when a strip and its mirror strip get different polars. Before, the automatic symmetry resolved
  the right strips only and used their polars on both halves, with no warning.
- Trust score (ratings and warnings only; no coefficient changes):
  - the viscous alpha-correction coupling rates a case with the sweep of the main surface, as the inviscid
    lattice does (before: the sweep of all surfaces, so an unswept tail made a swept wing look better);
  - the viscous coupling passes the trailing-edge clearance, so a small clearance gives the CDi warning;
  - an aspect ratio of NaN or infinity is treated as undefined (before: a perfect score).
- `Ventorum2DPolarSource` maps each requested angle to the closest solved angle within 1e-6, and a solved
  angle serves one requested angle only. Before, two requested angles closer than the relative tolerance of
  np.isclose got the same row (a duplicate angle and a lost solution).
- `ventorum.reference.analytic3d.prolate_spheroid_coefficients` uses the stable general form near a sphere
  (`|a - b| < 1e-4 max(a, b)`). Before, the closed forms lost precision there (6 % error at a relative axis
  difference of 1e-10, negative coefficients at 1e-12).
- Ground-effect plots use the selected bank or angle of attack for the derivative panels, with the height data needed for the pivot correction. The ground-effect agent tool reports the lowest trust of the Irodov cases in each Irodov row and in the summary. It names lower-trust steps in the notes.
- Input validation refuses non-boolean geometry and control flags, booleans in numeric fields, malformed surface positions, invalid changed Mach numbers, and non-positive or non-integer iteration limits. Direct solver calls apply the same settings checks as `analyze`. Errors name the field and the required form. Valid inputs keep the same results.
- Agent work estimates: the dynamic-derivative estimate counts the work that does not shrink with the wake
  length (bound matrices and mean-state derivatives), and the time-march estimate counts the steady start.
  Before, a very short wake or a one-step steady start could be below the counted work. Some such calls
  are now refused or get a coarser automatic mesh.

### Documentation

- Corrected statements that the code does not follow: the free-air height term of the dynamic derivatives
  (zero only as k -> 0), the fineness trend of the Raymer body form factor, the shoelace area of an open
  trailing edge, the unsteady capability in the solver overview, the GPU dispatch rule and the trust factors
  of the 3D panel method, and the wake-array shapes of a steady starting wake.

## [0.7.1] - 2026-12-07

### Added

- Case batching for the time-domain unsteady solvers: `ventorum.time_response_batch` and `ventorum.free_flight_batch` (plus agent and MCP tools `ventorum_time_response_batch` and `ventorum_free_flight_batch`). Shared inputs and the lattice are validated and built once, and each case runs the exact single-call path (bit-for-bit identical results in case order) in parallel CPU worker threads via `ventorum.utils.parallel` (callables work without pickling) or sequentially on the GPU. An empty case list, unknown key, shared key inside a case, or failed case raises an error naming the case index (no partial list). The agent batch tools apply the work budget to the sum of the single-case estimates.
- Optional steady starting wake for `ventorum.time_response`, `ventorum.free_flight` and their agent tools (`ventorum_time_response`, `ventorum_free_flight`) on CPU and GPU: keywords `initial_wake` (`"impulsive"` default or `"steady"`) and `initial_wake_length` [m] (`initial_wake_length_m` in the agent tools; default `L0 = max(20 * c_ref, 5 * b_ref)` [m], `N0 = ceil(L0 / dx_w)` initial rows). With `"steady"`, the wake holds `N0` steady rows behind the mean pose (with the `t = 0` control deflections and ground images) and the steady bound and wake circulations before step 1; the default `"impulsive"` start does not change existing results. Agent work budgets include the `N0` initial rows, and `notes` and `trust.warnings` record the start type. With `"steady"`, the steady imbalance of `free_flight` is the steady load of the ring march itself at the mean pose (the t = 0 load with the steady starting wake), so minus it as thrust trims the march exactly at t = 0; a small drift from the far end of the finite starting wake remains. A gust that acts at t = 0 is not part of this trim. When the march starts away from the mean pose, the first shed wake row starts at the leading edge of the steady wake, with or without a gust, so the wake is continuous. The agent work budgets count the `N0` rows with the solver wake row length (the mean trailing-edge panel length), also for cosine chordwise spacing.

### Changed

- Ground strike of the vortex rings. The ring lattice extends aft of the trailing edge, so with a deflected flap a ring corner can reach the ground while all lattice nodes are above it; the image model then gives meaningless loads (for example CL = -22). `ventorum.dynamic_derivatives` (harmonic ring solver, CPU and GPU) now raises `GroundStrikeError` for a ring corner or side node at or below the ground plane; before, it used the clearance of the lattice nodes without a message. `time_response`, `indicial_response` and `free_flight` include the ring corners and side nodes in their ground check at every step (an `InputError` before the march, or the ground stop of `free_flight`); before, they checked the lattice nodes only.
- The agent work estimates of the unsteady tools count the real kernel work. `ventorum_dynamic_derivatives` counts the discrete wake (`wake_chords`), the loaded-mean-state wake and load matrices, the control modes, the ground images and the small-frequency probe; before, it counted `(1 + n_k) N^2` only. The time-march tools count the kernel evaluations per wake ring and step, the ground images, the bound influences and the LU factorisations at each step in ground effect or with a control surface; `ventorum_indicial_response` counts two marches. A test counts the kernel evaluations of real calls and checks that each estimate is not below the count (`tests/test_agent_work_counts.py`). Large or ground-effect calls that ran before can now be refused, or get a coarser automatic spanwise mesh (`settings_used.mesh_note` says so).
- RESULT CHANGE. `ventorum.dynamic_derivatives` (and the agent tool `ventorum_dynamic_derivatives`) at a loaded mean state in free air: the pure pitch-rate response comes from the exact combination `H_theta + cos(beta) H_z / (2 i k)` (also in sideslip), which keeps the loaded-mean-state wake terms. Before, it came from a direct solve with a straight wake. A small-amplitude time march of the pure pitch-rate motion agrees with the new values and not with the old ones (`tests/test_pure_pitch_rate_states.py`). `C_q` and `C_alpha_dot` change at all k; the change grows with the mean lift. The `k -> 0` value of `C_q` is the combination at the probe `K_ZERO_PROBE`, so `C_q` is continuous at k = 0. It now differs from the straight-wake `C_q` of `rate_derivatives` by the same wake terms. Unloaded states and ground effect do not change.
- RESULT CHANGE. The agent tools `ventorum_stability_derivatives` and `ventorum_derivative_matrix` use the moment reference `[x_cg_m, y_ref, z_ref]`, with `y_ref` and `z_ref` from `aircraft.ref_point_m`, as the library and the unsteady agent tools do. Before, they set `y_ref = 0`, so with `y_ref != 0` the rolling and yawing moments of the offset reference were lost. Results with `y_ref = 0` do not change.
- RESULT CHANGE (round-off). The GPU time march sums the strip loads in a fixed order, so two GPU runs of the same case give the same bits. Before, the strip sums used atomic adds, and `strip_cl` changed in the last bits (below 1e-15 relative) from run to run. GPU `strip_cl` moves once by one rounding; the six coefficients and the CPU march do not change. No speed change was measured.
- RESULT CHANGE. Harmonic far-wake tail: the real segment behind the tail start is also cut every 2 / kappa, so long segments at high reduced frequency are resolved (relative errors far above 1 at kappa 10 for points 20 m aft of the tail start before). Segments with kappa times length of 2 or less do not change.
- After a release of the GPU data during a time march, a GPU byte count no longer uploads the released state again; lists of device arrays move to the host too; saving, restoring and reading the march state wait for a release from another thread. No result change.
- Documents: the theory pages state when the pure pitch-rate shortcut is used, that the loaded pure pitch-rate solve with a straight wake is used in free air too, that free-air wind shear does not use the bank angle, and they no longer repeat measured test differences by hand.
- RESULT CHANGE. With the automatic device, `time_response`, `indicial_response` and `free_flight` run the time march on the GPU only from 256 bound rings (`GPU_MIN_BOUND_RINGS`) and on the CPU in float64 below. Before, the march work count was compared with the single-solve threshold of the vortex lattice, so almost every march went to the GPU, in float32 with the default precision, although a GPU step has a fixed cost that a small lattice does not recover. Small automatic marches change at the float32 round-off level. `set_device("gpu")` and `set_device("cpu")` do not change.

## [0.7.0] - 2026-12-05

### Changed

- RESULT CHANGE. Harmonic far-wake tail (`dynamic_derivatives`, harmonic solver, CPU and GPU): at points aft of the start of the semi-infinite tail (for example a tailplane more than `wake_chords * c_ref` behind the wing) the real part of the tail integral now has a graded rule around the closest-approach points, and its pad comes from the geometry. Before, one 32-point panel over 1/kappa (500 chords at k = 1e-3) gave a tail velocity 9.6 % wrong, and on a wing-tail layout `Cm_alpha_dot(0)` was -0.53 with the default wake against -4.57 with a long one.
- RESULT CHANGE. `time_response`, `indicial_response`, `free_flight` and `dynamic_derivatives` refuse nonzero body rates `p`, `q`, `r` in the flight condition with `InputError`. The steady base solve used them but the march and the harmonic loads did not. Give a rotation through `motion` or `initial_state`.
- RESULT CHANGE. `indicial_response(kind="alpha")`: the step is the onset change `V_inf cos(beta) lift_direction(alpha) amplitude` at fixed geometry, and the steady values solve the same onset (with the mean ground plane in ground effect) with the forces on the mean wind axes. They are now the long-time limit of the step: before, the CD sign was wrong at a loaded state, Cm was 36 % off at h/c 0.3 and CL was 6.5 % off at 20 deg sideslip.
- RESULT CHANGE. `dynamic_derivatives`: at an unloaded mean state with sideslip, or with bank in ground effect, the pure pitch-rate response uses the direct solve. The shortcut `H_theta + H_z / (2 i k)` does not hold there (about 6 % jump between alpha 0 and 1e-6 deg). `C_h_dot_ground` is defined at beta = 0.
- RESULT CHANGE. `free_flight`: a step that does not reach `coupling_tol` records the state of its last evaluated iterate, so the state, the state-dependent controls and the loads match. A run with all degrees of freedom frozen and state-dependent controls checks the ground clearance at step 0.
- RESULT CHANGE. The agent tools `ventorum_time_response`, `ventorum_indicial_response`, `ventorum_dynamic_derivatives` and `ventorum_free_flight` keep the y coordinate of `aircraft.ref_point_m` (moment reference and centre of gravity `[x_cg_m, y_ref, z_ref]`). Before, y was set to 0.
- RESULT CHANGE. Free-air `wind_shear`: the height is the coordinate along the mean-flight vertical `lift_direction(alpha)` from the geometry origin, not the geometry z. At alpha = 0 nothing changes; ground effect does not change.
- RESULT CHANGE. `free_flight`: when a `controls` value at t = 0 differs from the geometry deflection, the steady imbalance is solved at that value, with a note. The values of `controls` are absolute deflections.
- RESULT CHANGE. `indicial_response(kind="control")` adds the amplitude to the built deflection of each surface with that control name. Before, all surfaces used the built deflection of the first one (round-off change when there is one surface).
- A release of all GPU data (`ventorum.gpu.release`, or the out-of-memory path of another solve) during a GPU time march no longer stops the march with a KeyError: the march state moves to the host and is uploaded again on the next step. The harmonic system registers its GPU data again after such a release.
- Tool texts and documents: the indicial tool runs also on the GPU; the free-flight tool names `steady_imbalance`; `FreeFlightResult.h_m` is the mean-state height; the equations of motion in the time-domain theory page render as block matrices; the agent guide lists the time-domain tools in the mesh-fit scope.

- RESULT CHANGE. `time_response`, `free_flight` and the agent "step" waveform: a callable motion or control with a jump now gets the grid rate of its sampled values next to the jump, as an array input does, and a note gives the times. Before, a jump exactly at a sample time gave a rate of about jump / (2e-7 dt) (a free-flight run then diverged), and a jump between two sample times gave no rate. Smooth callables and continuous callables with a kink (for example a ramp) do not change.
- `free_flight` and the agent tool `ventorum_free_flight` accept `coupling_tol` and `max_subiterations` (defaults 1e-10 and 20, as before). The agent work estimate uses `max_subiterations`.

- RESULT CHANGE. `dynamic_derivatives` and the harmonic vortex-ring solver: frequency-dependent dynamic derivatives at a lifting mean state change because the steady wake (discrete rows, semi-infinite far wake and ground images) now takes the travelling-wave displacement of the prescribed wake instead of moving rigidly with the wing, matching the small-amplitude periodic limit of the time-domain solver. Static `k -> 0` real limits (`CL_alpha`, `Cm_alpha`, `CL_h`, `Cm_h`, `CL_q`, `Cm_q`) and unloaded (`alpha = 0`) results do not change.
- RESULT CHANGE. Fourier solver: the reported aspect ratio and span efficiency use `b_ref` and `S_ref`, as the
  lifting lines do. With a user `b_ref` of 8 m on a 10 m rectangular wing, AR goes from 10.0 to 6.4 and e from
  0.921 to 1.439. CL and CDi do not change.
- RESULT CHANGE. Irodov verdict: when the height slope `CL_h` is below the round-off noise bound of the solve
  precision, the verdict is "not available" with a note. Before, far from the ground (h/c 100 and more in float32)
  the verdict was noise. Nothing changes at h/c 50 or less, or in float64.
- RESULT CHANGE. `derivative_matrix(groups=("static",))` in ground effect uses the static derivatives only, not all
  height cases. A bank step no longer refuses the static columns near the ground; with an automatic chordwise
  count near the ground CL_alpha moves by up to 0.1 % (the count follows the static cases). A static-only result
  has no Irodov diagnostic.
- RESULT CHANGE. With the automatic device, vortex-lattice and linear lifting-line solves with
  `report_condition=True` stay on the CPU, so the condition estimate is given. CL changes at the float32 level.
- RESULT CHANGE. Agent span fit: the automatic spanwise count is also fitted when another surface sets its own
  `n_panels`. Before, such a call was refused above the work budget or got a coarse chordwise count.
- RESULT CHANGE. 3D panel solver: when one surface mesh has no wake control-point fractions (a user mesh), only
  its strips take the midpoint rule in the Trefftz plane; before, all strips did.
- A user `S_ref` more than 100 times larger or smaller than the total planform area is refused with `ValueError`
  (a unit error, for example mm^2 for m^2).
- The Fourier solver accepts a tapered wing with a swept leading edge when the quarter-chord line is unswept.
- `find_optimal` follows the objective (max or min) for every metric; an unknown metric or objective raises
  `ValueError`.
- Strips of the viscous alpha correction beyond the end of a cut polar table are flagged "outside polar table",
  not "post-stall". CL and trust do not change.
- The agent tools size their parallel plan with the solved mesh, and a tuning run and agent tool calls do not run
  at the same time in one process.
- `validation/run_verification.py` exits with 1 when a check fails. `validation/gpu_gate.py` reports skipped tests
  as "skip" (exit code 3, log "GPU gate: INCOMPLETE") and has a timeout for the test step (`--pytest-timeout`).
  `validation/compare_reports.py` sees a change of a round-off residual.
- The tests do not read the tuner profile of the machine; tests of the profile opt in.
- RESULT CHANGE. `wake_alignment="body"` with `mach > 0` maps the body-axis wake into the stretched
  Prandtl-Glauert frame. Before, the solver used a free-stream wake and reported a body wake. AR 8 wing, alpha
  10 deg, Mach 0.3: CL 0.817393 (free-stream wake 0.822167). At a very small Mach the result is the
  incompressible one. Free-stream wake results do not change.
- RESULT CHANGE. The bank derivatives of a ground sweep hold the pivot height (chain rule with the grid height,
  as for alpha). With `height_ref="min"` Cl_phi goes from -0.0338 to -0.0713 (local value -0.0649); with
  `height_ref="te"` it moves by less than 0.1 %; `height_ref="ref"` does not change. A sweep with one height gives the plain fit
  with a warning when the pivot moves by at most 1 % of the clearance, and NaN with a note when it moves more.
- Invalid user input raises `InputError`, a subclass of `ValueError` (exported as `ventorum.InputError`). Code
  that catches `ValueError` still works.

### Added

- GPU time march for the time-domain vortex-ring solvers (`ventorum.time_response`, `ventorum.indicial_response` and `ventorum.free_flight`) in `float64` and `float32` via `ventorum.gpu.ring_kernels` and PyTorch LU, covering free air, flat-ground effect, six-axis motion, moving control surfaces and convected gusts, with device-resident wake buffers for free-flight sub-iterations, automatic work-based device selection, `device` and `precision` result fields, execution and fallback notes, and automatic GPU memory release at the end of a run.
- Public free-body flight interface `ventorum.free_flight` with the result `FreeFlightResult` and the state record `FlightState`, the agent tool `ventorum_free_flight`, the user page `how_to_free_flight`, a free-body section in the time-domain theory chapter and the example `15_free_flight.py`. The result gives the steady imbalance of the mean state: minus this imbalance as a constant thrust trims the mean state (the start of the march is impulsive, so the t = 0 imbalance does not).
- Private free-body flight coupling of the time-domain vortex-ring solver (`ventorum.unsteady.freeflight._solve_free_flight`) with selectable rigid-body degrees of freedom, gravity, body-axes point thrust force and moment, time- and state-dependent control deflections, implicit trapezoidal integration with Aitken dynamic relaxation, and free-flight ground-contact termination.
- Harmonic control-surface deflection mode on CPU and GPU in the harmonic vortex-ring solver (`ventorum.unsteady.harmonic._solve_harmonic_rings`) and `controls=()` keyword on `ventorum.dynamic_derivatives`, returning complex control responses (`H_delta[name]`) and equivalent oscillatory control and control-rate derivatives (`<C>_delta_<name>`, `<C>_delta_dot_<name>`) with their `k -> 0` limits.
- Public time-domain unsteady response (`ventorum.time_response`, `TimeResponseResult`), convected gust and wind-shear fields (`ventorum.unsteady.gusts`: `sharp_edged`, `one_minus_cosine`, `wind_shear`, `linear_shear`, `logarithmic_shear`), and indicial-response helper (`ventorum.indicial_response`, `IndicialResult` for Wagner, Kussner and control steps), with RK4 local-velocity wake convection (ground-parallel projection in ground effect), JSON-safe `to_dict()`, trust and diagnostic notes, agent and MCP tools (`ventorum_time_response`, `ventorum_indicial_response`), user and theory documentation, and `examples/14_time_response.py`.
- Six-axis prescribed rigid-body motion and moving control surfaces (rotating flap ring geometry and ground images about strip hinge axes) in the private time-domain vortex-ring solver (`ventorum.unsteady.timedomain._solve_time_rings`).
- Private prescribed-wake time-domain vortex-ring solver (`ventorum.unsteady.timedomain._solve_time_rings`)
  for rigid-body heave and pitch motions in free air and flat-ground effect; no public interface yet.
- GPU vortex-ring, steady-wake and far-wake tail kernels (`ventorum.gpu.ring_kernels`, NVIDIA Warp and PyTorch)
  and a GPU path for the harmonic vortex-ring solver and `ventorum.dynamic_derivatives` (float64 and float32),
  with device and precision fields, CPU fallback notes and `gpu.release()` support.
- Verification report section V16 for the harmonic vortex-ring lattice and `ventorum.dynamic_derivatives`.
- Public frequency-domain longitudinal dynamic derivatives (`ventorum.dynamic_derivatives`,
  `DynamicDerivativesResult`) from the harmonic vortex-ring lattice solver, in free air and in flat-ground
  effect, with `k -> 0` limits, per-`k` equivalent derivatives, complex responses, stability-axes option,
  JSON-safe `to_dict()`, unsteady trust notes, an agent tool (`ventorum.agent.tools.dynamic_derivatives`
  and MCP tool `ventorum_dynamic_derivatives`), user and theory documentation, and
  `examples/13_dynamic_derivatives.py`.
- GPU memory limit for the lattice cache (default a quarter of the GPU memory, `VENTORUM_GPU_CACHE_BYTES`,
  `gpu.set_cache_limit`), `gpu.release()` (frees both the lattice cache and the GPU entries of the 3D panel cache)
  and `gpu.cache_bytes()`. A solve that runs out of GPU memory falls back to the CPU and adds a result note
  without changing the trust level or the coefficients.
- The kernel cache of a sweep is freed when the sweep ends; a returned result does not keep it.
- Derivative results and the agent derivative tools (`ventorum_stability_derivatives`, `ventorum_derivative_matrix`)
  give `stepped_trust_min` and a note when a stepped case has a lower trust than the base case.

### Fixed

- `transform_lattice` moves the camber frames of a mean-line lattice, so the adjoint of a moved lattice works.
- 3D panel trust takes the spanwise count of the main surface for its mesh warnings.
- `height_derivatives` checks the ground clearance of each case on the solve lattice, not only on the 4-panel
  probe; a note gives a difference of more than 1 %.
- The trailing-edge source of Ventorum-2D and the wake builder of the panel solver take explicit inputs instead of
  guessing them from an array size or an array identity.
- The numpy 2D panel solve and the 3D panel solve with SciPy factors do not import torch any more, so they run
  without torch installed.

### Removed

- The package `ventorum.legacy` (the original solvers and acceleration paths), its tests
  (`tests/test_legacy.py`, `tests/test_legacy_entry_points.py`), its speed script (`validation/legacy_speed.py`)
  and its Cython extension. Its acceleration methods are ported to the verified core or replaced by faster ones,
  and no module of `ventorum` imported it. Some of its solvers had known physics defects.

### Documentation

- The component breakdown plot states that its surface induced drag is the near-field value.
- The ground sweep docstring and the theory page state that CL_alpha and Cl_phi are secant fits.
- The paneling rule of the Ventorum-2D polar source for coordinate input is stated.
- Three formulas of the theory pages had a control character in place of a backslash.
- The 3D panel Trefftz page states the control-point rule as a method choice and gives the measured spanwise
  orders.

## [0.6.2] - 2026-11-17

### Added

- Agent tool `error_bars`: new argument `method="panel3d"` with `panel_settings`. It gives the mesh-error bars of
  the 3D panel solver (chordwise and spanwise refinement, five meshes) for the forces and moments, with the same
  output fields as the lattice case. Only the mesh part is given; model-form error is not implemented. The work
  budget of the panel tool applies to the sum of the five meshes, so the default panel mesh is refused.

### Changed

- RESULT CHANGE. `wake_alignment="body"` together with `mach > 0` is now refused with `ValidityError`. Before, the
  compressibility correction silently used a free-stream wake, while `details["wake_dir"]` and the Trefftz plane used
  the body axis: CL went from 0.791643 (mach None) to 0.796063 (mach 1e-4) for a rectangular wing of aspect ratio 8 at
  10 deg. The free-stream wake with Mach does not change.
- All solver entry points check the flight condition (`solve`, `solve_sweep`, `solve_batch`, `solve_lattice`,
  `alpha_sweep` and the Fourier solver). A zero or negative speed now raises `ValueError` on every path. Before, a
  direct call with `V_inf=-50` gave a result with trust HIGH, and `V_inf=0` gave a ZeroDivisionError. Valid input
  gives the same results.
- OpenMDAO components: with the vortex lattice and an automatic chordwise count, the count is resolved once at setup
  and kept. Before, in ground effect the count could change between evaluations, so the outputs jumped and the
  partials did not show it. Out of ground effect the results do not change.
- `plan_parallel`: a non-finite, boolean or non-numeric count in the machine profile gives the default with one
  warning. Before, it raised an error or gave one worker.

### Fixed

- RESULT CHANGE. Ground-effect sweeps with `height_ref="te"` and a root flap: the sweep chose its chordwise count with
  the ground placed without the flap rotation, so the count could differ from a single solve of the same case (flap
  up, h 0.1: CL -21.9 %). The sweep now places the ground as a single solve does.
- RESULT CHANGE (trust only). The error model and the lifting-line sweep warning take the quarter-chord sweep of the
  main surface. Before, they used the mean over all surfaces: an unswept wing with a 45 deg fin got a sweep of 6.9 deg,
  a predicted lifting-line error of 14.3 % instead of 9.3 % and false sweep warnings. Forces do not change.
- RESULT CHANGE (reference value). The exact Karman-Trefftz lift coefficient takes the chord from the leading edge of
  the smooth section (1D minimisation along the circle), not from the contour points. Before, it depended on the
  number of points. The verification reference values move by about 1.5e-5 relative.
- Viscous alpha correction: a section shape with a stored reference geometry (for example a pre-flapped shape) keeps
  its reference when it goes to Ventorum-2D. Shapes without a stored reference give the same results.
- 3D panel Trefftz plane: a node whose shortest adjacent strip is shorter than 1e-6 of the mean strip length of its
  trace gets a core from the mean strip length, not a near-zero core. Existing meshes give the same results.

### Documentation

- The theory page of the viscous alpha correction states the two alpha frames of the lattice mean line and of a 2D
  source polar (about 0.2 deg for NACA 4412, zero for symmetric sections).
- The 2D viscous model has a known limit against XFOIL at Re 1e6 for NACA 0012 (user guide, solver scope).
- The GPU guide states the warning for an unknown `VENTORUM_DEVICE` or `VENTORUM_GPU_PRECISION`.

## [0.6.1] - 2026-11-17

### Fixed

- RESULT CHANGE. 3D panel solver: the Trefftz-plane trailing vortices are merged per trace node, with
  one core per node (0.01 of the shortest adjacent strip), also for the ground images. Before, each
  strip gave its two vortices a core from its own length, so at a node shared by a narrow and a wide
  strip the two vortices did not cancel. A flapped rectangular wing (flap from 0.3 to 0.7 of the
  span) gave CDi 0.0130, 0.0269 and 0.0209 at 12, 24 and 48 spanwise strips; now 0.0130, 0.0126 and
  0.0126 (VLM 0.0130). Cn_trefftz of an aileron case was 2 times the VLM value; now 3.6 % below it.
  Wings without controls change by less than 1e-3 relative in CDi. CL and Cm do not change.
- RESULT CHANGE. Ventorum-2D polar source: the section goes to unit chord with its leading edge at
  the origin before the solve (translation and scale, no rotation), so `height` is in chords and the
  flap hinge is a fraction of the chord for a section of any size and position, as documented.
  Before, both were read in the units of the coordinates: NACA 4412 at chord 2 and height 0.3 gave
  the result of height 0.15. The viscous alpha-correction coupling gives the unit-chord section to
  every polar source and takes the thickness ratio of its ground-flap note from it. NACA 0012 and
  other sections already at unit chord do not change; cambered NACA sections in ground effect change
  by up to 2e-4 in Cl (their leading edge moves to the origin). Free-air results do not change.
- RESULT CHANGE (trust ratings only). The saw-tooth rule of the trust score measures the steps of
  all surfaces against the largest circulation of the case, on the CPU and the GPU. A surface
  without load (for example a vertical fin at zero sideslip) has round-off circulation and gave a
  false "Spanwise circulation oscillates" warning with the rating LOW: a wing, tail and fin VLM
  sweep had the warning at 14 of 17 angles, now at none. Single-surface results do not change.
  Forces and moments do not change.

## [0.6.0] - 2026-11-16

### Added

- Parasite-drag build-up: new type `ventorum.aero.parasite.BluffComponent` for bluff parts (landing
  gear, struts, fairings), counted as a user-given drag coefficient on a frontal area
  (default relative uncertainty 0.20). `DragComponent` accepts an optional base term
  (`base_area` [m^2] and `cd_base` [-], given together), and `ParasiteDragResult` gives it apart in
  the new field `cd0_base_by_component`. The module has no built-in table of coefficients and no
  base-drag constant. Existing build-ups do not change.
- Verification report: sections V11 to V15 for the 3D panel method (sphere and ellipsoid against exact
  potential flow, thin-wing limit against the vortex lattice, ground images against an explicit mirror
  mesh) and the 2D panel method (Karman-Trefftz section). V1 to V10 do not change. The theory chapters
  name the new sections.

- 3D panel solver: `totals.Cn_trefftz` (it was None), the yawing moment of the Trefftz-plane
  induced drag of the wake strips in stability axes, with the rule of the vortex lattice
  (`Cn > 0` nose right). The single-condition, batch, pressure Kutta and GPU paths fill it; a
  symmetric flow on a half mesh gives 0 exactly. New function
  `ventorum.panel3d.post.compute_trefftz_yawing_moment` and field `PanelResult.Cn_trefftz`. No
  existing value changes. It gives a far-field yaw damping `Cn_r` that does not have the
  coarse-mesh leading-edge error of the near-field value (theory manual, 3D panel envelope).
- 3D panel solver: `totals.CY_farfield` (it was None), the side force of the trailing vortex
  sheet in the Trefftz plane in wind axes, with the rule of the vortex lattice. All paths that
  give `Cn_trefftz` fill it (single condition, CPU and GPU batch, pressure Kutta). New function
  `ventorum.panel3d.post.compute_trefftz_side_force` and field `PanelResult.CY_farfield`.
- Viscous 3D panel coupling (`viscous_panel3d`): `totals.Cn_trefftz` and `totals.CY_farfield`
  (they were None), from the coupled wake strengths; the post-stall branches carry their own
  values.
- 3D panel trust score: the near-field and far-field lateral warning of the lattice
  (`near_far_lateral_warnings`, same floors). The viscous coupling compares the side force
  only, as the lattice coupling. A warning only; no score and no result value changes.
- Trust notes and warnings for the measured mesh-convergence limits (no change of the score and
  of the results). Notes: a vortex-lattice junction of joined surfaces with a fold above 30 deg (a
  winglet); a root fold above 5 deg on the lattice solvers (the near-field CL drifts by a constant
  step per doubling); each lattice result with body rates (mesh-sensitive lateral values); the
  lifting line and the Fourier solver with a tip chord above 0.1 times the largest chord (induced
  drag 4 to 7 % high for rectangular wings); each 3D panel result (the chordwise lift bias of about
  -(55 to 85)/n_chord %, with a pointer to the Richardson estimate); a 3D panel dihedral break above
  5 deg inside a surface. Warnings: the lifting line at a winglet kink above 30 deg; the Fourier
  solver with fewer than 50 terms at aspect ratio above 20. The functions are in
  `ventorum.core.trust` (`lattice_convergence_notes`, `fourier_convergence_notes`,
  `panel3d_convergence_notes`). The theory pages state the limits in their "Envelope" sections,
  and `docs/user/how_to_panel3d.md` shows the Richardson estimate in `n_chord`.
- Section polar gaps: a Ventorum-2D polar with dropped angles keeps a gap mask
  (`TabulatedAirfoil.gap_mask`, one flag per interval of the sorted table, True when the interval
  bridges a dropped angle; `has_gaps`, `in_gap`). A lookup inside a bridged interval gives one
  `RuntimeWarning` per polar. A cached polar gets its mask again from the requested angles; a polar or
  a table file without a mask loads with no mask. The viscous alpha-correction coupling (V1) gives a
  trust note with the number of strips that read a bridged interval, the number of polars with gaps
  and the dropped angles (`last_dropped`). The note has no penalty. Results do not change.
- Section polar gaps of derived polars: `PolarTable.at` gives the interpolated polar a gap mask that marks
  each interval across a dropped (NaN) point; `deflected_airfoil` keeps the mask of its base polar; and
  `blend_tabulated` marks a blend interval when a polar with a weight above 0 bridges it. Before, these
  polars had no mask, so a lookup in a bridged interval gave no warning and the V1 trust note did not
  count it. A polar without a dropped point between kept points still has no mask. Loads do not change;
  a V1 result that reads a table or a deflected or blended polar inside a gap now gets the gap note.
- Ventorum-2D: a wake longer than 1.5 chords (`WAKE_LENGTH_LIMIT`) gives a `UserWarning` and a note in
  the reason of each angle. The far-wake model drives the wake shape factor to 1 about 1.0 to 1.2
  chords behind the trailing edge, so a longer wake does not converge. The solver does not refuse it.
- Viscous alpha-correction coupling (V1) in ground effect: the residual compares circulation lift
  with circulation lift. The strip lift of the lattice is `2 Gamma / (V c)`, but in ground effect the
  `Cl` of a Ventorum-2D polar is the pressure lift (Coulliette and Plotkin 1996), so an ideal
  inviscid ground polar gave a coupled lift that was too low near the ground. `TabulatedAirfoil` has the
  optional `Cl_circulation_data` (methods `Cl_circulation`, `Cl_circulation_slope`), `PolarTable` the
  optional `Cl_circulation` (interpolated like `Cl`, stored in `.npz` files when present), and
  `Ventorum2DPolarSource` stores the circulation lift in its ground polars (a ground cache entry
  without it is solved again). A ground polar without circulation data keeps the old rule and gives a
  trust note. Free-air results and the `model="panel3d"` path do not change.
  `details["strip_circulation_lift"]` marks the strips that read the circulation lift.
- Viscous alpha-correction coupling (V1) in ground effect: the 2D section of a vortex-lattice strip
  has its ground images in the ground line of its section plane, at the section-plane distance
  `h / cos(Gamma_g)` (the 3D panel coupling uses the same line). Before, the images were the 3D
  mirror images, at `2 h cos(Gamma_g)` in the section plane, and a near-vertical fin strip that read a
  ground table had a degenerate section slope. The ground factor of the flap shift uses the same
  images. Planar strips and free-air results do not change.
- Viscous alpha-correction coupling (V1) in ground effect: a strip steeper than 60 deg to the ground
  plane (`STEEP_STRIP_LIMIT_DEG`, a code setting) uses free-air section data and a section relation
  without images, with a trust note. A ground source runs without the height for it. A steep strip
  that only has a ground table is refused with a `ValueError`: give a free-air polar for the surface
  in the polar dict.
- Ventorum-3DP: tuner-chosen CPU LU factorization backend (`cpu_lu`, "scipy" or "torch"). A full tuner run measures SciPy and PyTorch CPU LU at the panel workload sizes and writes the faster backend to the profile. SciPy remains the default without a profile. The PyTorch path uses `torch.linalg.lu_factor` and `torch.linalg.lu_solve` on CPU float64 tensors that share memory with the work matrix where possible. The Krylov ground preconditioner and pressure Kutta accept both factor types. Direct results with SciPy are bit-identical, and results with PyTorch agree to round-off.

- Adjoint gradients and finite-difference check at fixed shared-hinge topology:
  adjoint gradients with node inputs (`gradients`) are defined at a fixed shared-hinge
  topology. The finite-difference check (`check_gradients`) verifies that the perturbed
  lattice preserves the shared-hinge topology of the base configuration before each
  evaluation; when a perturbation changes the shared-hinge topology, `check_gradients`
  raises `GradientScopeError` naming the surfaces, the input and the step, and advises
  a smaller finite-difference step. Helper function `shared_hinge_topology` extracts the
  shared-hinge topology of a lattice using the production matching rule and tolerance.
  `check_gradients` supports an optional `node_step` argument for node directions.

- Ventorum-3DP: trust notes for far-field kernel and outer-strip ground effects, and dihedral root scaling warning. A finite `far_ratio` in ground effect adds a trust note on far-field kernel lift bias (about 1 to 4 %); in free air, the note appears when spanwise panel count exceeds 80. In ground effect with a closed tip, a trust note reports that outermost strip loads are not resolved. When station root thickness scaling exceeds $1/\cos(75^\circ) \approx 3.86$, a `RuntimeWarning` is raised and a trust warning is recorded.

- Viscous alpha-correction coupling (V1): trust warning and `RuntimeWarning` when a thick section polar ($t/c > 0.04$) runs with a flap deflection in ground effect below $h/c = 0.30$. The ground factor $\kappa$ of the flap increment is a thin-airfoil value; for thick sections below $h/c = 0.30$ it can differ by more than 2 % (about 0.1 to 0.2 deg of flap shift). `_section_flap_shift` guards against trailing-edge ground strike, raising `ValueError` when the strip trailing edge is at or below the ground ($h \le 0$).

- Ventorum-2D: `solve_viscous_flapped` solves a section with a deflected plain flap by
  continuation in the deflection (from 0 deg, warm-started steps, halved on a failure), where a
  direct cold solve often fails. Each step has its own work budget, with a total cap; the result
  reports the reached deflection and the step history. `solve_viscous` does not change.

- Viscous alpha-correction coupling for the 3D panel method: `solve_viscous(..., model="panel3d")`
  matches the surface-pressure lift of each spanwise strip to its section polar by rotating the onset on
  the strip's body panels (one factorization for a whole sweep), closes the trailing-edge pressure jump
  with the pressure Kutta condition, takes the section lift lines from a 2D Morino solve of each strip
  section, and adds the viscous section moment and the profile drag from the polar. A half mesh with
  asymmetric flow, a GPU backend and the mesh-error estimate are refused.
- Ventorum-2D in ground effect: `Cl` is the surface pressure lift (inviscid and viscous results), and
  the new field `Cl_circulation` keeps 2 Gamma / c (Coulliette and Plotkin 1996). Free-air results do
  not change. Near the ground the circulation lift was 12 % (h/c 0.2) to 33 % (h/c 0.1) too high.

- Adjoint gradients (`gradients`, `gradient_vjp`, `check_gradients`) of vortex-lattice surfaces whose
  lattice lies on a cambered section mean line: the reference copy builds the same mean-line points
  and normals as the solver (also with geometric flaps, joined surfaces and span-varying sections),
  so the earlier refusal for these surfaces is removed. The input `sections` stays refused for a
  shaped vortex-lattice surface (the mean line, not alpha_L0, sets its boundary condition).

- The lattice solvers add a trust warning on Trefftz induced drag CDi (and drag-derived outputs) when the smallest trailing-edge height above the ground is below 0.15 of the local chord (constant `_CDI_TE_CLEARANCE`). The warning states the clearance and notes the dependence of Trefftz CDi on the height of the far wake.

- Ventorum-3DP, a first version of the three-dimensional panel method (`ventorum.panel3d`,
  solver name `"panel3d"`): low-order constant-strength source and doublet panels with the
  internal Dirichlet condition (Morino and Kuo 1974; Maskew, NASA CR-4023; Katz and Plotkin
  2001). Exact quadrilateral influence kernels with far-field point formulas in numpy, Numba
  and NVIDIA Warp (equal to round-off in float64); closed thick-surface meshes from the
  `LiftingSurface` definition and section shapes (new optional `WingSection.shape`), with
  dihedral, blunt trailing edges, tip closures and deflected plain control surfaces; a
  prescribed wake along the body axis in free air (one factorization serves a whole sweep by
  unit-onset superposition) and along the free stream in ground effect; symmetry folding and
  ground effect by images; the Morino Kutta condition and, as an option, the pressure Kutta
  condition; a GPU solve path (Warp assembly, torch factorization); a mesh-convergence error
  estimate. New `SolverSettings` fields `panel_kutta`, `panel_backend`, `panel_wake_length`,
  `panel_chord_spacing`, `panel_estimate_mesh_error`, `panel_scale_root_thickness` (no effect
  on the other solvers). The root section of a symmetric surface with dihedral (in the plane
  y = 0) has its thickness scaled by 1 / cos(dihedral), so that the thickness normal to the
  local surface equals the section thickness (option `scale_root_thickness` of the mesh
  builders, default on).
- Ventorum-2D, the own airfoil code: `ventorum.airfoil` (shape type, Selig and Lednicer
  readers and writers, NACA 4-digit and 5-digit generators, spline repaneling, plain-flap
  deflection), `ventorum.panel2d` (linear-vorticity panel method with source panels, ground
  effect by images, and a viscous-inviscid solver with a global Newton coupling through the
  mass-defect matrix, also batched with torch) and `ventorum.ibl2d` (two-equation integral
  boundary layer with the closures of Drela and Giles 1987, the lag equation and the e^N
  envelope transition model). Some constants are marked in the theory pages to be checked
  against the paper.
- Section polars: `SectionPolarSource` with an XFOIL source and a Ventorum-2D source (the only
  one with ground effect), a polar cache, and polar tables over Reynolds number, flap
  deflection and ground height (`ventorum.aero.polar_source`, `polar_source_v2d`,
  `polar_cache`, `polar_table`).
- First viscous coupling of the vortex lattice and the linear lifting line with 2D polars by
  angle-of-attack correction (`ventorum.viscous.solve_viscous`), with post-stall branch flags
  and a trust entry. On a vortex-lattice strip with a deflected control the polar is read
  relative to its thin-airfoil model (Glauert flap shift), so that polars that follow
  thin-airfoil theory give the inviscid vortex lattice at the same panel count.
- Parasite-drag build-up (`ventorum.aero.parasite`): flat-plate skin friction with transition
  and roughness, form factors, components with an uncertainty field.
- Agent tools `ventorum_airfoil_geometry` and `ventorum_airfoil_polar` with a work budget;
  the server resolves XFOIL only from its own configuration.
- Exact references: Karman-Trefftz airfoils, sphere and ellipsoid surface velocities.
- 2D plots (`ventorum.visualization.airfoil2d`) and two examples.

### Changed

- Lattice solvers: faster per-case result build of sweeps, with the same values bit for bit.
  The geometry-only convergence notes, sweep values and error-model inputs are computed once per
  lattice; the calibrated error model and the ISA speed of sound keep their last values; the CPU
  batch computes the spanwise statistics of all cases together. On the GPU, the float32 check of
  the direct solve runs after the loads are on the host (no extra wait per batch; a bad case still
  gets the solve again), and a lattice without leg nodes uses a kernel set without the node code.
  The speed of the lattice sweeps is again near the speed of version 0.5.0.
- RESULT CHANGE. 3D panel solver: the Trefftz-plane induced drag and `Cn_trefftz` use the rule of
  the vortex lattice. The normal wash of each wake strip is evaluated at the control-point span
  fraction of the strip (from the spanwise spacing of the mesh builder; 0.5 for a user-built mesh),
  not at the strip midpoint, and each trailing vortex has a core of 0.01 times the length of its own
  strip, not one core from the mean strip length. The same rule applies to the ground images and the
  arms of `Cn_trefftz`. On the cosine-family spacings the midpoint is not the quadrature point of the
  trailing-vortex kernel (Multhopp 1950; Lan 1974): an exact elliptic load gave first order and
  -1.5 % at 40 strips, now second order. On rectangular, tapered and 30 deg swept wings (NACA 0012,
  4 deg) the spanwise order of CDi rises from 0.35 to 0.87 to between 1.17 and 1.49, and CDi at 40 x 40
  rises by 1.9 to 4.3 %. CL, CY, the near-field loads and `CY_farfield` do not change. Verification
  report V13: the zero-thickness CDi now agrees with the vortex lattice to +0.04 % (it was -2.18 %).
  New optional fields `PanelWake.cp_frac` and `PanelMesh.wake_cp_frac`. Three comparison tests with
  the lattice were set with the old rule: the AR 8 wing test compares CL^2 / CDi, the Cn_trefftz
  parity runs on 24 x 24 panels with a 15 % limit (the section thickness gives about +8 % in the
  limit), and the flap convergence test has no CDi trend check.
- RESULT CHANGE. Ground effect: the clearance, the automatic chordwise count, the strike checks and the
  height step use the geometry of the solve (the mean-line lattice when the sections have a shape, and
  the chordwise count of a control). A flat one-panel probe placed an inverted cambered wing too high
  (NACA 4412 inverted at h 0.05 m: lowest point 0.012 m, not 0.05 m; n_chord 32 instead of 20) and let
  a ground strike pass the check. Flat wings do not change. The input-uncertainty height step uses the
  same probe.
- RESULT CHANGE. Control derivatives in ground effect use one chordwise count (the largest automatic
  count) for all stepped cases, as the static derivatives and trim do (CL_delta 5.197 to 5.209 on the
  test case).
- RESULT CHANGE. Agent tool `ventorum_panel_analysis`: `CD` is now the Trefftz-plane CDi (potential
  flow, no profile drag), the pressure integral is `CD_pressure`, and `L_over_D` is CL/CD. Before, CD
  was the pressure drag and L/D used the Trefftz CDi. The always-empty `CDp` key is removed.
- RESULT CHANGE. Trust score: a negative total or profile drag, or a non-finite CL, CY, Cl, Cm, Cn,
  CDi, CDp or CD_total, gives the rating UNRELIABLE; such a lattice or Fourier solve no longer reports
  converged True. All solvers give these totals to the trust score.
- RESULT CHANGE. 3D panel method: the free-air section line of the Morino strip results uses the exact
  lift slope at 0 deg and a Newton root for the zero-lift angle (it used a 0 to 1 deg secant: slope
  0.9 % low and zero-lift angle 0.12 deg off on a NACA 4412).
- RESULT CHANGE. Mesh-convergence study: the observed order uses the fixed-point iteration of Celik et
  al. (2008) for non-constant refinement ratios and the order limits of the error bars; the GCI was below
  the true error at the default levels. The error bars do not change.
- RESULT CHANGE. Ventorum-2D: with several bodies and blunt trailing edges, the gap source of each
  trailing edge uses a branch of its stream function that is continuous on the other bodies (a tandem
  case jumped by about 12 % in Cl when a body crossed the gap strip); single bodies do not change. A
  forced transition upstream of the stagnation point is found after the leading edge, on the right
  surface (a trip at x/c 0.01 at 12 deg acted on the lower surface).
- 3D panel trust: a Morino solve gives a note that its converged flag refers to the linear solve, with
  the trailing-edge pressure jump. No score change. Documented in the theory and user manuals.

- Theory manual: the Ventorum-2D, airfoil, boundary-layer, viscous-coupling and parasite-drag
  pages are now in the table of contents and in the chapter table (they were orphan pages).

- CI: each OS and Python version now has two test jobs that run at the same time. The part
  `main` runs the tests not marked slow, the documentation, the verification reports and the
  examples; the part `slow` runs the tests marked slow. The two parts run the same tests as
  before. The single Windows job took 50 to more than 90 minutes and often reached its limit.

- Agent tools: automatic mesh fit. When the caller sets no spanwise count (no `n_panels` in
  `settings` or on a surface) and a lattice call is above the mesh limit (4000 panels) or the work
  budget, the tools reduce the spanwise strips of all surfaces by the same count and keep the
  chordwise count (also the 16-panel floor with a control). The floor is 4 strips per semi-span
  (16 for `ventorum_error_bars`); only at the floor is an automatic `n_chord` reduced, as before.
  All the cases of one call use one fitted mesh. `settings_used.n_panels` gives the count used and
  `settings_used.mesh_note` gives the strips, the chordwise count and the reason. A count that the
  caller set does not change; such a call above a limit is refused or capped as before. The work
  estimate, the limits and the library do not change. Result change of the agent tools only: an
  aircraft with a control above the mesh limit now keeps 16 chordwise panels with fewer strips
  (before, the automatic `n_chord` was cut to 12 or less), and calls above the work budget with an
  automatic spanwise count (for example the trim of a wing and tail with an elevator) now run on
  fewer strips instead of a refusal.
- Viscous alpha-correction coupling (V1) of the vortex lattice and the lifting line: the Newton
  iteration reads the strip polars together. One vectorised PCHIP evaluation reads all tabulated
  polars with the same angles, and the polars of one condition (for example the ground polars at
  the strip heights) get their interpolation from one shared construction. The values are those of
  the per-strip reads (`TabulatedAirfoil.Cl`, `Cl_slope` and the circulation lift); the results do
  not change. The parity tests are in `tests/test_v1_polar_lookup_parity.py`.
- Trust rating from a calibrated error model. For the lifting line (linear, nonlinear, Fourier),
  the vortex lattice and the 3D panel method, the score and the rating come from a predicted error
  `k * E` (`ventorum.core.trust.predicted_error`), fitted on 1157 known-answer cases against
  converged lifting-surface and panel solutions. The rating is the band of `k * E` (HIGH below 2 %,
  MODERATE below 5 %, LOW below 15 %); the score is a continuous function of `k * E` through the
  score thresholds of the ratings (`error_score`). The model replaces the aspect-ratio and sweep
  rules of the lifting line, the slender-wing rule, the penalties of the coarse spanwise mesh and of
  chordwise panels longer than the ground gap, the chordwise-count rule of the 3D panel method and
  the penalty of its elongated-panel rule (their warnings without a penalty stay where they tell
  the user what to do). The other rules stay as caps (not calibrated). New factor `error_model`;
  the factor `sweep` is removed. `evaluate_aerodynamic_trust` has the new keyword inputs `taper`,
  `n_span` and `controls` (`lattice_error_inputs` reads them from a lattice);
  `panel3d_mesh_checks` has the input `error_model`. Most lifting-line results are now rated LOW
  (for example a rectangular wing of aspect ratio 8: predicted error 10.7 %). The coefficients
  (CL, CD and the others) do not change.
- 3D panel viscous coupling (V1): the polar is read relative to the converged inviscid 2D section
  (defect correction, as in the vortex-lattice coupling). The target lift of a strip is the polar
  lift minus the converged inviscid 2D lift of its cut section (Ventorum-2D, 128 cosine-spaced
  chordwise panels per side, the pitch curve in ground effect) plus the 2D Morino lift of the
  same-mesh cut section, at the viscous angle. The effective angle inverts the nonlinear same-mesh
  lift curve in free air too. A polar equal to the converged inviscid 2D section now gives the
  inviscid 3D panel result at the same mesh (the first-order mesh residual of the section is gone);
  a polar equal to the same-mesh section now gets the mesh-error correction. New details
  `cl_polar`, `cl_section_converged` and `cl_section_mesh`; `cl_viscous` is the target lift. The
  thin-airfoil flap offset is removed from the 3D panel coupling: both references are the flapped
  cut section, so a polar equal to the converged flapped section is the identity (`flap_offset` is
  zero). All 3D panel V1 results change; the vortex-lattice and lifting-line
  couplings do not change.
- Plain-flap section (`deflect_plain_flap`, `AirfoilShape.with_flap`): the hinge treatments "merge"
  and "repanel" (the default) now build the section also at a zero deflection, with a zero rotation.
  The node set then has the hinge node of each surface, as at a small deflection, so the 2D panel
  loads and their derivatives are continuous in the deflection. Before, a zero deflection
  returned the input points for every treatment, against the documentation. "none" keeps that
  behaviour. Results of a flapped section at zero deflection with "merge" or "repanel" change by the
  added node; sections without a flap do not change. `solve_viscous_flapped` still solves the
  input section when the deflection is zero.
- `solve_viscous_flapped` at a zero deflection, and the 0 deg step of its continuation, now solve the
  section of `AirfoilShape.with_flap` at 0 deg. With "repanel" (the default) and "merge" it has the
  hinge node of each surface, so the geometry is continuous in the deflection; "none" keeps the input
  section. Before, these solves used the input section. Results at a zero deflection with "repanel"
  change (NACA 2412, 160 panels, Re 1e6, 0 deg: Cl -1.2e-4 and Cd -1.8e-3 relative); in the sample
  (NACA 2412, deflections 2.5 to 15 deg) the results at a deflection do not change to 10 digits, and
  the 0 deg step needs more Newton iterations (65 instead of 47).
- 3D panel viscous coupling (V1) in ground effect: the effective angle of a strip whose polar holds
  the ground height is the attitude at which the 2D pitch curve of its cut section has the strip
  lift (a bracketed root finder on the curve, with the inversion of the tangent as the start value).
  Before, the coupling used the tangent of the pitch curve at the strip attitude, whose error grows
  away from the attitude (tip strips). 3D panel V1 results in ground effect change (the free-air
  curve is inverted too, see the entry above); the vortex-lattice and lifting-line couplings do
  not change. A strip lift outside the range of the
  attitudes at which the section clears the ground gets the tangent continuation and a trust note.
- Compressibility scope: a stated `FlightCondition.mach` of 0.7 or more is refused with `ValidityError`
  (`MACH_LIMIT_REFUSED`) by `analyze`, the other entry points that validate the flight condition, and
  the lattice solvers. Before, Mach numbers up to just below 1 ran and only the trust score gave a
  warning. From 0.3 to below 0.7 the Prandtl-Glauert correction stays an
  estimate with the trust rating UNRELIABLE. The user manual and the theory page state the scope
  (Mach below 0.3) in one place and no longer say "valid M < 1".
- A stated Mach number above 0 that differs from `V_inf / a` by more than 0.05 (`MACH_SPEED_TOLERANCE`;
  `a` is the ISA speed of sound at the flight-condition density, as in the envelope check of the speed)
  gives a `RuntimeWarning` and a trust note. The correction uses the stated Mach number.
- Ventorum-2D work budgets: `WORK_BUDGET` (250) now counts only the Newton iterations at the angle
  itself. The continuation path from the zero-lift angle has its own budgets: `COLD_START_BUDGET`
  (200) for the cold start at the zero-lift angle and `STEP_BUDGET` (300) for each continuation step
  (`StopRules.cold_start_budget`, `StopRules.step_budget`; `work_budget=0` switches all budgets off).
  Before, one budget of 250 for the whole solve stopped angles that converge: NACA 4412 at Re 1e6 and
  4 deg failed with 281 to 401 generated points in free air and with 161 and 321 to 401 points at
  h/c 2; these cases now converge. A
  failed stage of the path is named in the reason. Angles that converged before give the same
  numbers. `newton_iterations` includes the work of the path, so it can now be above 250. The
  solver revision for result caches is now 2026-10-29.1.
- Vortex lattice: with `n_chord=None` (automatic) and a control on a surface (any deflection,
  zero included, so that control derivatives use one mesh), the automatic chordwise count is at
  least 16 (`CONTROL_MIN_AUTO_N_CHORD`). The flap effectiveness
  converges at first order with `n_chord` (about 40/n_chord % low), so the default 4 panels gave
  about 10 % too little flap lift. The ground rule and `MAX_AUTO_N_CHORD` stay. A user-set count
  from 2 to 15 with a deflected control gets a trust note with the expected error (no score
  change). Cases without a control do not change.
- Ventorum-2D lift in ground effect: `Panel2DResult.Cl` is the surface pressure lift in ground
  effect (`Cl_pressure`, Coulliette and Plotkin 1996, eq. 30). Near a wall the Kutta-Joukowski
  relation does not hold; the circulation lift is 12 % (h/c = 0.2) to 33 % (h/c = 0.1) too high
  for a thin section. A new field `Panel2DResult.Cl_circulation` keeps the circulation lift
  (2 Gamma / c). In free air, `Cl` stays the circulation lift bit for bit. The 2D polar source
  (`Ventorum2DPolarSource`) reports the pressure lift for polars with a ground height.

- Geometric chordwise controls in the vortex lattice (`n_chord >= 2`). The mean surface aft of
  the hinge turns about the hinge axis of each strip edge node, with the moved points in the
  wake, the ground images, the clearance and ground-strike checks and the Trefftz plane. The
  chordwise legs of the panels ahead of the hinge have a node at the hinge point (one extra
  straight segment per leg, in every kernel backend, the GPU pipelines and the gradient
  kernels), so they follow the deflected surface; with straight legs the leg forces made
  the flap slope at incidence too low. A join of 0.2 local chords seals each control side edge (the
  transition of the 3D panel method), so part-span flaps converge with the spanwise mesh. The
  leg-force rules of a lattice with a chordwise control come from the undeflected lattice. The
  results of chordwise controls change, also at zero deflection at the level of the leg-force
  integration; lattices without chordwise controls do not change.
- Vortex lattice on the real mean line of cambered sections. When every section of a surface
  gives a shape (`WingSection.shape`), the lattice points lie on the section mean surface and the
  boundary-condition normals are the normals of that surface (Katz and Plotkin 2001; Coulliette
  and Plotkin 1996 in ground effect), in free air and in ground effect. The section polar
  alpha_L0 and Cm0 then do not enter the boundary condition or the loads (the geometry gives
  them; a warning when the shape and the polar differ by more than 0.5 deg). Surfaces without
  shapes, surfaces with some sections without a shape (with a result note), one chordwise panel
  and the lifting lines keep the turned-normal model; in ground effect a cambered section
  without a shape gets a trust note. Uncambered wings give the same results in bits. Adjoint
  gradients of surfaces with a cambered mean line are refused for now (the gradient chains do
  not yet carry the mean-line offset); symmetric shapes with an uncambered polar keep them.

- The 3D panel solver uses 40 chordwise panels per surface by default (was 20). A mesh-error study of the method found 40 the smallest count for which no test wing gets the mesh warning of the trust score; it costs about 8 times the factorization work and 4 times the matrix memory of 20.
- Ventorum-3DP: the panel solver gives its chordwise panel count (`n_chord`) and its largest
  strip chord to the trust score. The calibrated chordwise rule of the mesh checks and the
  ground rule for chordwise panels longer than the gap now act for the panel method. A result
  with fewer chordwise panels than the warning count, also with the default count, gets the
  chordwise warning (rating MODERATE when no other rule acts).
- Ventorum-3DP mesh: when the root-thickness scaling applies with a first-row dihedral above
  60 deg (factor 1 / cos(dihedral) above 2), the mesh builder issues a `UserWarning` that the
  root section is strongly scaled and that the result needs checking. The factor is not
  capped.
- Ventorum-3DP mesh: the panel mesh builders and the solver factory raise `ValueError`
  when a surface has non-zero node displacements. The message states that the 3D panel method
  does not yet support them, and that the vortex lattice does. Zero or absent displacements
  change nothing.
- Ventorum-3DP mesh-error estimate (`panel_mesh_convergence`, `panel_estimate_mesh_error`):
  the chordwise and the spanwise panel counts are refined separately (three levels each, the
  base mesh first), each with its own Richardson extrapolation, and the error estimate of the
  base mesh is the sum of the two directional estimates (separable error model). The former
  refinement of both counts at once did not converge on thick wings, because the chordwise
  and the spanwise lift errors have opposite signs. The study now solves five meshes (cost
  about 30 base solves at ratio 1.5, before about 142). New `directional_estimate` and
  `MeshErrorEstimate`; `ConvergenceReport.quantities` holds a `MeshErrorEstimate` per
  quantity with the convergence of each direction, and the report has the solved `meshes`.
- Plain flaps: the hinge treatment "repanel" (a spline through the deflected outline with nodes kept at the hinge, the leading edge and the trailing edge) is the default of `deflect_plain_flap` and `AirfoilShape.with_flap`; "none" (the outline as constructed) and "merge" (node removal at the hinge) stay options. A zero deflection returns the section unchanged for every treatment. The 3D panel mesh keeps the outline as constructed. The 2D solver revision is raised, so cached flap polars are computed again.
- `run_xfoil` runs XFOIL headless on every platform: graphics off first (the graphics flag is
  checked), its own temporary folder, no console window on Windows. New options for
  coordinates, transition, panel count, flap (hinge height as a fraction of the thickness) and
  a two-direction sweep; the default sweep stays linear.
- The air viscosity is one constant, `ventorum.core.constants.MU_SL`.
- Ventorum-2D viscous solver (also the batched solver): an angle that does not converge has NaN
  loads (`Cl`, `Cl_pressure`, `Cd`, `Cd_friction`, `Cd_pressure`, `Cm`), NaN transition
  positions and NaN node and wake distributions; its flag, reason, residual and work counters
  stay. Before, it carried the values of its last iterate. The polar source and the agent tool
  already leave such angles out (null in JSON); the Cp plots skip curves without a finite value.
- Ventorum-2D reference chord: by default the distance from the leading edge to the
  trailing-edge midpoint of the section as given (before, the x extent). New argument
  `chord_ref` of `solve_viscous` and `ViscousCase` (it was already in `solve_inviscid`): for a
  flapped section the caller gives the chord of the undeflected section, as in thin-airfoil
  theory and XFOIL; the polar source and the agent tool do. The moment is taken about the
  quarter-chord point of the reference chord (before, the fixed point (0.25, 0)); for a unit
  section with the leading edge at the origin both defaults are the former ones. The results of
  flapped sections change, and those of cambered sections change a little (their x extent is
  not their chord). New functions `ventorum.panel2d.solver.section_chord` and `reference_point`.
- Ventorum-2D reference chord and moment reference point are inputs everywhere: `chord_ref`
  and the new `moment_ref` (a point (x, y) in the section frame) of `solve_inviscid`,
  `solve_viscous`, `ViscousCase` and `build_coupling_system`, options of the Ventorum-2D polar
  source (part of its cache key), and optional inputs of the agent tool
  `ventorum_airfoil_polar` (bounds in the schema; the output states the values used, and
  `ventorum_airfoil_geometry` states the defaults). Explicit values win over everything. The
  former name `x_ref` of `solve_inviscid` stays as an alias of `moment_ref`. When no value is
  given, the defaults come from the reference geometry of the section: the solvers accept an
  `AirfoilShape`, and `AirfoilShape.with_flap` stores the reference geometry of the section
  before the deflection (new `SectionReference`: leading edge, trailing-edge midpoint and
  reference chord; `repanel`, `repanel_cosine`, `normalized` and the factory copy keep it). The
  default moment point and the default pivot are the quarter-chord point on the chord line of
  the reference geometry, 0.25 of the way from the leading edge to the trailing-edge midpoint;
  before, the point was (x_min + c/4, 0). The polar source, the agent tool and the example
  `airfoil_naca_flap.py` give the flapped shape to the solver, so a flapped section uses the
  undeflected chord and its quarter-chord point. Sections with the leading edge at (0, 0) and
  the trailing-edge midpoint at (1, 0) keep their results bit for bit; for other sections the
  moment and, in ground effect, the pivot move to the chord line. A flapped section given as a
  point array uses the chord line of the deflected outline: give the shape or the values.
  `reference_point(body)` has no chord argument now; new `section_reference` and
  `resolve_reference`.
- Ventorum-2D Levenberg-Marquardt fallback: after a fallback step of a Newton solve found no
  decrease of the residual (above the floor of the stagnation stops), the later fallback steps
  of that solve try at most `lm_trials`
  damping values (one linear solve each; default 2, before 12). New option of
  `solve_viscous`, `ViscousCase` and the polar source. Converged angles do not change; failed
  angles need fewer linear solves.
- The 2D solver revision is raised, so cached Ventorum-2D polars are computed again.

### Fixed

- `copy.copy`, `copy.deepcopy` and `SolverResult.clone` of a result share the solver objects in
  `details` (the cached lattice, the loads and the ground plane, the keys in
  `SolverResult.SHARED_DETAILS`) and copy all other data. Before, a copy of a result solved on the
  GPU raised TypeError, because the cached lattice holds device data, and a copy of a CPU result
  copied the full cached lattice. A result whose `details` refers to the result itself (the list of
  post-stall branches) can now be copied; before, the copy raised RecursionError.
- `SolverResult.to_dict` writes all fields of the flight condition: also `rho`, `h`, `phi`, the
  rates `p`, `q`, `r` and `mach`. Before, it wrote only `V_inf`, `alpha` and `beta`, so the dict of a
  ground-effect or rate result did not identify the case.
- `PolarTable` can be copied with `copy.copy` and `copy.deepcopy` and pickled again (for example to
  send it to a process pool). Before, the per-thread store of `last_dropped` raised TypeError. A copy
  starts with `last_dropped` 0. The class docstring no longer lists `last_dropped` as an argument.
- `PolarTable.at`: with an alpha axis that is not in ascending order, the gap mask marked the wrong
  interval, and the real gap gave its bridged value with no warning. The mask now uses the sorted
  axis. The values do not change.
- 2D viscous solver: the rejected trial steps of the Newton iteration and of the start march give no
  numpy RuntimeWarning ("invalid value", "overflow"). Before, one polar gave hundreds of them, and
  they hid the UserWarnings (angle not converged, saw-tooth, transition rule). The handling of a
  residual that is not finite and the values do not change.
- 2D viscous solver: a forced transition point downstream of the last station of a side (for example
  `xtr` 0.998 on a section with a deflected flap, whose trailing edge is at x/c 0.996) gives a
  UserWarning that names the side, the forced x/c and the x/c of the last station. Before, the point
  was dropped silently. The point does not move: that side has free transition, as before.
- `ventorum.analyze`: the shorthand arguments `alpha_deg` and `V_inf` were ignored without a message
  when a `condition` was given, and `n_panels` when `settings` were given. A shorthand value that
  differs from the value of the given object now raises `InputError`. An equal value is accepted.
- Flight condition: only `ventorum.analyze` checked the flight condition. `analyze_sweep`, the
  sweep of a `Ventorum` instance and `LatticeSolver.solve` (vortex lattice and lifting-line solvers)
  accepted a negative speed and gave results with trust HIGH, and a zero speed gave a bare
  ZeroDivisionError. These entry points now apply the same check and raise the same error text.
- 3D panel `check_mesh`: a mesh station next to the end of a control-surface transition can give a
  sliver strip (width ratio near 0.01 to its neighbour), and the check said nothing. The output has
  the new keys `min_strip_width_ratio` and `notes`, with a note when two adjacent strips have a width
  ratio below `SLIVER_STRIP_RATIO` (0.05). The note does not change `valid_panels` or the mesh.
- `check_gradients` in ground effect with an automatic chordwise count: each finite-difference step
  chose the count again, so at a height where the count changes the differences contained a mesh
  change, and the check failed with a wrong "zero reference" reason. All evaluations now use the
  chordwise count of the base lattice.
- Lattice cache: a cached lattice kept the airfoil objects of its first caller. After an in-place
  change of such an airfoil, a new aircraft with the old airfoil values got a cache hit and computed
  with the changed values (for example the profile drag of the changed airfoil), with no warning. The
  cache now keeps its own copies of the strip airfoils. An equal aircraft still gets a cache hit.
  No result changes for an aircraft whose airfoils do not change after the solve.
- Agent tools: `settings_used.surface_mesh` gives the spanwise strips of each surface of the solved
  lattice (`n_panels` per semi-span and `n_strips`); `settings_used.n_panels` was only the settings
  value, also when a surface set its own count. A symmetric surface with `|dihedral_deg|` above 89
  (both halves on y = 0) and two surfaces with the same name are refused with `invalid_input`. A
  size-limit message of a section starts with the argument name (it started with "None"). The MCP
  server accepts a request id that is a number with no fraction part (5.0) and echoes it.
- GPU settings: a lattice cost model of the machine profile with a repeated panel count, or with
  times that are not finite, is ignored with one warning, and the dispatch uses the built-in rule
  (before, the dispatch raised ZeroDivisionError). Profile values of `min_work` and `min_cases`
  that are not finite numbers give the defaults with one warning. An unknown `VENTORUM_DEVICE` or
  `VENTORUM_GPU_PRECISION` value gives a warning (it was ignored silently). The docstring of the
  `"auto"` precision says that it is the precision stored in the profile, else float32.
- Tests: eight GPU test cases have the `gpu` marker, so the GPU gate runs them, and a new test
  checks the marker of every test that skips without CUDA. The induced-drag check of the
  elliptic-wing test compares with the closed-form value (it compared CDi with itself). The XFOIL
  comparison of the 2D viscous solver fails when fewer than 5 angles have an XFOIL result.
- Examples 04 and 07 say that the default solver is the vortex-lattice method (they said the
  nonlinear lifting line). The computation does not change.
- Polar cache: files are written through a temporary file and `os.replace`, and a cached polar keeps
  its `gap_mask`. The XFOIL version cache is keyed by the resolved executable path. `PolarTable.at`
  keeps `last_dropped` per thread.
- `VentorumCaseManager.find_optimal` ignores NaN cases; `SolverResult` clones and deep copies copy
  `details` deeply; the machine profile is written through a unique temporary file.
- 3D panel `solve_conditions` raises when a condition has no result (the list was shortened and
  shifted).
- Airfoil repaneling warns when it stops above its tolerance; a repeated point gives an
  `AirfoilGeometryError` with its index.
- `karman_trefftz_solution` takes `n_points` and a keyword-only `alpha_deg` (the positional parser could
  swap them); `alpha_for_cl` catches only the expected errors.
- Agent tools: the 3D panel tool notes the airfoil keys it ignores; the profile status accepts the
  schemas that the profile loader accepts.
- Plots: dashboard panel 2 uses the strips of the solve; the Trefftz-plane trace of the wake plot is at
  the Trefftz plane; the Fourier spectrum uses the span of the surface, and the component breakdown
  integrates over the strip widths with the sign of the local induced drag.

- Input checks: a negative `Cd0` or negative values in `Cd_data` are refused; `check_gradients` steps
  `Cd0` forward (second order) near 0.
- Adjoint gradients: the backward-error check scales each row by its right-hand-side terms before they
  cancel, so a wing exactly at its zero-lift angle no longer fails the check.
- Input uncertainty: a speed or density uncertainty with a Mach number set is refused (its Mach
  dependence was missing, so the error bar was zero).
- 3D panel method: a user-built half mesh with root nodes within the mesh-check tolerance (not exactly
  y = 0) is closed at the root (it was open: CL -3.2 %); combined integer codes use int64 (int32 on
  Windows with numpy below 2 wrapped above about 46 000 panels).
- Plots: the span-loading totals sum the strip loads with the symmetry of each surface (they were 2 to
  10 % low; a fin was counted twice); a Fourier result is drawn at its own stations.
- Mesh-convergence study: a given level at or above the reference count gives a warning and a note, and
  no level below the reference raises a ValueError.

- Airfoil data: `TabulatedAirfoil.clone` works with a scalar `Cm_data` (Aircraft.clone, deepcopy and
  every agent tool crashed); a surface position given as a tuple can be cloned and saved.
- Aircraft JSON: the save keeps `Cl_circulation_data` and `gap_mask` and writes strict JSON
  (non-finite numbers as `{"__nonfinite__": ...}`); old files still load.
- Input checks: non-finite airfoil values and a lift slope `a0 <= 0` are refused with a ValueError
  that names the section and the field; a spacing that is not a string gives a ValueError.
- MCP server: a deeply nested JSON line gives a parse error (-32700) and a failing message no longer
  stops the server; an integer too large for a float is `invalid_input`.
- Gemini tool declarations: no object without properties (Gemini rejects the whole tool list); a
  tool without arguments has no `parameters`, and `input_uncertainties.sections` is JSON text that
  the dispatcher decodes. The other client schemas do not change.
- Agent tool `ventorum_mesh_convergence`: without `panel_counts` the reference check uses the levels
  that the study tests (`ref_n_panels` 50 was refused); the work estimate builds the lattice once per
  level.
- Adjoint gradients: the forward check has a force-scale floor (the lift of 1 deg on the thin-airfoil
  slope), so a zero-lift state no longer raises; the 3D panel solver is refused before its solve;
  `gradient_vjp` refuses a seed of the wrong shape; input `"h"` without a height is refused instead of
  dropped.
- GPU batched solve: a singular reference matrix or a NaN residual sends the case to the direct solve
  (which raises for a singular system) instead of returning NaN; a zero pivot of the float32 LU gets the
  float64 solve. GPU nonlinear lifting line: a NaN residual counts as infinite, so a NaN state is never
  reported converged.
- Mesh convergence: a failed condition-number computation warns and stores NaN (only the expected error
  types are caught; the old values 1e12 and 1e6 are gone).
- Ventorum-2D viscous: a section that touches the ground at the zero-lift probe, on the continuation
  path or at the requested angle gives a failed row with a reason (it raised at the first angle below a
  pivot height of about 0.05 chord); converged results do not change. `solve_viscous_batch` warns for each
  angle that did not converge, and equal batch cases no longer share arrays.
- XFOIL polar cache: a coordinate file is keyed by its path and the sha256 of its bytes (an edited file
  returned the old polar; names that differ only in case shared an entry).
- Plots: surface-result colours sit on the strips of the solve (the default plot used cosine spacing,
  up to 1.25 m off in y); sweep plots take the angles from the results (without `alpha_range` the x axis
  was the case index, so the printed slopes were wrong). A Fourier result is refused by the surface plot
  (its stations do not match the lattice strips).

- Boundary-layer march: the step limit of `station_newton` divided 0.5 by a step ratio of exactly
  0 (a zero Newton step from a residual that is not finite) in a branch that `np.where` discards.
  Under `np.errstate(divide="raise")` this raised `FloatingPointError` on some machines. The
  divide now acts only where the limit acts. Results do not change.

- Agent tool `polar_sweep` in ground effect: all angles used the chordwise count of the first
  valid angle (the lowest alpha), so the high angles ran with fewer chordwise panels than the
  automatic rule asks for, while the work estimate and the span fit used the count of each
  angle. All angles now use the largest automatic count over the angles, reduced to the mesh
  limit if needed, and the estimate and the fit use the same mesh. RESULT CHANGE: on a
  rectangular wing of span 4 m at h 0.3 m, n_chord goes from 4 to 11 and CL changes by 0.2 to
  0.6 % (alpha -4 to 12 deg).
- Agent tools: a surface with `node_displacements` keeps the spanwise count of its nodes. The
  automatic span fit changed it, and the call failed.
- 3D panel solver, pressure Kutta option: a Jacobian or residual that is not finite stops the
  iteration with the current state, not converged, instead of an error from the rank test.

- 3D panel solver, pressure Kutta option: the Newton iteration found a singular Jacobian only
  from an exact zero pivot of the LU factorization. With the OpenBLAS kernel of AVX-512 CPUs the
  pivot of an exactly singular Jacobian was about 1e-17, so the solver took a plain Newton step
  and did not count a least-squares step. The test now uses the singular values (numerical
  rank, Golub and Van Loan). A regular Jacobian uses the same solve as before. New regression
  tests in `tests/test_panel3d_kutta.py`.

- Agent tool `polar_sweep`: out of ground effect, the work estimate used the default of 4
  chordwise panels also for a wing with a control, which uses at least 16. The estimate was 16
  times too low, and a call above the work budget was not reduced. The estimate now resolves
  the automatic chordwise count with the flight condition. New regression test in
  `tests/test_agent_span_fit.py`.
- Agent tool `polar_sweep`: out of ground effect, the choice of one GPU batch also counted the
  panels with 4 chordwise panels for a wing with a control. It now uses the resolved chordwise
  count. On the test machine no sweep changes its device; on a machine with other GPU limits a
  short sweep can now go to the GPU batch.
- Agent benchmark: the golden call of AB-25 (trim with three controls) no longer sets
  `n_panels`, so the tool fits its automatic mesh to the work budget and the call succeeds. The
  self-test gives `vt.trim` the mesh that the trim tool reports in its `mesh_note`, so it
  compares the tool and the library on the same mesh (limit 0.5 %, unchanged).

- Parallel runs: the dependency bound is now `threadpoolctl>=3.1,<3.8`. With threadpoolctl
  3.8.0, after one solve in the main thread, the limit of one BLAS thread inside
  `blas_single_thread` had no effect in the worker threads. The workers of a parallel run then
  used all OpenBLAS threads (too many threads on the cores), and their results differed from
  the serial run in the last bits. New regression test in `tests/test_parallel.py`.
- Vortex lattice on a cambered mean line with a hinge that moves a chordwise node (a hinge that is
  not on a node, for example at 0.7 chord with 4 uniform chordwise panels): the legs of the strips
  with the moved node and of their neighbours did not coincide at the edges between them, and CL
  did not converge with the spanwise panels, also at zero deflection. At such an edge (also at the
  coincident end edges of two joined surfaces) the legs of both strips now use one common node set:
  the union of the bound points of the two strips on the mean surface
  (`geometry.lattice._common_leg_node_set`). The bound points do not move. Lattices without a
  moved hinge node give the same results, bit for bit. The warning about the moved node now says
  that the legs use a common node set, and its example counts have a node at the hinge. The
  adjoint gradients rebuild the common nodes from their chord fractions
  (`geom_cache["leg_mid_frac"]`). Test: `tests/test_off_node_hinge.py`.
- Trust note for an open slit: a deflected strip edge between two strips with different hinges,
  or a deflected control at a surface joint, gives a note that names the edge and says that the
  flap increment does not converge with the spanwise mesh there (no penalty).
- Vortex lattice with `mach > 0`: the `Cm0` of a linear airfoil now scales by `1 / beta`
  (Prandtl-Glauert, Glauert 1928), as the camber lift of the stretched lattice and the camber-line
  lattice do. Before, the section moment stayed at its incompressible value, so Cm was wrong for a
  cambered linear section. The effective section angle now uses the compressible slope
  `a0 / beta`; before, `alpha_i` of a wing of high aspect ratio became negative at high Mach numbers, and
  the lookup angle of a tabulated Cd and Cm had the same error. The CPU loads, the GPU loads
  kernels and the differentiable reference of the gradients apply the same equations. Results with
  `mach` None or 0 do not change (bit for bit).
- Trust score, rule `numerical`: the rule now flags a saw-tooth of the spanwise circulation (three or more consecutive sign changes of the strip-to-strip step) instead of more than six local extrema. Each part-span control adds physical extrema at its edges, so a smooth, mesh-converged solution with a flap and an aileron got the penalty 0.40 and the rating LOW, and the rating changed with the mesh. The penalty and the warning style do not change. The CPU, batch and GPU paths use the same measure. The spanwise statistics of `spanwise_stats_batch` give `sign_change_run` in place of `n_extrema`. The coefficients and the verification report do not change. A post-stall nonlinear lifting-line result with stall cells several strips wide no longer gets the warning; a post-stall saw-tooth still gets it.
- Ventorum-3DP with body rates p, q, r: the surface pressure now includes the kinematic term of the rotating body, Cp = (|V_k|^2 - |V|^2) / V_inf^2, with V_k the local onset velocity. The flow is steady in the body frame, so the unsteady Bernoulli equation of the earth frame applies. The former Cp = 1 - |V|^2 / V_inf^2 gave three times the added-mass force of a sphere on a circular path. On a wing the pitch-rate derivatives CL_q and Cm_q grow by several percent, and the yaw-rate side force CY_r falls by about an order of magnitude, close to the vortex-lattice values. The fix applies to the CPU and GPU paths, the pressure Kutta and the viscous strip coupling. Results without rates do not change.
- Ventorum-3DP: the flat tip cap of a cambered section gave cap pressures of order 1e3 to 1e4, and with dihedral the cap force made the lift too high (NACA 2412 at 30 deg dihedral: CL 0.556 instead of about 0.43). A tip cap panel now keeps the surface gradient along its row of neighbours only. Symmetric sections do not change.
- Ventorum-2D retries a residual-window stop once for the cold quasi-simultaneous first estimate at the
  requested angle (not at the zero-lift start of an angle continuation). The stage limit and angle
  budget stay unchanged. This lets slow cold starts converge in ground effect (NACA 4412 at 4 deg failed
  before at five heights from h/c 0.7 to 1.3). The solver revision for result caches is now 2026-10-27.1.
- Vortex lattice on a cambered section mean line: the horseshoe legs now follow the mean surface.
  The legs of a panel run from its bound points through the bound points of the panels aft of it on
  the same strip edge to the trailing edge, with one node on the mean surface between each two
  bound points (new lattice and source field `leg_next`; the hinge node of a chordwise flap takes
  the place of the mean-surface node between the two bound points around the hinge). The straight legs
  left the curved mean surface and, on narrow strips, passed close to control points of other
  strips, so the solve was ill-conditioned: an AR 8 NACA 6409 wing gave CL 7.74 at 0 deg with the
  default settings (now 0.502) and a NACA 4412 wing 0.078 (now 0.334). All kernel backends (numpy,
  Numba, Cython, torch, NVIDIA Warp), the leg forces on the CPU and the GPU, the VJP kernels of the
  gradients and the gradient reference copy carry the chains. The leg forces of a chain segment use
  the circulation sum of the panels ahead of it. Strips without a mean line and strips with a zero
  mean line keep their results bit for bit. The trust-score warning on oscillating strip lift stays
  as a diagnostic; the default settings no longer give it. A rebuilt Cython extension is needed for
  the Cython kernels; an older build falls back to Numba for sets with chains.
- Ventorum-3DP: the mesh-error estimate (`panel_estimate_mesh_error`) and `panel_mesh_convergence`
  dropped an explicit ground plane and the `ref_point` of the call, so they estimated free air or the
  moment about the aircraft reference. Both inputs now reach every level of the study.
- Ventorum-3DP: with a spanwise `spacing` in the solver settings and none on the surface, the
  panel mesh used the default spacing while the strip loads used the settings spacing, so panels
  were assigned to the wrong strips (root strip Cl about 2.4 to 20 instead of about 0.39 on an AR 8
  NACA 0012 wing at 4 deg; the totals moved by less than 0.1 %). The mesh now uses the same rule:
  the surface spacing when set, else the settings spacing. Default settings do not change.
- Viscous alpha-correction coupling (VLM): on a lattice on the section mean line, the
  thin-airfoil model of a strip with a deflected chordwise flap lost the camber of the section
  (its clean zero-lift angle was that of the uncambered strip normal). The lift offset of the
  flapped strips was then wrong by about 0.2 in Cl: an AR 8 NACA 2412 wing with a 10 deg flap at
  4 deg gave CL 1.17, now 1.00. The clean angle is now the zero-lift angle of the discrete
  section with the panel normals before the flap turn (new lattice field `normal_bc_clean`).
  Strips without a mean line do not change.
- Ventorum-2D: a singular Newton matrix raised `numpy.linalg.LinAlgError` out of
  `solve_viscous` (for example NACA 0012 with a 20 deg flap and the stop rules off). It is now a
  failed step: the Levenberg-Marquardt fallback is tried, and when that also fails at the full
  coupling the solve stops with the status "singular". The angle then returns
  `converged=False` with a reason.
- Ventorum-2D: the structure update of the Newton solve divided zero by zero at a node next to
  the stagnation point that is not a station (RuntimeWarning in normal runs). The results do
  not change.

### Known limits

- Ventorum-2D: some drag and transition cases do not yet meet their limits (marked as expected
  failures with the reason); plain flaps at small deflections leave a short step panel at the
  hinge that the viscous solver cannot handle yet.
- macOS (recorded, not fixed): `machine_capabilities` reports Apple MPS as a usable GPU, and
  parallel cases with Numba kernels can stop the process with the Numba `workqueue` threading
  layer. See entries PL-9 and PL-10 of the known performance limits.

## [0.5.0] - 2026-10-14

### Added

- Compressibility correction for the vortex lattice: the optional `FlightCondition.mach`
  (0 <= M < 1, default None = no correction, results unchanged) applies the Prandtl-Glauert
  transformation in the form of Goethert (NACA TM 1105). The aspect-ratio-8 lift slope follows
  the Helmbold-Diederich formula within 0.5 % up to Mach 0.6. First version: VLM only, free air
  only, on the CPU and the GPU (equal to round-off in float64); adjoint gradients with Mach > 0
  and a new gradient input `"mach"` (per unit Mach); the lifting lines and ground effect refuse
  Mach > 0. The trust envelope stays at Mach 0.3 until
  validation; a warning is given above Mach 0.7.
- Cross-tool speed harness (`validation/speed/`): times each tool and Ventorum at equal
  accuracy (mesh converged to 0.5 % in CL and CDi) on the same cases, black box only. Adapters
  for AVL, VSPAERO, AeroSandbox, MachUpX and Ventorum, each at the settings of its public
  documentation; Flow5 is skipped (no documented batch mode).
- Body rates on the GPU pipelines: cases with p, q, r run on the selected device for the vortex
  lattice and both lifting lines, in free air and in ground effect (per-point rotation onset at
  the control points, the three-quarter-chord points and the force points). GPU float64 equals
  the CPU to round-off; rate cases run 3 to 49 times faster than on the CPU on the test machine.
  Rate-free cases keep their speed. `rate_derivatives` and `derivative_matrix` report the
  device. A nonlinear batch with continuation that mixes symmetric and non-symmetric cases still
  runs on the CPU (stated in the theory chapter).
- Gradients with respect to the planform parameters: `gradients`, `gradient_vjp` and
  `check_gradients` accept the input `"planform"` (per surface `semi_span`, `sweep_le`,
  `dihedral`, `incidence`, `position`; per section `chord`, `twist`, `x_le`, `z_le`, `y_frac`,
  `alpha_L0`; lengths in m, angles in rad). The chain rule runs through a PyTorch copy of the
  geometry builder (equal to the production nodes to round-off); the mesh topology stays
  fixed. At a section break that a mesh edge meets, the `y_frac` derivative follows the branch
  that any nonzero step takes, and a note names the section. Mirror pairs with automatic
  reference values get a note: the gradient is per copy.
- Adjoint gradients of control deflections (input `"controls"`, per control name, 1/rad),
  body rates (inputs `"p"`, `"q"`, `"r"`, rad/s), the nonlinear lifting line (Newton Jacobian
  at the converged state; a solve that did not converge is refused; a note past the maximum
  lift) and tabulated airfoils (derivative of the production interpolant; one-sided at a table
  point, with a note). The symmetric fold applies only when every requested input is
  symmetric. A residual check (componentwise backward error) now guards the forward check.
  `check_gradients` covers the new inputs and uses one-sided steps at the 30 deg deflection
  limit. Lifting-line node gradients carry a note: the vortex core on collinear bound
  segments makes them inexact.
- Agent benchmark harness (`validation/agent_benchmark/`, standard library only): a public task
  set of 49 tasks in 9 levels, an MCP client loop for OpenAI-compatible and Anthropic endpoints,
  strict scoring with a provenance check of every reported number, error kinds, repeats, resume
  and a cost cap, and a second track that drives existing clients. References are computed at
  run time; the task file holds no reference values. Keys come only from environment variables
  and are removed from every output. A task stops with `loop:repeat_call` when the model sends
  a successful call again, and a tool call that the endpoint cannot parse counts as a format
  failure (no retry, not excluded).
- Dispatch record: every lattice-solver result has `details["dispatch"]` with the device, the
  precision, the kernel backend per kernel, the threads, the workers and the source of the
  parallel plan that ran, the tuning profile in use, and one sentence with the reason of the
  device choice (for example the GPU cost model, the work threshold, a CPU worker thread, or a
  nonlinear case solved again on the CPU). GPU results give None for threads, workers and plan
  source. `SolverResult.to_dict` and `IntegratedResult.to_dict` give the record with
  `detail_level="full"`, and so do the agent tools (not `batch_evaluate`). The default agent
  output does not change. The record adds about 1 % to a small GPU sweep (more garbage
  collection) and no measurable time on the CPU.
- OpenMDAO components (optional extra `mdo`, `openmdao>=3.30,<4`): `ventorum.mdo.VentorumComponent`
  wraps one analysis with analytic partials from the adjoint (`gradients`), and
  `VentorumMatrixFreeComponent` adds `strip_force` [N] and `section_cl` with products from
  `gradient_vjp`. Inputs are the flow values, the node displacements and the control
  deflections, with OpenMDAO units; device and precision follow the global settings.
  `import ventorum` does not need OpenMDAO. Example 12 minimises CD at fixed CL with twist.

### Changed

- The near-field loads of the vortex lattice evaluate each shared trailing-edge wake ray once
  (the rays of one strip that start at the same point merge, with their circulations summed).
  A 33-case VLM sweep is about 7 % faster, a wing-tail sweep about 6 %. Results equal to
  round-off; one round-off line of the verification report moves (7.0e-16 to 6.2e-16).
- The numpy reference vortex kernel is 13 % to 24 % faster (fewer temporary arrays; the
  outside law of the finite-filament core only where it is needed). Results equal to
  round-off; the PyTorch kernel is unchanged.
- Machine profile schema 3 (by addition; a schema-2 profile still loads): `ventorum-tune` also
  writes the GPU limits `min_work` and `min_cases` per solver family (from the measured
  crossover), the kernel threads of one case inside a multi-case batch per size class
  (`batch_threads`), and the chunk sizes of the CPU ground batch and the gradient partials
  (`chunk_mib`). `VENTORUM_GRAD_CHUNK` still wins over the profile. `--quick` takes about 30 s
  on the test machine. No result changes; see the performance limits (PL-6).
- Vortex core and leg forces (result change, approved by the owner): the core is applied on the
  distance to the finite filament in every kernel family (numpy, Numba, Cython, PyTorch, Warp,
  and the gradient kernels). The leg force of a strip edge follows the kind of edge: legs on a
  shared edge of one surface carry no net force; at a kink (from the geometry definition:
  dihedral change, mirrored-root dihedral, angle between joined surfaces) the leg velocity is
  projected on the kink line; free tip edges use the full velocity. Legs of joined edges are
  matched with the join tolerance. This removes a side force that grew with the mesh at
  junctions (a fin on a tail tip: CY_beta from -0.46 to -2.46 between 10 and 80 panels before,
  within 0.2 % now) and at winglets. `stability_derivatives` reports the trust and warnings of
  all its cases and compares CY_beta with the Trefftz-plane value. Joined edges whose chordwise
  grids do not match are not joined, with a warning. Verification case V10 changes (reason in
  the commit). The Numba and Cython kernels are faster; the numpy and PyTorch CPU kernels are
  slower (see the performance limits, PL-5).
- `input_error_bars` uses the adjoint for the nonlinear lifting line and tabulated airfoils;
  central differences stay only for the Fourier solver. Section inputs (gradients and
  uncertainties) are refused on tabulated airfoils for every solver.

### Fixed

- The tuned single-case thread count could make single VLM solves 13 to 20 % slower than all
  cores: the tuner kept the fastest count of a short timing with no margin, and a tie rule
  favours fewer threads. The tuner now times each count through the profile reader with at least
  5 repeats, keeps a value only when it beats all cores by more than 5 %, and the self-check of a
  full run also times two fixed single solves and drops the single entries when either is more
  than 2 % slower.
- The tuned `batch_threads` setting could halve the CPU sweep throughput: the tuner timed an
  8-case linear lifting-line batch and applied the result to every solver family. The tuner now
  times a 33-case batch of each family (vlm, linear, nonlinear) on the sweep path, keeps a value
  only when it beats all cores by more than 5 %, and a full run ends with a self-check that drops
  the values if a fixed sweep is more than 2 % slower. The profile stores
  `batch_threads[family][size_class]`; the old flat form still loads and is ignored (all cores).
  Run `ventorum-tune` again to replace an old entry.

- The lift-slope clamp of the gradient reference (section lift slope between 0.2 and 2 times
  2 pi) has the same derivative convention for all torch versions: 1 on the closed interval,
  0 outside it. Before, torch 2.14 gave 0 at the bounds.
- Adjoint gradients with 24 or more cosine chordwise panels no longer fail the forward check:
  the chordwise panel fractions are now recovered without round-off growth.
- The mesh-convergence study (`ventorum_mesh_convergence`) gave a recommended mesh that could
  change from run to run: the measured solve time decided between levels of equal panel count.
  The selection and the efficiency score now use a deterministic cost (panel counts; the score
  uses the panels solved squared). Measured times stay in the output as information.
- The gradient of a tabulated airfoil at the ends of its table was 0 with newer PyTorch
  versions (the derivative of `torch.clamp` at a bound is not documented and changed). The
  reference model now gives the end slope with every PyTorch version.

## [0.4.0] - 2026-10-11

### Added

- Compiled VJP kernels of the adjoint gradients: hand-derived vector-Jacobian products of the
  horseshoe kernel in numpy, Numba, Cython (OpenMP) and NVIDIA Warp (float32 and float64),
  chosen by the tuner (new profile entry `grad_vjp`; old profiles still load). `gradients`,
  `gradient_vjp` and `check_gradients` take `method="auto"`, `"kernels"` or `"reference"`
  (the PyTorch reference path stays); `GradientResult.partials` names the path and backend.
  The gradients cost about 10 to 17 production solves (before: 90 to 400). Node inputs of
  symmetric requests use the folded system. CPU results are bitwise the same for every thread
  count. On the CPU the kernels evaluate the pair terms in float64 also for float32 requests
  (stated in the notes).
- Derivative matrix: `derivative_matrix` gives the static (alpha, beta; in ground effect also
  phi and h/c), control (per control name) and rate (p, q, r nondimensional) derivatives of the
  six coefficients of one flight state in one result, with the units, the method of each
  column, the axes (`body`, `stability`, `wind` or `all`) and diagnostics (far-field
  derivatives per control with the near/far warning, static margin and neutral point, Irodov
  margin in ground effect). Every column equals the existing function. New
  `static_derivatives` for the free-air static columns. MCP tool
  `ventorum_derivative_matrix` (twelve tools now). The agent tool `ventorum_error_bars` takes
  optional `input_uncertainties` and then returns the combined bars of layers 1 and 2. The
  totals of the agent tools give `CY_farfield` and `Cn_trefftz`.
- Far-field lateral diagnostics: every vortex-lattice and lifting-line result gives
  `totals.CY_farfield` (side force of the trailing vortex sheet in the Trefftz plane, wind
  axes) and `totals.Cn_trefftz` (yawing moment of the Trefftz-plane induced drag, stability
  axes), also on the GPU. They are diagnostics; the near-field `CY` and `Cn` stay the result
  values. The trust score warns (no penalty) when the near and far values differ by more than
  5 % and more than a floor (CY 0.001, Cn 0.0002); the yawing moments are compared only when
  the side force is below the CY floor. The control derivatives give the far-field
  derivatives `CY_farfield_delta_per_rad` and `Cn_trefftz_delta_per_rad`.
- Reference-case format: derivative quantities `<C>_alpha` and `<C>_beta` (C in CL, CD, CY,
  Cl, Cm, Cn) with `derivative_unit` (1/deg or 1/rad) and `axes` (default stability axes);
  results against a lift-coefficient list `CL` instead of `alpha_deg` (a CL that the alpha
  sweep does not reach is reported, never extrapolated); slope entries (`slope_of = "CL"`,
  `CL_range`) with a least-squares fit. The validation runner computes the Ventorum values
  with central differences (alpha 0.5 deg, beta 1 deg, one mesh), as the agent tool
  `ventorum_stability_derivatives`. Existing case files do not change.
- Error bars, layer 2 (input uncertainty): `input_error_bars` propagates the standard
  uncertainties of the flow inputs (alpha, beta, phi [rad], V_inf [m/s], rho [kg/m^3], h [m])
  and of the linear section properties per surface (a0, alpha_L0, Cd0, Cm0, fully correlated
  along the span) to the six coefficients with the first-order law of the GUM (JCGM 100:2008),
  with optional correlations of the flow inputs. The half-width is k u_c (default k = 2). The
  gradients come from the adjoint method; outside its scope the flow inputs use central
  differences of the production solve and section inputs are refused. Each bar gives the share
  of each input. `combine_error_bars` combines layers 1 and 2 by root sum of squares. New
  error-bar statuses `"input_only"` and `"numerical_and_input"`.
- `GradientScopeError` (a subclass of `ValueError`): the gradients raise it for the
  configurations that they do not cover yet (nonlinear lifting line, tabulated airfoils,
  deflected controls, body rates, Fourier solver).
- Adjoint gradients (phase 1): `gradients` gives exact gradients of the scalar outputs
  (CL, CY, CDi, CDp, CD, Cl, Cm and Cn, in body, stability or wind axes) with respect to
  the lattice nodes, the flow variables, the linear section properties and the reference
  values, for the vortex lattice and the linear lifting line, from one solve and one
  adjoint computation per output (discrete adjoint, no finite differences, fixed mesh
  topology). `gradient_vjp` covers the vector outputs (`strip_force`, `section_cl`) with
  a seed per output. `check_gradients` checks the gradients against Richardson-extrapolated
  central differences. The reference copy reports `forward_mismatch` and raises above
  1e-10 in float64 (1e-4 in float32). Gradients run on the device of the production solve,
  in float32 by default (float64 through the precision setting); the folded symmetric
  system is used only when the case and every requested input and output are symmetric.
  The row chunks of the O(n^2) work bound the memory also in the backward pass.
  `GradientResult` holds the output. The functions are in the subpackage `ventorum.sensitivity`
  and are exported from `ventorum`.
- Height derivatives: `height_derivatives` gives the static derivatives of one flight state in
  ground effect (`FlightCondition.h` set): CL, CD, CY, Cl, Cm and Cn with respect to alpha, beta,
  the bank angle and h/c_ref, about the moment reference point with its height held fixed (central
  differences, one batch on one mesh, on the selected device), and the pitch and height
  aerodynamic centres with the Irodov margin of that state. Moments in body, stability or wind axes
  (with the reference lengths b and c).
- Body rates and rate derivatives: `FlightCondition` has the body angular rates `p`, `q`, `r`
  [rad/s] (flight-dynamics body axes, rotation about the moment reference point). The vortex lattice
  and the linear and nonlinear lifting lines solve the quasi-steady rotating flow, in free air and in
  ground effect (the lifting lines take the section onset at the three-quarter chord; one chordwise
  panel gets the thin-airfoil section moment of the rotation). `rate_derivatives` gives the
  derivatives of CL, CD, CY, Cl, Cm and Cn per unit p b/2V, q c/2V and r b/2V (central differences,
  one batch), in body, stability or wind axes (`rate_axes_transform`). The Fourier solver refuses
  rates; cases with rates run on the CPU path.
- Control derivatives and hinge moments: `control_derivatives` gives, for each control name, the
  derivatives of CL, CD, CY, Cl, Cm and Cn per unit deflection (central differences, one-sided near
  the 30 deg limit; moments in body, stability or wind axes), and for each copy of each control the
  hinge-moment coefficient with its derivatives in deflection and angle of attack. `hinge_moments`
  gives the hinge moments of one solved case: from the bound-vortex forces of the flap panels
  (vortex lattice with two or more chordwise panels) or from thin-airfoil section theory (lifting
  lines). `hinge_moment_derivatives` gives the thin-airfoil Ch_alpha and Ch_delta of a plain flap
  (Glauert 1926).
- Numerical error bars (layer 1 of the error bars): `numerical_error_bars` solves a case on three
  spanwise mesh levels and gives, for each coefficient, an interval from the grid convergence
  index (Roache 1998) with the observed order of Celik et al. (2008). Each bar states its
  convergence state (`monotonic`, `oscillatory`, `not_converged_order`, `divergent` or
  `roundoff`) and its notes. `ErrorBar` and `ErrorBarResult` hold the output.
- `validation/gpu_gate.py`: one command for the GPU checks of a phase gate (all GPU tests and all
  examples with `VENTORUM_DEVICE=gpu`, optionally again in float64). It writes a short Markdown log
  with the versions, the GPU model and one row per step, and no machine identifiers. Exit code 0
  (pass), 1 (a step failed or timed out) or 2 (no GPU).
- `validation/perf_history.py`: a speed history of fixed workloads per commit (record mode, which
  times the code of its own tree) and a side-by-side timing of two source trees (compare mode,
  one fresh process per run, alternating order). The output holds no machine identifier.
- Control surfaces: `ControlSurface` on a `LiftingSurface` (spanwise limits, hinge line as a
  fraction of the chord, deflection, symmetric or antisymmetric on the mirror copy, limit 30 deg),
  and `Aircraft.set_deflection`. The vortex lattice with two or more chordwise panels turns the
  normals of the panels aft of the hinge. The lifting lines, and the vortex lattice with one
  chordwise panel, use a section polar deflected by thin-airfoil theory (Glauert 1926). An
  antisymmetric deflection turns off the symmetry fold. The Fourier solver refuses a deflected
  control.
- Deformed geometry: `NodeDisplacements` on a `LiftingSurface` moves the leading-edge and
  trailing-edge nodes of the lattice (for example from a structural solver). `undeformed_nodes`
  gives the nodes of the mesh, and `displacements_from_section_motion` builds displacements from
  section heave and twist. The reference values stay those of the undeformed shape. An optional
  station check refuses displacements built for another mesh. The Fourier solver refuses node
  displacements.
- Trim solver `trim`: a Newton method with a central finite-difference Jacobian finds the angle
  of attack and the control deflections for a target CL and zero Cm (and, on request, zero Cl
  and Cn), in free air and in ground effect at a constant height. It runs on the CPU in float64.
  A target that cannot be reached gives a status and notes; invalid input raises ValueError.
  `examples/11_trim.py` shows its use.
- `validation/avl`: a black-box comparison harness with AVL. It writes AVL input files from a
  Ventorum aircraft, runs AVL with a command stream, reads its output (the exit status of AVL is
  not used), checks the angles and the mesh counts of each run, and compares forces, moments and
  derivatives with Ventorum in free air and in ground effect (geometry rotation). It also
  compares the run times. Nothing from AVL is in the code: only its input and output formats.
- Agent tools for the P1 features: the surface object takes `controls` (flaps, ailerons,
  elevators, rudders; deflections in degrees) and `node_displacements` (metres), so every geometry
  tool accepts them. New tools: `ventorum_trim` (target CL with zero moments; a target that is not
  reached gives `trimmed: false` and a status, not an error), `ventorum_error_bars` (layer-1
  numerical error bars) and `ventorum_undeformed_nodes` (the mesh nodes to build displacements
  from). The agent interface now has 11 tools.

### Changed

- **Breaking (agent tools and MCP):** the geometry argument has no `anyOf` now, because some MCP
  clients drop the keys of an `anyOf` object argument (a multi-surface `wing` arrived empty). Each
  tool that takes a geometry takes exactly one of `wing` (one surface) or `aircraft` (several
  surfaces, with `surfaces` and the reference values). A call with both or neither is refused with
  `invalid_input`. A `wing` with `surfaces` or a reference value is refused with a hint to
  `aircraft`. Each `ventorum_batch_evaluate` candidate is an object with exactly one of the keys
  `wing` or `aircraft`. The Python tool functions take `aircraft=None` after `wing`.
- Agent tools: a refusal of an unknown key says where the key belongs when the same tool accepts
  it at another place (for example `'solver' belongs in 'settings'`), and new hints cover common
  invented keys (`x_start`, `position`, `cg`, `mach`, `tail` and others).
- Breaking: `transform_moments` takes the keyword-only arguments `b_ref` and `c_ref` [m] (required).
  The new function `moment_axes_matrix` returns the 3 x 3 matrix of a change of moment axes.
  `SolverResult` has the fields `b_ref` and `c_ref` [m]; every solver sets them, and
  `SolverResult.moments` needs them for the stability and wind axes.
- `trim` runs its solves on the device that the settings and the global device select, and no
  longer sets the global device to the CPU. `TrimResult` has `device` and `precision`. In float32
  the convergence tolerances are at least `FLOAT32_TOLERANCE_FLOOR` (1e-6, about five times the
  float32 round-off of the coefficients), with a note. The agent tool `ventorum_trim` follows.
- The default angle of attack is 5 deg in every interface. The agent tool `ventorum_ground_effect`
  changes from 4 deg to 5 deg. The `Ventorum` instance changes from 0 deg to 5 deg. The
  ground-effect Python API (`analyze_ground_effect`, `prepare_ground_case`, `sweep_height`,
  `sweep_roll`, `GroundEffectSweep.run_sweep` and `GroundEffectCondition`) changes from 4 deg
  to 5 deg. The agent flight condition, `vt.analyze` and `FlightCondition` already used 5 deg.
- The agent tools refuse an explicit JSON `null` for every key, at the top level and in nested
  objects (`invalid_input` that names the key). Omit the key to get its default. In a Python call,
  `None` for an optional argument still means "use the default".
- Lower limits on the input: semi-span and section chord at least 1e-6 m, planform area at least
  1e-12 m^2, reference area `S_ref` at least 1e-12 m^2, reference span `b_ref` and reference chord
  `c_ref` at least 1e-6 m. A smaller value gave an internal division by zero or overflow in the
  loads; it is now an input error.
- The free-stream speed must be at least 0.1 m/s (`validate_flight_condition` and the agent
  schemas). A smaller speed gave an internal division by zero in the loads.
- The main surface (the source of the reference values) is the surface with the largest projected
  planform area. The texts now say this; the code did not change.
- Documentation: the README names the tuned kernel backends, the API index lists the hardware
  and GPU packages, and the agent map lists all packages. The recovery audit refers to its
  measured speed tables and gives no typed speed ratios.
- Continuous integration uses the first versions of the checkout and setup-python actions that
  run on Node.js 24.
- Ground-effect sweeps on the CPU solve their cases as batches (one dense solve and one loads
  pass per chunk), grouped by unknown map, with the probe lattice from the lattice cache. The
  induced drag in the Trefftz plane uses one half of a symmetric case. The results are the same
  to round-off (the induced drag changes by about 1e-14 relative). The sweep does not change the
  device setting.
- Breaking: the worker-count argument `n_workers` is now `n_jobs` everywhere (`GroundEffectSweep`,
  `sweep_height`, `sweep_roll`, `sweep_alpha`, `Ventorum`, `Ventorum.analyze_sweep`,
  `run_parallel_instances`, `VentorumCaseManager.create_case` and the agent tool
  `ventorum_batch_evaluate`). The old name is removed: a Python call with `n_workers=` raises
  `TypeError`, and the agent tool refuses the key with a hint to `n_jobs`. `Ventorum(n_jobs="auto")`
  now uses the automatic parallel plan (before, `"auto"` meant 1).
- The canonical solver names are `"auto"`, `"vlm"`, `"linear"`, `"nonlinear"` and `"fourier"`. The
  old names `"horseshoe"`, `"lattice"`, `"llt"` and `"linear_llt"` still work, with one
  `FutureWarning` at the public call that names the new name.
- Each solver has one canonical class name that matches its solver string: `VortexLatticeSolver`
  (`"vlm"`), `LinearLLTSolver` (`"linear"`), `NonlinearLLTSolver` (`"nonlinear"`) and
  `FourierSolver` (`"fourier"`). The old names `HorseshoeSolver`, `LinearSolver` and
  `NonlinearSolver` still work from the same modules (the same class object) until version 1.0,
  with one `FutureWarning` that names the new name. They are not in `__all__` any more. The
  non-convergence warning of the nonlinear lifting line names `NonlinearLLTSolver`.
- The vortex-lattice force on the chordwise legs that lie on the surface uses only the velocity
  tangent to the surface. The normal velocity at the leg points is a leak of the discrete lattice;
  its force was an in-plane force that an impermeable surface cannot carry. Results change for
  cases with an antisymmetric control deflection at angle of attack (no aileron side force on a
  flat wing; the aileron yawing moment now agrees with the Trefftz-plane value) and, at second
  order, for non-planar wings in sideslip. The rolling moment due to sideslip of flat wings does
  not change. Verification case V9 (fin side force) and V10 (separate surfaces at a dihedral
  break) change at the fifth digit and by up to 0.3 percentage points.

### Fixed

- Small defects from the review of P1: `input_error_bars` refuses repeated correlation pairs
  and a covariance that is not positive semi-definite; `combine_error_bars` accepts a layer-1
  result without a CD bar (with a note) and no longer raises when a half-width is None; the
  numerical error bars note the refinement ratios of surfaces with their own `n_panels`; the
  Irodov centre-slope threshold is one constant (1e-9) in the height derivatives and the
  sweeps; the trim result notes a start point clipped into the bounds; the Mach warning of the
  input checks uses the ISA speed of sound at the flight density; a zero-valued component of
  `check_gradients` counts as compared only when its bound is small enough.
- The float32 reference copy of the gradients gave NaN for a target point on a segment end
  point (a distance floor of 1e-300 is 0 in float32); the floor now follows the precision.
- `check_gradients` assumed a round-off level of the solve that is too small for node motion;
  it now measures the noise of each node direction and skips components at the noise level.
  The node gradients of the linear lifting line are verified with a polynomial fit.
- `import ventorum` loaded PyTorch through the gradient package; the gradient functions now
  load on first use.
- A lattice-only value of None (the polar limits of linear airfoils) was computed again for
  every case of a sweep; it is now cached.
- Moment coefficients in wind axes: the change of axes now acts on the dimensional moments,
  C' = L^-1 R L C with L = diag(b_ref, c_ref, b_ref), because Cl and Cn use the reference span and
  Cm uses the reference chord. Before, the rotation acted on the coefficients, so the wind-axis Cl
  and Cm were wrong with sideslip when b_ref is not equal to c_ref (for example the wind-axis Cl of
  a wing of aspect ratio 10 at 5 deg sideslip by about 75 %). This changes `SolverResult.moments`,
  the wind set of the agent tools, the wind-axis derivatives of `control_derivatives` and of the
  agent tool `ventorum_stability_derivatives`. Body and stability axes, the rate and height
  derivatives (already correct) and the verification report do not change.
- The agent tools accept a 1-D numpy array where they accept a list of numbers.

## [0.3.0] - 2026-10-04

This version closes the first development phase (P0): the verified core, its kernel backends,
the GPU pipelines, the theory manual and the first validation runs.

### Added

- Cython kernel backend for the verified vortex kernels (OpenMP threads on Linux and Windows).
- PyTorch kernel backend for the verified vortex kernels, on the CPU and on a CUDA GPU.
- The tuner (`ventorum-tune`) measures each backend for each kernel function and case size, and
  writes the fastest one to the machine profile. `"auto"` uses the profile at run time.
- GPU pipelines of the vortex lattice and of the linear and nonlinear lifting line
  (`ventorum.gpu`): batches and single solves, free air and ground effect, float32 (default) and
  float64, with fused NVIDIA Warp kernels. The optional extra `gpu` installs Warp. The tuner
  stores a cost model of the GPU, and `device="auto"` uses it.
- Selectable axes of the force and moment coefficients (`body`, `stability`, `wind` or `all`),
  also for the stability derivatives. Every result states its axes.
- Every result states the device (CPU or GPU) and the precision (float32 or float64) of its solve.
- Reference-case format (one Markdown file with one `toml` block), its parser, and the
  validation runner `validation/run_validation.py`. A case can give a ground height for each
  point. Theory cases have no grade and do not count in the validation statistics.
- `transform_lattice`: rotate and move a vortex lattice about a point.
- Benchmark suite of Ventorum (`validation/benchmark_suite.py`).
- MCP tools for the machine capabilities and for a tuning run.
- A work budget for each agent tool call: a call that is too large is refused before the solve.
- Theory manual: one chapter for each model, with its equations, assumptions, envelope of
  validity and references with credit to the authors.
- Recovery audit of the original code (`docs/design/recovery_audit.md`) and the performance
  architecture (`docs/design/performance_architecture.md`).
- Known speed limits in `docs/user/performance_limits.md`.
- This changelog.

### Changed

- The project and the package are now Ventorum (`ventorum`).
- Faster single solves and sweeps of all lattice solvers on the CPU: lattice and geometry
  caches, one kernel pass in the lifting line, lifting-line sweeps as one batch, vortex-lattice
  sweeps in batches. Results are unchanged to round-off.
- Faster Fourier (classical) lifting line and Numba vortex kernel, with no change of results.
- The cross-surface vortex core in the Trefftz plane uses half the strip width. Verification
  case V10 changed with it.
- Two surfaces that meet along an edge are joined also when their edges match only to a
  tolerance. Edges that are near but not joined give a warning.
- The main surface is chosen by a rule that does not depend on the order of the surfaces.
- In ground effect, all cases of one derivative or one sweep use the same chordwise mesh.
- The trust score is lower, with a warning, when a solve uses section data outside the polar
  table, passes the stall of the polar, or leaves the flow envelope (Mach number above 0.3, low
  aspect ratio at a high angle of attack).
- The agent tools report the trust of each ground-effect row, solve the angles that the agent
  asks for, and give no mesh recommendation without convergence. The machine-capabilities tool
  sends no machine identifier.
- Every dependency has an upper version bound.

### Fixed

- Inputs that cannot give a valid result (non-finite or extreme values, overlapping surfaces)
  are refused before the solve with a `ValueError` that names the field.
- A `TabulatedAirfoil` keeps each Cl, Cd and Cm value with its alpha value, whatever the order
  of the assignments.
- The classical lifting line refuses geometry outside its model (sweep, dihedral, vertical
  offset) and names the vortex lattice as the solver to use.
- The classical lifting line computes the pitching moment as r x F, also when the wing and the
  moment reference point are at different heights.
- A `Ventorum` instance always returns the results of its last run.
- A mesh-convergence study says "converged" only when a mesh meets the tolerance, and reports
  the panel count that it really solved.
- The Irodov height-pitch margin of one flight state has one value, whatever height reference
  the user picks.
- A solve does not change the BLAS thread count of the process and does not make the user's
  arrays read-only.
