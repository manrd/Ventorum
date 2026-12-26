# Solvers

| `solver_type` | Method | Use | Limits |
| --- | --- | --- | --- |
| `"auto"` (default) | Always `"vlm"` | | |
| `"vlm"` | Vortex lattice with horseshoe vortices; one or more chordwise panels; induced drag in the Trefftz plane | Any planform: sweep, dihedral, taper, twist, several surfaces, ground effect | Linear section data. A tabulated polar is used through its linear part, with a warning. |
| `"linear"` | Numerical lifting line with Weissinger points on swept surfaces | Lift and span loads at moderate to high aspect ratio | Check the strip count and sweep limits below. Almost no rolling moment due to sideslip on a flat, unswept wing. Refused in ground effect below h_min/c = 1. |
| `"nonlinear"` | The same strips with Newton iteration on the section polars, at the local speed and angle of each section | Onset of stall with tabulated polars | The strip count, sweep and ground limits of `"linear"`. A case can fail to converge past maximum lift. |
| `"fourier"` | Classical Fourier series (Glauert, 1926) | One symmetric, unswept, planar wing | No sideslip, no ground effect, no body rates (p, q, r), no deflected control, no compressibility (`mach > 0` is refused). |
| `"panel3d"` | 3D potential-flow panel method with constant sources and doublets on the closed wing surface (Ventorum-3DP) | Thick wings: the section shape enters the solution; ground effect | Inviscid and incompressible: `mach > 0` is refused. Dense solve: the cost grows fast with the panel count. |

:::{note}
The kernel backends (numpy, Numba, Cython, PyTorch) are measured by the tuner per kernel and case size. See [Parallel execution and tuning](parallel.md) and [Force a kernel backend](how_to_backends).
:::

## Method details

The detailed method descriptions formerly on the front page are in the
theory manual. The [vortex-lattice chapter](../theory/vortex_lattice.md)
describes the quarter-chord bound vortices, surface-following legs and wake.
The [numerical lifting-line chapter](../theory/numerical_lifting_line.md)
describes PCHIP polar interpolation, Newton iteration, line search, restarts
and continuation from the preceding angle of a sweep. The nonlinear method
must be selected explicitly. `auto` stays VLM when section data change from
linear to tabulated.

## Inspect an experimental relaxed wake

Use `relax_wake` after a steady `vlm`, `linear` or `nonlinear` analysis.
The original result keeps its straight wake. The separate calculation
solves the circulation and loads again as the wake moves.

:::{warning}
The relaxed wake is experimental. Use it to inspect geometry and load
sensitivity. The rigid trust score and uncertainty estimates do not apply.
Even a converged path can give a poor estimate of induced drag.
Flow can still cross the sheet between paths. `wake.face_residual`
gives the peak leakage as a fraction of flight speed. If it is above
`FACE_LEAKAGE_LIMIT` (0.25) in `ventorum.solvers.relaxed_wake`,
`wake.converged` is False and a warning gives the leakage. Peak leakage
can increase on a finer mesh, also when the paths converge. Check
`wake.face_residual` on each mesh before you interpret a load change.
:::

```python
import ventorum as vt
from ventorum.solvers.relaxed_wake import relax_wake
from ventorum.visualization import plot_relaxed_wake

wing = vt.LiftingSurface(semi_span=3.0, sections=[
    vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)
])
settings = vt.SolverSettings(solver_type="vlm", n_panels=8,
                             n_chord=4, spacing="uniform")
rigid = vt.analyze(wing, alpha_deg=3.0, settings=settings)
wake = relax_wake(rigid, length=2.0, step=0.125)
print(wake.trust_note, wake.converged, wake.face_residual)
if wake.converged:
    print(rigid.totals.CL, wake.totals.CL)
figure = plot_relaxed_wake(wake)
first_sheet = wake.nodes[0]
```

Each array in `wake.nodes` contains body coordinates [m] in surface
order. Index it by downstream row, spanwise edge and coordinate.
The first row is the trailing edge. The plot ends at the last row.
Parallel rays continue from that row. Use `wake.strip_force` for the
real vortex forces [N] in the original lattice strip order.

Start with a converged freestream-aligned result. Use incompressible
flow, zero body rates and separate lifting surfaces with continuous
trailing edges. Slender bodies and joined edges are outside this model.
The usual ground clearance limits apply. The iteration uses a full
lattice on the CPU, also for a GPU input. See `wake.dispatch` for the
reason. Start with a small mesh. The number of wake interactions grows
with the square of the number of wake segments.

1. Inspect `wake.converged` first. It is False when the paths and loads
   do not meet the iteration test, or when the peak face leakage is above
   the limit. On failure the function issues a warning and returns the
   last solved iterate for diagnosis. An invalid initial
   sheet or an unsolvable initial system can raise an error before there
   is an iterate. For example, the initial sheet can touch a flap hinge
   even when the bound points and the trailing edge are clear.
2. Check `wake.residual_history` and `wake.face_residual`. The latter
   measures the peak normal speed between free paths as a fraction of
   flight speed. Inspect close passes and possible crossings in the plot.
3. Increase the span and chord counts separately. Double `length` and
   halve `step` in separate runs. Both inputs use the reference chord.
   Compare the changes in component loads and moments as well as lift.
   Compare `totals.CDi` from the exit trace with `totals.CDi_nearfield`
   from the surface forces. Withhold a drag ranking if they disagree.
4. Repeat with smaller `damping` if the paths oscillate. A larger
   `max_iterations` can help if the residual still decreases. Neither
   control corrects a poor mesh or an invalid wake direction.

Check the sign of each change when you vary the free length. Take the
[swept wing example](../theory/vortex_lattice.md#sensitivity-to-a-deflected-flap)
with a 30 deg flap in free air.

:::{include} ../_measured.inc
:start-after: <!-- relaxed-wake-length:start -->
:end-before: <!-- relaxed-wake-length:end -->
:::

In a study of flap comparisons, many runs did not meet the iteration
test of the paths and loads. No case with a 30 deg flap in ground
effect met it.

Low ground clearance can stop the retrace with reverse flow. Near the
ground the induced velocity at a wake segment can turn against the free
stream. The retrace then refuses the update and returns the last iterate
with a warning.

:::{include} ../_measured.inc
:start-after: <!-- relaxed-wake-clearance:start -->
:end-before: <!-- relaxed-wake-clearance:end -->
:::

With uniform spacing, the same wing can converge. Treat a result close
to the ground as unverified until it converges on more than one mesh.

See the [wake equations and stopping rules](../theory/vortex_lattice.md#experimental-steady-wake).

## When to use the numerical lifting line

Use `linear` for a linear section law. Use `nonlinear` for tabulated lift
or `solve_viscous(..., model="llt")` for viscous coupling. Check the
quarter chord. Taper can give it sweep even with a straight leading edge.

Both solvers take the lift of a strip at the local speed and angle in its section
plane, also in sideslip and near the ground. For a linear section, they have the same
lift at small angles (see
[Checks of the section relation](../theory/numerical_lifting_line.md#checks-of-the-section-relation)).
The linear solver finds the section angle from this lift. The profile drag, the section
moment and the stall warning use this angle, also in sideslip. Near the ground the angle
is a little too small. Use `nonlinear` there for the onset of stall (see
[Section angle](../theory/numerical_lifting_line.md#section-angle)).
A lifting line has forces on the bound vortex only. For the lateral derivatives of a
flat wing, use `vlm`.

### Choose the section point

`LLTSettings` extends `SolverSettings`. Import it as `vt.LLTSettings`
or from `ventorum.solvers.linear`. Set the solver and the section
point separately. The agent and MCP tools take the same rule as
`settings.section_point`. The lifting lines use the same rule on the CPU and GPU,
in batches, in the viscous coupling and for gradients.

```python
import ventorum as vt

settings = vt.LLTSettings(solver_type="linear", section_point="weissinger")
result = vt.analyze(wing, alpha_deg=4.0, settings=settings)
```

| `section_point` | Where the solver evaluates the induced velocity for the section |
| --- | --- |
| `"quarter_chord"` | On the bound line of every surface. Use this for classical elliptic-wing and Glauert checks. On a swept line, lift and drag can drift as you add strips. |
| `"weissinger"` (default) | At the [three-quarter chord](../theory/numerical_lifting_line.md) of every surface. It converges with the strip count on swept and straight wings and has no step across sweep. |
| `"auto"` | At the quarter chord unless any segment of that surface has more than 1 deg of absolute quarter-chord sweep. Then the whole surface uses Weissinger points, including both parts of a crank. A separate straight tail keeps its quarter-chord points. |

**The automatic rule can give a step at 1 deg.** At exactly 1 deg it
keeps the quarter chord. The two methods give different results even at
zero sweep. Choose a fixed rule before taking differences or optimizing
a wing across the threshold. Ordinary `SolverSettings` use the default
`"weissinger"` rule for both numerical lifting lines, so they have no
such step.

:::{include} ../verification_report.md
:start-after: <!-- section-point:start -->
:end-before: <!-- section-point:end -->
:::

### Check the result

Compare lift and $C_{D_i}/C_L^2$ at nonzero lift on successive meshes.
Use the Trefftz value `CDi`. The flag `converged` checks the equations
on one mesh. It cannot establish accuracy. The [trust rating](../theory/trust_score.md)
is at most LOW if a main-wing segment exceeds 45 deg with Weissinger
points or 1 deg with quarter-chord points. The error model can also
limit the rating within these ranges. Compare with `solver="vlm"` for
strong sweep, low aspect ratio or a crank. Prefer the vortex lattice for
winglets or chordwise loads.

On round and elliptic tips, the section relation of `nonlinear` can have no
solution on the last strips, or a false one. These strips then have the
chordwise speed of the free stream. A note gives their number and their part of
the area. The total loads change little, but do not use the load of these strips
(see [Round wing tips](../theory/numerical_lifting_line.md#round-wing-tips)).
In sideslip, a tip strip can still reach a false state, and the linear solver has
the same limit; compare with the vortex lattice there.

### Low-memory nonlinear solve

The default nonlinear lifting line on the CPU is the fast path: it keeps the
full velocity tensor and its Newton temporaries. Its memory estimate is 6
dense matrices, 48 bytes per unknown squared (the velocity tensor of shape
(n, n, 3) and the Newton arrays, counted from the code). When that host
memory is too large for the machine, set
`SolverSettings.nonlinear_low_memory=True`. The single solve, the sweep, the
batch, the chunked sweep and the CPU fallback of the GPU nonlinear solve then
evaluate the influence in blocks of target rows (`_LLT_BLOCK_ROWS` in
`ventorum.solvers.core`) and keep only the Jacobian and its LU copy. One case
keeps the full velocity tensor whatever the option: a slender body with a
washed tail in ground effect (`ventorum.bodies.coupling.ground_circulation`
assembles the surface influence and the image system as one tensor). Its
memory check uses the default estimate, and its warning does not name the
option. The experimental relaxed wake (`ventorum.solvers.relaxed_wake`) also
keeps full tensors; it has its own interface, its memory check counts the
wake arrays only, and it does not read the option.

The estimate of the option is about 16 bytes per unknown squared (the
Jacobian and its LU copy, from their array shapes) plus terms that grow
linearly with the unknown count (one block of the velocity tensor and the
state arrays); the sum is an upper bound of the peak of one case with the
compiled kernels (see the memory section of the performance limits page).
The results are bit-identical to the default results (with the numpy
reference kernels: equal to round-off), but the path is slower. The default path evaluates the
kernel once per case and keeps the tensor. The blockwise path evaluates the
kernel again in each pass over the blocks: one pass for the linear start,
one for the first state and Jacobian, and in each Newton iteration one for
the Jacobian (after the first iteration) and one for each batch of up to
four line-search trials. A solve that converges in one Newton step needs
three passes. The time grows with the Newton iterations, the line searches
and the restarts, so a post-stall solve needs many passes. To measure the
cost on a machine, run `python validation/bench_nonlinear_low_memory.py`.
Use the option only when the default solve does not fit in host memory. The
other solvers ignore the option. The warning of the default path above the
host memory limit names it (the GPU device warning does not, because the
option does not change the GPU pipeline).

```python
settings = vt.SolverSettings(solver_type="nonlinear", nonlinear_low_memory=True)
```

### Multiple solutions near stall

Past the maximum lift the steady equations can have more than one
solution, and the start state selects the one you get. Two options make
that explicit: a hysteresis sweep and an asymmetric seed. All are off by
default, so default results do not change.

```python
import numpy as np
import ventorum as vt

# A wing whose section stalls and loses lift.
deg = np.array([-10., 0., 8., 12., 14., 16., 20., 30.])
cl = np.array([-0.8, 0.0, 0.9, 1.2, 0.7, 0.6, 0.7, 1.0])
polar = vt.TabulatedAirfoil(alpha=np.radians(deg), Cl_data=cl, Cd_data=0.01 + 0.02 * cl**2)
wing = vt.LiftingSurface(semi_span=4.0, sections=[
    vt.WingSection(y_frac=0.0, chord=1.0, airfoil=polar),
    vt.WingSection(y_frac=1.0, chord=1.0, airfoil=polar),
])
aircraft = vt.Aircraft(surfaces=[wing])
settings = vt.SolverSettings(solver_type="nonlinear", n_panels=16)

# Both branches of a sweep: the up branch is returned, the down branch is in details.
results = vt.analyze_sweep(aircraft, np.arange(6.0, 19.0), V_inf=30.0, settings=settings,
                           hysteresis=True)
for r in results:
    h = r.details["hysteresis"]
    if h["differ"]:
        print(h["range_deg"], h["differing_deg"])
        break

# One solve with a left-right start (the seed is a settings field).
seeded = settings.clone()
seeded.asymmetric_seed = 0.1
stalled = vt.analyze(aircraft, alpha_deg=14.0, V_inf=30.0, settings=seeded)
print(stalled.symmetry_used, stalled.details["asymmetry"])

# V1 coupling: the same schema; the seed is an absolute offset in degrees.
from ventorum.viscous.alpha_correction import solve_viscous
conditions = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(a)) for a in (10., 12., 14., 16.)]
result = solve_viscous(aircraft, conditions, settings, polar, model="llt", hysteresis=True)
print([r.details["hysteresis"]["differ"] for r in result])
seeded_v1 = settings.clone()
seeded_v1.asymmetric_seed = 0.1
one = solve_viscous(aircraft, conditions[3], seeded_v1, polar, model="llt")
print(one.details["asymmetry"])
```

`solve_sweep(..., hysteresis=True)` and `analyze_sweep(..., hysteresis=True)`
return the up branch as a list in the input order. Each result has
`details["hysteresis"]` with `branch`, `other` (the other branch's CL,
CDi or Cd, Cm, convergence and angle), `difference` (signed other minus
this branch), `differ`, `tolerance`, `range_deg`, `differing_deg`,
`start` and the full `other_result`. A differing pair lowers the trust
rating on both branches and adds its note to the trust warnings. A loop
means the answer depends on the sweep direction. The asymmetric seed is a
start state, not a physical asymmetry: use it to ask whether an asymmetric
stall state exists. It selects a root and cannot prove that no asymmetric
root exists. Its range is [0, 1); it is relative for the nonlinear lifting
line and an absolute angle in degrees for the V1 coupling. See
[Multiple solutions, hysteresis and asymmetric seeds](../theory/numerical_lifting_line.md#multiple-solutions-hysteresis-and-asymmetric-seeds)
and the [2D solver notes](../theory/panel2d_viscous.md#the-hysteresis-option).

## Old names

| Old name | Canonical name | Status |
| --- | --- | --- |
| `solver="horseshoe"`, `solver="lattice"` | `solver="vlm"` | Still work with a `FutureWarning` that names the new name. |
| `solver="llt"`, `solver="linear_llt"` | `solver="linear"` | Still work with a `FutureWarning` that names the new name. |
| `HorseshoeSolver` | `VortexLatticeSolver` | Still works with a `FutureWarning` that names the new name. Removed in 1.0. |
| `LinearSolver` | `LinearLLTSolver` | Still works with a `FutureWarning` that names the new name. Removed in 1.0. |
| `NonlinearSolver` | `NonlinearLLTSolver` | Still works with a `FutureWarning` that names the new name. Removed in 1.0. |

## Estimate section loads past stall

Polar completion is off by default. It adds model points past each
end of a section table: a blend shaped by the Kirchhoff relation into
the Viterna and Corrigan post-stall branch, to 90 deg. Use it for a
sensitivity check
when the section table ends near stall and some strips need larger
angles. Prefer measured data. The model cannot predict the stall angle
of a short linear polar. It cannot validate a wing past stall.

Start with a `TabulatedAirfoil`, for example the result of
`table.at(Re, flap_deg)`. Supply data on both sides of zero lift and
zero incidence. Check the last usable point on **each** side. Choose a
transition width in degrees. Both transitions must end before 90 deg.
For an unflapped wing, the same fixed section table can drive both
V1 solvers.

```python
from ventorum.aero.polars import complete_post_stall
from ventorum.viscous.alpha_correction import solve_viscous

extended = complete_post_stall(section, aspect_ratio=8.0, blend_deg=6.0)
for model in ("vlm", "llt"):
    result = solve_viscous(wing, condition, settings, extended, model=model)
    print(model, result.converged, result.totals.trust.warnings)
```

The example uses a wing of aspect ratio 8 and a 6 deg transition.
Check the effect of the chosen width. Supply `cd_max` to set the
drag coefficient at 90 deg if you have a better estimate. The
[model equations](../theory/viscous_alpha_correction.md#optional-post-stall-completion)
give the default drag rule and the quarter-chord moment estimate.
Without input moment data, the moment stays absent.

The new polar is a fixed copy. It keeps the input points and gaps.
It no longer requests extra angles from a live source. Read
`extended.completed` and `extended.completion_model` in the order of
`extended.alpha` [rad]. The input points have an empty model label.

A live Ventorum-2D section polar can miss zero lift or have a failed
interval. Then the outer strips can read held values. To retry the
section once on a finer mesh, use
`ventorum.viscous.polar_refinement.refine_polar_coverage(polar, n_panels=...)`.
The function returns the finer polar only if it keeps every solved
angle and improves the coverage. Otherwise it returns the input polar.
The wing solver does not select this option automatically. The
[acceptance rule](../theory/viscous_alpha_correction.md#optional-mesh-refinement-for-missing-section-data)
gives the checks and the limits.
`extended.completion_source` identifies the source and model settings.
Past either 90 deg limit the lookup holds the last values.

Read the trust warnings for the share of span and absolute lift on
model values. The factor `polar_completion` is 0.30 times the larger
share. A read between an input end and the first added point counts.
The factor is absent when no strip uses the completion. It can reduce
trust even when Newton converges and all reads are inside the table.
Check each solution branch separately.

Past stall the section lift can fall as the angle increases. If the
vortex lattice (`model="vlm"`) then fails with a post-stall strip, it
[restarts](../theory/viscous_alpha_correction.md#vortex-lattice-restart-past-stall)
with other starts and a nonmonotone line search. A note names the restart. A
solve with an asymmetric seed does not restart.
The 3D panel coupling with strips outside a short polar table continues from
a flat target past the table ends (see [Pressure residual and
Jacobian](../theory/viscous_alpha_correction.md#pressure-residual-and-jacobian)).

If the lifting line (`model="llt"`) fails with a post-stall strip, it tries
[two restart methods](../theory/viscous_alpha_correction.md#lifting-line-restart-past-stall)
in order. Read `result.details["notes"]` to see which method found a root.

1. With `trajectory starts`, the solver uses polar crossings nearest
   the zero-lift angle to start Newton. It then solves the original
   strip equations.
2. If the first method fails, the solver uses `stall tags` to select
   a target crossing at each Newton step. It first tries the last
   converged sweep solution that passed the restart range and span
   checks. This can be a primary solution or a restart solution.

Only primary solutions can start the next primary solve. Each restart
must match the strip equations and stay in the polar table. The solver
rejects oscillating circulation, isolated stalled or attached strips,
and sharp peaks or dips in strip angle. The
[span checks](../theory/viscous_alpha_correction.md#acceptance-and-work-limit)
use the local strip spacing and chord.

If the adjacent sweep point converged and passed these checks, the
solver compares the first usable restart with
[Newton continuation](../theory/viscous_alpha_correction.md#continuation-at-a-restart)
from that neighbour. If continuation finds a different root, the
solver sets `result.details["branch_change"]`. It uses the continued
root if it passes the same checks. Otherwise it keeps the restart.
On a tie within round-off, it keeps the first acceptable restart.
Read the notes to see which root the solver selected. A change in
the post-stall strip pattern also sets this flag.

Check `result.converged` and the trust warnings at each angle.
If no restart qualifies,
the solver shows the first oscillating root inside the table for
diagnosis. If it found no such root, it returns the failed primary
iterate. In both cases `converged` is false. Do not use the loads, even
if the last residual is small. A converged primary solution can still
carry an oscillation warning. Inspect its strip angles before you use it.

`converged` is also false when a strip has a correction
(`result.details["delta"]` [rad]) of 90 deg or more. The strip equations
then have a small residual, but such a turn is not physical: a strip
needs a correction of about its own incidence to lose all its lift. This
occurs mainly when strips read outside the polar table past stall. The
note of such a state gives the largest correction and the number of
strips. Do not use the loads. The state is not a branch and does not start
the next angle of a sweep. The rule applies to the default and the
fixed-lift modes of all three models. It also applies to the two-variable
mode of the vortex lattice. There, the correction is the largest turn on the
chord: the absolute `delta` plus one half of the absolute `delta2`. See the
[limit of the
correction](../theory/viscous_alpha_correction.md#limit-of-the-correction).

An attached wing with a table that starts above the angles of the tip
strips also needs such corrections at the tips. The result keeps
`converged` when no strip is past a stall and at least one half of the span
of the surface reads inside the table. The rating is then UNRELIABLE, and a
note names the strips. Do not use the induced drag and the total drag of
such a result: the held lift at the tips can multiply the induced drag. The
lift can also be wrong, with large and with small corrections. For example, the
inner strips of a wing hold a lift that is too small when the table ends too
early. All three models thus
estimate the lift with a longer table. When the estimated error is above 5 %
of the lift and above 0.015 in `CL`, the rating is UNRELIABLE, and a note
gives the estimated lift coefficient (see the
[lift error of a short table](../theory/viscous_alpha_correction.md#lift-error-of-a-short-table)).
This check has two limits. It checks the lift only: with strips outside their
table, the drag, the side force and the moments can be far wrong, also when
the lift is right. It does not see a stall past the end of the table: the
lift can then be far too large. A time history with section polars does not
make this check. Extend the table
until it contains the angles of all strips. The lift goes to zero at a tip,
so the table must contain the zero-lift angle of the section. (The angles
`result.details["alpha_eff"]` of the held strips do not show this range.)
A sweep through the maximum lift can lose its peak when the table is a
little too short: there, some strips are past the stall and the state is
refused. Extend the table.

Each of the three passes can use `max_iter` steps.
`result.iterations` counts up to `3 * max_iter` steps, including each
change of start. If the solver selects the continued root, it also
counts up to 36 steps for continuation. It excludes other branch
searches. In `result.details`, `primary_iterations` counts the first
pass and `recovery_runs` counts restart attempts, including the
increments of a selected continuation. See `rejected_sawtooth` and
`rejected_spikes` for the rejection counts. If the solver checked
continuation, `continuation_iterations` counts its accepted Newton
steps. A reported `continuation_CL` can belong to a rejected root.

On the rectangular wing with the completed polar, both section points
can fail past stall. The result can change with the mesh and sweep.
Small changes in incidence can also change the primary Newton path.
A primary solution that fails a span check can start another primary
solve. The solver excludes it from tagged starts and restart continuation.
The restart uses a small round-off margin and fixed tie rules. These
protect against ties that can occur on other platforms. On the
reference machine they do not change the response to small changes in
incidence. There, the remaining differences come from the primary path.
At an angle within this margin of an interior lift extremum of the
polar, a restart can set the post-stall flag of the strip. This can
set a false `branch_change`, but only at an exact tie.
Two adjacent converged angles with the same stall pattern can be on
different branches. A false `branch_change` does not guarantee continuity.
See the [mesh and sweep limits](../theory/viscous_alpha_correction.md#known-limits-on-the-rectangular-wing)
before you use this model past stall.

If `result.details["non_unique"]` is true, compare the lift and strip
angles of each result in `result.details["branches"]`. Finding only
one solution does not prove uniqueness. Repeat the solve with more
strips before you use the loads.

A failed solve gets the non-convergence penalty in addition to any
completion penalty. The stall rule uses the largest and smallest input
Cl only, so a maximum at an input end counts as stall.

The automatic flap shift keeps the completion labels at the shifted
angles, so the penalty also applies on flapped strips.

## Scope

Input validation refuses leading-edge sweep with magnitude at or above
`pi/2 - SWEEP_MARGIN_RAD`, where `SWEEP_MARGIN_RAD` is 1e-6 rad.

The size checks use the physical memory of the machine as the limit
(`MAX_DENSE_MATRIX_BYTES = 16 * 1024**3` bytes when the memory is unknown).
For lattice and panel solvers the limit applies to the dense work space of
one solve: the unknown count after symmetry times the dense float64 work
arrays that the solver holds at its peak (see
[Work space of one solve](performance_limits.md#work-space-of-one-solve)).
When the estimate is above the limit, Ventorum gives a `RuntimeWarning` and
continues the solve (owner decision: warn and solve when memory is short).
The solve can be slow, and the allocation can fail. A failed allocation gives
a `MemoryError` with the estimate and the memory.

- The lattice solver checks the sum of the panel counts before it builds
  the mesh. Each surface uses its own spanwise count if given. Otherwise
  it uses the settings count with any proportional scaling. The check
  counts both halves of a symmetric surface and uses the selected
  chordwise count. The solver also checks cached lattices before assembly.
- The 3D panel solver uses the spanwise count of each surface to check the
  nominal mesh before it builds that surface. It checks the complete mesh
  before assembly, including tips and extra panels at controls.
- The Fourier solver uses the surface `n_panels` when set, else the settings
  value. It checks the quadrature work matrices and sine tables before setup.

The VLM uses a section mean line when every section of a surface has a
shape and `n_chord` is at least 2. If one surface has shapes at all its
sections or has a control, the automatic minimum is 16 chordwise panels
for the whole aircraft. This includes symmetric sections with a flat
mean line. At the same spanwise counts, 16 instead of the free-air
default of 4 gives 4 times as many panels. The dense matrix needs about
16 times as much memory. A smaller explicit count can give a poor
pitching moment. Check the moment on a finer mesh. On a main surface with
nonzero geometric camber (a mean line with nonzero ordinates or cambered
section data; a flat symmetric mean line has no camber), an explicit
count from 2 to 15 gives a trust warning without a penalty: a coarse
chordwise grid can change the sign of the pitching moment. Repeat the
case with at least 16 chord rows. On another lifting surface with nonzero
geometric camber, an explicit count from 2 to 15 gives a warning that the
mean line has too few chordwise panels to resolve the camber moment. With
one panel the VLM uses the section polar.

The lattice keeps the section angle and uses the reference chord of the
shape. The zero-lift angle now depends much less on the section point
count. For a flap given as a shape, keep the reference of the clean
section. The lattice maps each short side from the hinge to the last
panel edge. This keeps the forward part fixed and preserves the flap
drop. The lattice estimates the hinge station from the flap corner.
Check the mean line if the outline has lost this corner.
The lattice cache checks the coordinates and the stored
reference geometry. It checks the contents of a section file on each read.

- With a positive `FlightCondition.mach` the VLM applies the Prandtl-Glauert correction in the form of Goethert in free air. The compressibility penalty starts above 0.3. At Mach 0.3 the rule gives no penalty. Above 0.3 and below 0.7 the VLM gives an estimate outside the valid range. The rating is normally UNRELIABLE. Just above the limit the score can round to 0.40 (LOW). A Mach number of 0.7 or more is refused with `ValidityError`. A speed above Mach 0.3 with `mach` None or 0 is outside the envelope too: `analyze` gives a warning and the trust score gives the same compressibility penalty as a stated Mach number. A stated Mach number that differs from `V_inf` divided by the ISA speed of sound at the flight-condition density (340.29 m/s at sea level) by more than 0.05 gives a warning and a trust note, and the trust score then gives the compressibility penalty of the larger of the two Mach numbers. With body rates (p, q, r), the onset speed at the surfaces is above `V_inf`; the trust score applies the same rule to the largest local onset speed (free stream and rotation, without the induced velocity) and gives a warning when its Mach number is above 0.3.
- Attached flow. Results after stall are not reliable.
- Ventorum-2D reports surface pressure lift as `Cl` at all heights. Use this field for both terms of a ground-effect increment. `Cl_circulation` gives the separate circulation lift.
- For viscous sections, check convergence at each angle. Below a chord Reynolds number of 1e5 the solver gives a warning. A trip at the leading edge can prevent convergence. See the [measured range](../theory/ventorum_2d.md#convergence-by-chord-reynolds-number).
- The 2D viscous section solver (Ventorum-2D) has a known difference against XFOIL 6.99 at Re 1e6 for NACA 0012: more drag at small angles and less lift at 4 to 5 deg than the test limits allow. At Re 3e6 it is inside the limits. The [theory chapter](../theory/panel2d_viscous.md) gives the comparison with XFOIL.
- Ventorum-2D in float32 (`solve_viscous_batch(..., dtype="float32")`): at the default tolerance 1e-6, only part of the angles converge, because the tolerance is near the float32 round-off of the residual. The converged angles agree with float64 (the parity tests require 1e-4 on Cl and Cm and 1e-3 relative on Cd). At a closed sharp trailing edge a float32 sweep can follow the other solution branch and report no two-solution flag. Use float64 (the default, and the precision of the V1 polars) for a full polar or a closed sharp edge.
- Thin lifting surfaces, except in the 3D panel method. In the other solvers, thickness enters only through the section polars.
- Compressibility: only the vortex lattice has a correction (Prandtl-Glauert in the form of Goethert, in free air, with `FlightCondition.mach`). The lifting lines, the Fourier solver and the 3D panel method refuse `mach > 0`.
- The standard lattice solve omits leading-edge and side-edge vortex lift, wake roll-up and a fuselage. The [experimental relaxed wake](#inspect-an-experimental-relaxed-wake) is a separate steady calculation. Only the vortex-ring solvers model unsteady flow (`dynamic_derivatives`, `time_response`, `indicial_response`, `free_flight`). They use a prescribed wake.
