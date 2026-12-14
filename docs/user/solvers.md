# Solvers

| `solver_type` | Method | Use | Limits |
| --- | --- | --- | --- |
| `"auto"` (default) | Always `"vlm"` | | |
| `"vlm"` | Vortex lattice with horseshoe vortices; one or more chordwise panels; induced drag in the Trefftz plane | Any planform: sweep, dihedral, taper, twist, several surfaces, ground effect | Linear section data. A tabulated polar is used through its linear part, with a warning. |
| `"linear"` | Numerical lifting line (Phillips and Snyder, 2000) | Unswept wings of moderate to high aspect ratio | Not grid convergent with sweep or a kinked quarter-chord line (a warning is given). Refused in ground effect below h_min/c = 1. |
| `"nonlinear"` | The same lifting line, solved with Newton iteration on the section polars | Start of stall with tabulated polars on unswept wings | As `"linear"`. Far past the maximum lift a case can fail to converge; this is reported. |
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

## When to use the numerical lifting line

Check the quarter-chord line. A tapered wing can have a straight leading
edge and a swept quarter chord. Use `linear` or `nonlinear` for a straight,
unswept quarter chord at moderate or high aspect ratio. Dihedral, a gull
break and a tail do not start the sweep limit below. Use `solver="vlm"`
for a swept or cranked wing or a winglet. For viscous coupling with section polars, select
`model="vlm"` on these wings.

The numerical lifting lines and the lifting-line viscous coupling keep
the result when one quarter-chord segment of the main surface has more
than 1 deg of sweep (`ventorum.core.trust.LLT_MESH_SWEEP_DEG`). The trust
rating is then at most LOW. Even with `converged=True`, lift and induced
drag can change as you add strips. Compare lift and $C_{D_i}/C_L^2$ at
nonzero lift on successive meshes.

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

V1 solves past stall often do not converge, because the section lift
falls with the angle. Such a result gets the non-convergence penalty
in addition to the completion penalty. The stall rule uses the largest
and smallest input Cl only, so a maximum at an input end counts as
stall.

The automatic flap shift keeps the completion labels at the shifted
angles, so the penalty also applies on flapped strips.

## Scope

Input validation refuses leading-edge sweep with magnitude at or above
`pi/2 - SWEEP_MARGIN_RAD`, where `SWEEP_MARGIN_RAD` is 1e-6 rad.

The size checks use the physical memory of the machine as the limit
(`MAX_DENSE_MATRIX_BYTES = 16 * 1024**3` bytes when the memory is unknown).
For lattice and panel solvers the limit applies to one dense float64 influence
matrix. Other solver arrays need additional memory.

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
pitching moment. Check the moment on a finer mesh. With one panel the
VLM uses the section polar.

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
- Ventorum-2D in float32 (`solve_viscous_batch(..., dtype="float32")`): at the default tolerance 1e-6, only part of the angles converge, because the tolerance is near the float32 round-off of the residual. The converged angles agree with float64 (the parity tests require 1e-4 on Cl and Cm and 1e-3 relative on Cd). Use float64 (the default) for a full polar.
- Thin lifting surfaces, except in the 3D panel method. In the other solvers, thickness enters only through the section polars.
- Compressibility: only the vortex lattice has a correction (Prandtl-Glauert in the form of Goethert, in free air, with `FlightCondition.mach`). The lifting lines, the Fourier solver and the 3D panel method refuse `mach > 0`.
- Not modelled: leading-edge and side-edge vortex lift, wake roll-up, a fuselage. Unsteady flow is modelled by the vortex-ring solvers only (`dynamic_derivatives`, `time_response`, `indicial_response`, `free_flight`), with a prescribed wake.
