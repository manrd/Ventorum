# Results and trust

`analyze` returns a `SolverResult`.

| Attribute | Content |
| --- | --- |
| `totals` | Integrated coefficients: `CL`, `CDi` (Trefftz plane), `CDp`, `CD_total`, `e`, `CY`, `Cl`, `Cm`, `Cn`, the far-field diagnostics `CY_farfield` (wind axes) and `Cn_trefftz` (stability axes; both None for the Fourier solver; the 3D panel solver gives both, also with the viscous coupling), and the trust score |
| `spanwise` | One `SpanwiseResult` per surface: circulation, section lift, induced drag, effective angle of attack |
| `converged` | False if the solver did not meet its tolerance, or if a direct solve (vortex lattice, linear lifting line, Fourier) gave a non-finite circulation. For the 3D panel solver with the Morino Kutta condition (the default) it refers only to the linear solve (see [the 3D panel guide](how_to_panel3d.md)) |
| `details` | Solver data (lattice, circulation, wake direction, ground plane, dispatch) for plots and checks. `details["onset_speed_strips"]` of the nonlinear lifting line gives the indices, in `details["lattice"]`, of the strips at [round wing tips](../theory/numerical_lifting_line.md#round-wing-tips) that have the chordwise speed of the free stream |

## Accuracy of the near-field values of the lattice solvers

The lattice solvers give `CDi` and the far-field diagnostics from the Trefftz plane, and `CDi_nearfield`, `CY` and `Cn` from the forces on the surface (the near field). The near-field drag and yawing moment are less accurate than the Trefftz values. `tests/test_farfield_lateral.py::test_near_field_accuracy_of_the_lattice_solvers` measures them on flat wings of aspect ratio 8 with the vortex lattice (alpha 4 deg, cosine spacing, 24 x 4 and 48 x 8 spanwise x chordwise panels):

- `CDi_nearfield` agrees with `CDi` within 0.1 % on the straight wing. With 30 deg leading-edge sweep it is 11 % above `CDi` with 24 x 4 panels and 7 % above with 48 x 8 panels: the leading-edge suction of the discrete vortices converges slowly. Use `CDi` as the induced drag.
- With an antisymmetric aileron (5 deg on the outer 40 % of the span, alpha 3 deg) the near-field `Cn` in stability axes is 15 % below `Cn_trefftz` on both meshes; the difference does not fall with the panel count, because the model does not resolve the flow at the side edges of the flap. The difference is below the `Cn` floor of the near-field and far-field warning (below), so this case gets no warning. `Cn` stays the result value; compare it with `Cn_trefftz` when the yawing moment is important.

## Dispatch record

Every result of a lattice solver records how it was computed and why in `result.details["dispatch"]`.

| Field | Type | Description |
| --- | --- | --- |
| `device` | str | `"cpu"` or `"gpu"` |
| `precision` | str | `"float64"` on CPU; `"float32"` or `"float64"` on GPU |
| `backends` | dict | CPU: each vortex kernel (`"tensor"`, `"influence"`, `"induced"`, `"trefftz"`) mapped to its backend. `"numba-batch"` means that a solve of several cases evaluated the kernel for these cases in one batched Numba call (see below). GPU: each kernel group that ran mapped to its backend (`"warp"`, `"torch"` or `"tenuon"`), and `"dense_solve"` mapped to `"torch"` or `"tenuon"` (see below) |
| `threads` | int or None | Kernel threads of the thread that solved the case; None on the GPU |
| `workers` | int or None | Cases that ran at the same time: the size of the worker pool that solved the case, or 1 when the case or the batch ran alone; None on the GPU |
| `plan_source` | str or None | None on the GPU. On the CPU, the source of the plan that ran: `"user"` (the `n_jobs` of the user, or forced threads), `"profile"` (the tuned values of the machine profile), `"default"` (the built-in values) or `"nested"` (a worker thread whose pool plan is not known) |
| `profile` | bool | `True` if a machine profile was active during the solve, else `False` |
| `reason` | str | Plain sentence stating the dispatch decision and any fallback reason |

The batched Numba kernels run in a CPU solve of several cases on one lattice (for example the angles of a sweep) when a machine profile is active and the selected backend of the kernel is Numba, or Cython from the automatic selection. They evaluate the induced velocity at the load points of the free-air cases without a Mach number, the force velocity of the lifting line in free air, and the Trefftz-plane normal wash of the cases with the same vortex set (free air, or ground effect with images). Each case agrees to round-off with one call of the selected kernel per case (the same bits with the Numba backend). The record of the batch then gives `"numba-batch"` for `"induced"` or `"trefftz"`. The other evaluations of the same batch (for example the near field of a ground-effect case or of a case with a Mach number) use the selected backend.

The GPU kernel groups of each solver family: the vortex lattice has `"influence"` (the system matrix), `"induced"` (the velocities at the load points), `"trefftz"` and `"loads"`; the linear lifting line has `"tensor"` (the velocity tensors), `"trefftz"` and `"loads"`; the nonlinear lifting line also has `"newton"` (the Newton iterations). The GPU `"dense_solve"` entry names the solver of the dense systems. It is `"torch"` for the PyTorch linear algebra on the GPU: the batched preconditioner and the float64 and small direct solves always use it. After a manual selection of Tenuon, the Newton step solves and the large float32 direct solves use Tenuon DenseLU, and the entry is `"tenuon"` when it solved one or more systems of the batch; a tuned Tenuon choice keeps the LU of PyTorch, and the entry is then `"torch"` beside the `"tenuon"` entries of the lattice kernels. The CPU thread plan does not apply to a GPU batch, so `threads`, `workers` and `plan_source` are None. A nonlinear case that does not converge on the GPU (or whose continuation does not settle) is solved again on the CPU. Its record is a CPU record (device `"cpu"`, the CPU plan and kernel backends of that solve) with the reason `"gpu: the nonlinear solve did not converge; solved again on the cpu"` (or `"gpu: the nonlinear continuation did not settle; solved again on the cpu"`), and its `details` have no `"device"` and `"precision"` keys, as a CPU result. The loads of such a case are computed on the GPU in float64.

In `result.to_dict()` and in the agent tools, the dispatch record is included only when `detail_level="full"`. The summary and standard outputs do not have it. The keys `details["device"]` and `details["precision"]` of GPU results do not change.

At `detail_level="full"`, each agent tool that runs a lattice solve gives the key `dispatch`. A record is None for a failed case and for a solver without a record (Fourier).

| Tool | `dispatch` |
| --- | --- |
| `wing_analysis` | The record of the solve |
| `polar_sweep` | A list with one record per row of `polar_table` |
| `ground_effect` | `{"rows": [...], "free_air": ...}`: one record per entry of `rows`, and the record of the free-air case (the Irodov sweep is not included) |
| `stability_derivatives` | One record per case of `perturbed_cases` (`"base"`, `"a+"`, `"a-"`, `"b+"`, `"b-"`) |
| `mesh_convergence` | `{"points": [...], "reference": ...}`: one record per entry of `all_evaluated_points`, and the record of the reference mesh |
| `trim` | The record of the solve of the final trim point |
| `error_bars` | The record of the solve of the fine level (the user mesh) |
| `derivative_matrix` | The record of the base case |

`batch_evaluate` has no `detail_level` input, so it gives no dispatch record.

## 2D panel results

`Panel2DResult` (the inviscid 2D panel result) has an optional `details` dict field (empty by default). `ViscousResult` has its `details` dict (a list of dicts, one per angle, for an array of angles). When numbers of the result come from a 2D panel Tenuon kernel, `details["dispatch"]` is `{"backend": "tenuon"}` (in each per-angle dict for `ViscousResult` with an angle array). The key is also there when the solve took a matrix from the cache and a Tenuon kernel assembled that matrix in an earlier solve. Otherwise there is no `dispatch` key and a new `Panel2DResult.details` stays empty. The other result fields do not change.


## Trust score

Each result has a `TrustScore` with a rating (`HIGH`, `MODERATE`, `LOW`, `UNRELIABLE`), warnings and recommendations.

For steady flight, check the [sideslip warning](../theory/trust_score.md#sideslip)
for either sign of the angle. Above 5 deg in magnitude, the score is at
most 0.80. Above 10 deg, the limit is 0.60. This limit continues through
20 deg and beyond. Other checks can lower the rating further. For example,
a folded VLM wake limits the rating to MODERATE, and a strip lift jump
above 0.6 on a cambered mean line gives UNRELIABLE. A rounded tip or a
strongly swept trailing edge can let the stream in. The wake of these
strips then lies over the wing, and
[the loads can be wrong by any amount](../theory/vortex_lattice.md#strips-with-an-inflow-trailing-edge).
A large circulation of these strips gives LOW or UNRELIABLE. Check side force,
roll, yaw and their sideslip derivatives against measurements. The score
gives no error estimate for these quantities.

Check `result.totals.trust.drag_rating` before you use `CDi`, `CD_total`, L/D,
span efficiency or a performance estimate that depends on drag. This rating
normally equals `rating`. JSON, agent tools and MCP report `drag_rating` too.
For a polar or height sweep, `drag_rating_lowest` gives the lowest drag
rating of the aerodynamic results.

In ground effect, check both gaps. The first is the height of each
trailing-edge endpoint above the ground divided by its local chord. Use
the smallest ratio on all surfaces. The second is the smallest clearance
of the model divided by the largest physical chord. On a 3D panel mesh
the lower skin can be closer to the ground than the trailing edge.

- At a local trailing-edge ratio of 0.15 or less, a warning explains why
  the assumed wake height matters for induced drag.
- If either ratio is 0.10 or less, `drag_rating` is `UNRELIABLE`. The
  coefficients remain available. Do not use them for quantitative drag
  estimates. This rule leaves the overall rating for lift and moments
  unchanged. Other ground limits still apply.

At the drag limit the heuristic CDi and L/D bands use a score of zero.
The CL band keeps the overall score.

The height derivative of `Cm`, the height centre `x_h` and the Irodov margin
of a lifting line have the rating UNRELIABLE. The notes of the result and the
key `trust_rating` of each `irodov` dictionary give this rating. The overall
rating and `drag_rating` do not include it. See
[Height stability of the lifting lines](../theory/trust_score.md#height-stability-of-the-lifting-lines).

For `time_response`, `free_flight`, their batch variants and `indicial_response`, trust applies the steady section-stall limits to the worst stored load state and names its time (before step normalisation for indicial results).

- Predicted error: for the lifting line, the vortex lattice and the 3D panel method, the rating comes from a calibrated error model. It predicts the error `E` of the result (the largest of the relative CL error, half the relative CDi error and the centre-of-pressure shift in reference chords) from the aspect ratio, the sweep, the taper, the panel counts, the ground clearance and the control deflections. The rating is the band of `k * E` (`k` is a calibrated safety factor): HIGH below 2 %, MODERATE below 5 %, LOW below 15 %, UNRELIABLE from 15 %. The factor `error_model` of the trust score gives its share. When `k * E` is 2 % or more, a warning gives the value and a recommendation names the input that controls it. The lifting line has a model error that falls only slowly with the aspect ratio, so most lifting-line results are rated LOW or below; use the vortex lattice for a smaller error. See [Trust score and error bars](../theory/trust_score).
- Caps: the checks below (stall, polar range, side edges, Mach number, ground thickness and viscous effects, thick wings near the ground, convergence, saw-tooth, panel validity) can only lower the rating. They are not calibrated.

- Thick wing near the ground at low lift (vortex lattice and 3D panel method): the vortex lattice gives too much lift, and the 3D panel method gives too little. The rating is lower, and very near the ground the rating of the 3D panel method is UNRELIABLE. A note gives the direction of the error. Take the lift between the results of the two solvers. See [Rating of a thick wing at low lift](ground_effect.md#rating-of-a-thick-wing-at-low-lift).
- Stall: with tabulated section polars, the limits are the lift and the angle of the first real lift peak of each polar, counted from zero lift (see [Stall of a tabulated section polar](../theory/trust_score.md#stall-of-a-tabulated-section-polar)). A table of wide angles can have a larger lift in the deep stall; this lift is not the stall. With linear sections, the limits are a section Cl of 1.55 and an effective angle of 16 deg.
- Polar range: a section angle outside its polar table lowers the score. The end values of the table are used there.
- For a wing with aspect ratio below 2, the vortex lattice lowers the rating when the absolute angle of attack exceeds 10 deg at any sweep. Potential flow omits vortex lift at the side edges (Lamar 1974) and leading-edge vortex lift at high sweep (Polhamus 1966).
- Mach number: the speed of sound is the ISA value at the air density of the flight condition.
- Near field and far field: a warning when the near-field `CY` (wind axes) or `Cn` (stability axes) differs from `CY_farfield` or `Cn_trefftz` by more than 5 % and more than a floor (0.001 for `CY`, 0.0002 for `Cn`). `Cn` is compared only when each available side force, near and far, is at or below the `CY` floor. The warning does not change the score. A probable cause is a junction of surfaces that the mesh does not resolve, or a deflected control (the Trefftz-plane trace does not include its trailing-edge displacement). See [Forces and moments](../theory/forces_and_moments.md).
- Thick flapped sections in ground effect: the viscous alpha-correction coupling (V1) warns when a thick section polar ($t/c > 0.04$) runs with a flap deflection in ground effect below $h/c = 0.30$. The ground factor of the flap increment is a thin-airfoil value; for thick sections below $h/c = 0.30$ it can differ by more than 2 % (about 0.1 to 0.2 deg of flap shift). The warning does not change the score.
- Cambered mean-line lattice: the vortex lattice warns when the strip lift of a surface on a cambered section mean line changes by more than 0.3 between neighbouring strips. With narrow strips (for example the default 80 spanwise panels) the solve can be ill-conditioned and the loads, also the totals, can be wrong: compare with fewer, wider spanwise panels or a larger n_chord. The warning does not change the score.
- Coarse chordwise VLM grid on a cambered lifting surface: an explicit count of 2 to 15 chordwise panels per side gives a trust warning without a penalty when the surface has nonzero geometric camber (a mean line with nonzero ordinates or cambered section data). A flat symmetric mean line has no camber and gets no note. On the main surface the warning says that a coarse grid can change the sign of the pitching moment and asks to repeat the case with at least 16 chord rows. On another lifting surface the warning says that the mean line has too few chordwise panels to resolve the camber moment. The panel loads supply the camber moment in place of the polar `Cm0`, the automatic count is at least 16 on a surface with a mean line, and the score does not change.
- Far-field kernel (3D panel method): the far-field kernel is a second-moment expansion about the panel centroid. With the default finite `far_ratio` (6) in ground effect, the note says that it agreed with exact integration within about 0.03 % in lift and induced drag and about 0.035 % in the moment in the tested ground cases. With the default ratio in free air, the note appears when the spanwise panel count of the main surface exceeds 80 and quotes the tested free-air agreement (about 0.03 % in lift and induced drag and about 0.1 % in the moment). In the same cases, a finite `far_ratio` other than the default gets a note that names the active ratio and the default ratio and says that the default-ratio accuracy figures do not apply. Use `far_ratio=inf` for reference values; an infinite ratio adds no note. The far-field kernel note applies to lifting-surface results only: a body-alone result does not get it, because its figures are lifting-surface figures. The note does not change the score.
- Outer strip of closed tip in ground effect (3D panel method): in ground effect, the strip loads of the outermost strip of a closed tip are not resolved (sharp-edge feature); CL and Cm are not affected by more than the mesh error. The note does not change the score.
- Dihedral root thickness scaling (3D panel method): when the root-thickness scale factor of any station exceeds $1/\cos(75^\circ)$ ($\approx 3.86$), a `RuntimeWarning` is raised and a trust warning is recorded because the root thickness scaling is not verified above 75 deg dihedral (lift can change by more than 10 %). The check also applies to stations turned by fold guard.
- Stability tool: the trust of `stability_derivatives` covers its five cases. It has the score of the weakest case, the warnings of every case (a warning of a perturbed case names the case and its angles), and a warning when `CY_beta` of the near field and of the Trefftz plane do not agree.
- Joined surfaces: two surfaces join along the common part of their edges, also with different chords. A result gets a note when the lattice closed a gap of more than 0.5 % of the chord between two joined edges, with the size of the gap, and when it moved control points at a joint of three or more different chords. It also gets a note when two edges with different chords are near each other but not joined (for example a fin on a wing in one piece, which has no strip edge at the fin), when an edge is joined only to an interior strip edge of another surface (the join depends on the mesh), and when two nearly parallel edges are near but not joined. See [Vortex filaments](../theory/vortex_kernels.md).
- Strip widths at a joint: a result gets a note when the strips of two joined surfaces differ in width by more than a factor of 4 at their common edge. The loads then need more panels for the same accuracy, and the side force, the roll and the yaw have larger errors than the lift and the drag. The note gives the two widths. It does not change the score. See [Strip widths at a joint](../theory/vortex_lattice.md#strip-widths-at-a-joint).

:::{warning}
The uncertainty bands of the trust score are heuristic. They are not calibrated against experiments. Do not use them as error bars.
:::

## Numerical error bars

`ventorum.numerical_error_bars` solves the case on three spanwise meshes (the user mesh is the fine level) and gives each of the six force and moment coefficients a discretisation error bar. This is layer 1 of the planned error bars (see [Trust score and error bars](../theory/trust_score)).

```python
bars = vt.numerical_error_bars(wing, settings=vt.SolverSettings(n_panels=40))
print(bars.summary())
```

Each `bars.bars[name]` holds the fine-mesh value, the interval bounds (`None` when the values oscillate, give no positive order or include a non-finite value), the status (always `"numerical_only"` in layer 1), the coverage (always `None` until a calibrated layer exists) and the numerical layer contribution (state, observed order, safety factor, levels and values). The notes in `bars.notes` state the scope: spanwise discretisation error only, not an error against experiment. The moments use the selected axes (`axes="body"`, `"stability"` or `"wind"`). With proportional panels, a note names a surface that `min_panels` holds at the same panel count on two mesh levels. When the fine level has profile drag but a coarser level has no `CD_total`, the result has no `"CD"` bar and a note says why.

Use at least 16 panels per semi-span for the fine count and for each explicit surface count. If every surface sets its own count, the bar uses the main surface's actual counts for the refinement ratios. The notes give the counts of the other surfaces. A float32 solve sets a minimum half-width and a round-off limit. The notes identify the precision of each level, including a mix of float32 and float64.

With `solver="panel3d"` this Python function still varies only the spanwise count. The `ventorum_error_bars` tool with `method="panel3d"` refines both directions from the user mesh. Its levels run from coarse to fine. Its states are `monotonic`, `estimate` and `no_estimate`.

For a monotonic sequence with an observed order above 2, the half-width is three times the larger absolute change between adjacent meshes. The bar has a note. An oscillatory sequence gives no interval from three levels. The mesh convergence study applies the same rule to its relative error estimates. In a directional panel study, either direction can prevent a combined estimate.

## Input-uncertainty bars

`ventorum.input_error_bars` propagates the standard uncertainties (one standard deviation) of the flow inputs and of the linear section properties through the gradients of the six coefficients (first-order propagation, `u_c(f)^2 = J U J^T`). The expanded half-width is `k u_c` with the coverage factor `k` (default 2). This is layer 2 of the planned error bars (see [Trust score and error bars](../theory/trust_score)).

```python
bars = vt.input_error_bars(
    wing,
    settings=vt.SolverSettings(solver_type="vlm", n_panels=24, n_chord=2),
    uncertainties={"alpha": 0.002, "sections": {"Wing": {"a0": 0.05}}},
)
print(bars.summary())
```

Each `bars.bars[name]` holds the production value, the interval `[value - k u_c, value + k u_c]`, the status `"input_only"`, the coverage (always `None`, not calibrated) and the input layer contribution. `bars.bars[name].input_shares` gives the share of each input in `u_c^2` (they sum to 1 when `u_c > 0`; with correlations a share can be negative), and `gradient_methods` states the gradient method per input (`"adjoint"` or `"central differences"`).

`ventorum.gradients` uses the discrete adjoint for the VLM and the linear and nonlinear lifting lines. It supports linear or tabulated airfoils, control deflections and body rates. For the Fourier solver, central differences of the production solve give the flow-input gradients. The Fourier solver does not accept section inputs. Section inputs are also unavailable on tabulated airfoils because the table sets the section properties.

A `V_inf` or `rho` uncertainty is refused when the condition has a Mach number (`condition.mach`): the gradients are taken at the stated Mach number, so the change of the Mach number with the speed and the air temperature would be missing from the bars. Remove the uncertainty, or set `condition.mach=None` for the propagation. `ventorum.combine_error_bars(numerical, inputs)` combines a layer-1 result and a layer-2 result of the same case: the half-width is `sqrt(h_num^2 + h_input^2)`, centred on the fine-level value of layer 1, with status `"numerical_and_input"`.

With a lifting line in ground effect, the share of an `h` uncertainty in the bar of `Cm` has the rating UNRELIABLE. The notes of the result and of the bar say so, and `bars.summary()` gives the note below the table.

The two layers can use different panel counts and spacings, including surface overrides. The physical surfaces, references, condition, axes and solver must agree. Non-finite input shares become `null` in JSON.

## Trim settings

Use `TrimResult.deflections_deg` for controls that have one setting per name [deg]. If a name has different settings, use `TrimResult.surface_deflections` for that name. Each record gives the zero-based `surface_index`, the `surface` name, the zero-based `control_index` in `surface.controls`, the `control` name and its `deflection_deg`. Set that control on that surface only. The control index identifies the control when one surface has two controls with the same name. The Python result also gives the aircraft at the reported point in `TrimResult.aircraft`.

## Mesh convergence study

`ventorum.run_mesh_convergence_study` solves the case on a set of spanwise panel counts and spacing schemes and compares each level with a fine reference mesh. It gives the minimal mesh (the smallest accurate and safe level) and the recommended mesh (a level whose error is within `robustness_margin * tolerance_pct`, at least 12 panels per semi-span; a robust `"auto"` level is preferred).

```python
study = vt.run_mesh_convergence_study(wing, tolerance_pct=0.5, panel_counts=(10, 20, 40))
print(study.summary())
```

Each panel count must be below `ref_n_panels`. Give smaller counts if none of the defaults qualify. A supplied `reference_result` provides the primary condition. The study still solves the other sweep angles on the reference mesh.

If the study meets the tolerance but no accurate mesh passes the safety checks, the summary warns about the fallback mesh. The fallback minimizes the largest checked error for the target and any requested sweep. Check `recommended_mesh.is_safe` before you use the mesh.

The selection uses a deterministic cost: the total panel count, then the number of panels solved. When two levels have the same cost, the level that is evaluated first is kept (order of `spacing_schemes`, then of `panel_counts`). The measured solve times are not used, so the same case gives the same recommendation on every run and on every machine. The solve times stay in the result as information. The `efficiency_score` of a level is `(N_ref / N)^2 / (1 + e)`, with `N` the number of panels solved, `N_ref` the number of panels solved on the reference mesh and `e` the mean of the CL and CDi errors in percent.
