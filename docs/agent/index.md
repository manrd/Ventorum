# Agent guide

Ventorum has a tool interface for AI agents and automated design loops: Python calls, a command line and an MCP server. The interface is strict, so that an agent finds its mistakes at once.

## Start the server

- MCP (JSON-RPC 2.0 over stdio): `python -m ventorum.agent --mcp`
- Command line: `python -m ventorum.agent --list`, and `python -m ventorum.agent --tool NAME --args JSON`
- Python: `from ventorum.agent import call_tool`

## Rules of the interface

- **Keys carry their unit**, for example `span_m`, `root_chord_m`, `sweep_le_deg`, `V_inf_m_s`, `alpha_deg`, `rho_kg_m3`, `h_m`. Unknown or ambiguous keys (`alpha`, `aoa`, `span`, ...) are refused with a hint and the list of allowed keys.
- **Types are strict.** Numbers must be numbers and booleans must be booleans.
- **Mach number.** Steady tools that take `flight_condition` accept optional `mach` [-].
  Omit it for incompressible flow. Free-air VLM uses the same Prandtl-Glauert
  correction as `FlightCondition.mach` in Python. Trust is UNRELIABLE above
  `MACH_LIMIT_INCOMPRESSIBLE`; `check_mach_scope` refuses values from
  `MACH_LIMIT_REFUSED`. A Mach number that disagrees with `V_inf_m_s` gives
  the Python `mach_speed_mismatch` note. Lifting-line solvers and VLM in
  ground effect refuse positive Mach, as in Python. The unsteady lattice tools accept
  optional `mach` within their Python incompressible limit; they have no
  unsteady compressibility correction, and their steady base state and
  trim are incompressible too (also in ground effect). The steady panel tools refuse the key.
  For a panel time march, omit `mach` or set it to zero. The dedicated
  `ventorum_ground_effect` height sweep refuses it because its Python path
  has no Mach input. See the [tool reference](tool_reference.md) for the
  current numerical limits and the schema of each tool.
- **No explicit null in the input.** A key with the value `null` is refused with `invalid_input` that names the key, at the top level and in nested objects. Omit the key to get its default.
- **Mesh limit.** The lattice tools and all time marches accept up to 4000 panels on the full mesh. The steady panel tools allow 15000 panels on the half mesh. When the spanwise count is automatic, the tools reduce it first (see [Automatic mesh fit](#automatic-mesh-fit)).
- **Every result has a status:** `"success"`, or `"error"` with `error.type` from the table below.
- **Moment axes.** Every tool that returns moments takes an optional `axes` input (`"body"`, `"stability"`, `"wind"` or `"all"`, default `"body"`); each success result carries the field `"axes"`. `body` is fixed to the aircraft, `stability` is turned by alpha about y, `wind` is turned by beta about z so that x lies along the free stream (see `docs/user/conventions.md`). `CL`, `CD` and `CY` are relative to the free stream in every set. With `"all"` the result keeps the body-axis values and adds the three sets under `"moments"` (per row for tables). Stability derivatives give the moment derivatives (Cm_alpha, Cl_beta, Cn_beta) in the selected axes: the axes of the reference condition, held fixed while alpha and beta change. CL_alpha and CY_beta are relative to the free stream in every set; static margin and neutral point use the body-axis Cm_alpha. Exceptions: `ventorum_error_bars` does not accept `"all"`; `ventorum_dynamic_derivatives` accepts only `"body"` and `"stability"`, the axes of the mean state held fixed; the time-domain tools (`ventorum_time_response`, `ventorum_time_response_batch`, `ventorum_indicial_response`, `ventorum_free_flight`, `ventorum_free_flight_batch`) have no `axes` input and no `axes` field: their moments are in the body axes of the mean state, and the rotations of the motion input do not change the output axes.
- **Strict JSON output.** A value that is not defined (for example L/D at zero drag) is `null`.
- **Audit log:** written only if the environment variable `VENTORUM_AGENT_AUDIT_LOG` gives a file path.

## Geometry arguments: wing and aircraft

Every tool that takes a geometry takes exactly one of `wing` or `aircraft`.
The schema has no `anyOf` for `wing` and `aircraft`, because some clients drop its keys: the tool checks that exactly one is given.

- `wing`: one lifting surface (for example a main wing).
- `aircraft`: several surfaces, with reference values and a moment reference point (`surfaces` is required). For `ventorum_panel_analysis` only, `surfaces` may be an empty list (or omitted) when `bodies` is not empty: a body alone is solved and an aircraft with neither surfaces nor bodies is refused.
- Give `shape` on a surface to set the airfoil shape for all its sections. A section can override this value. Give a NACA designation such as `"2412"`, multiline coordinate text in Selig or Lednicer format, or a file path with an extension such as `"wing.dat"`. The file must exist on the machine that runs the tool. For a remote server, send the text. It has the same point and text limits as the 2D airfoil tools.
- The vortex lattice follows the mean camber line. A symmetric section has a flat mean line. A specified mean line raises the automatic chordwise panel count even for a symmetric section. Set the same `n_chord` when you compare shapes. The 3D panel solver uses the section shapes for the closed surface mesh.

If you give both `wing` and `aircraft` or omit both, the tool returns `invalid_input`.

For steady lattice solves in free air or above flat ground, add
[slender bodies](../user/how_to_bodies.md) in `aircraft.bodies`. Each object requires increasing `x_m` stations and
the full dimensions `width_m` and `height_m`. Use `z_center_m` for vertical
offsets. All station arrays must have the same length. The limits on the
body count and station count match those on surfaces and sections.
Optional keys are `name`, `position_m`, `roll_deg`, `pitch_deg`, `yaw_deg`,
`mirror_y`, `separation_x_m` and `profile` (`linear` or `spheroid`).

`body_loads` gives the isolated loads in input order, with the ground
image in ground effect. `body_induced_loads` gives the load of each body in
the field of the lifting surfaces, with the same keys. Its side force,
rolling moment and yawing moment are zero. Its lift is zero if each surface
is a wing or a V-tail that passes through the body with its complete chord.
The totals contain both. Each row gives
`force_N` and `moment_N_m` in geometry axes, `CL` and `CY` in wind axes,
and `Cl`, `Cm` and `Cn` in body axes for every choice of `axes`.
`body_wash` names the surfaces that receive wash. Sweeps and batches
give this information in each successful row. An empty list gives the
same output as an omitted list.

Use `ventorum_wing_analysis` for the vortex-lattice and lifting-line solvers.
Use `ventorum_panel_analysis` for the 3D panel method.
Both tools accept `settings.spacing` for the spanwise panel distribution.
The default `"auto"` selects the spacing for the method and the surface.
Use `"cosine"` to cluster panels at the root and tip, `"half-cosine"` at the tip,
or `"root"` at the root. The other schemes are `"uniform"` and `"power"`.
The schema lists the aliases that the Python solver accepts.
`settings_used.spacing` repeats the setting.
The Fourier solver has no spanwise panels and ignores the spacing.
If you give a spacing other than `"auto"` with it, `settings_used.spacing_note` says so.

- **Surface names are unique.** Two surfaces with the same `name` are refused with `invalid_input`: the inputs and outputs that name a surface would be ambiguous. Surfaces without `name` get the names `Wing`, `Surface_2`, `Surface_3`, ...; a mirror copy gets the name of its surface with ` (mirror)`.
- **Dihedral of a symmetric surface.** A symmetric surface needs `|dihedral_deg|` at most 89. Nearer to 90 its two halves lie on the plane y = 0, and the call is refused with `invalid_input`. For a fin, set `symmetric: false`.

In `ventorum_batch_evaluate`, each item of `candidates` is an object with exactly one of the keys `wing` or `aircraft`, for example `{"wing": {"name": "AR8", "span_m": 8.0, "chord_m": 1.0}}`.

Example with `wing`:

```json
{
  "wing": {
    "span_m": 12.0,
    "root_chord_m": 1.6,
    "tip_chord_m": 0.8
  }
}
```

Example with `aircraft`:

```json
{
  "aircraft": {
    "surfaces": [
      {"name": "wing", "span_m": 12.0, "root_chord_m": 1.6, "tip_chord_m": 0.8},
      {"name": "tail", "span_m": 4.0, "chord_m": 0.7, "position_m": [4.6, 0.0, 0.3]}
    ],
    "ref_point_m": [0.45, 0.0, 0.0]
  }
}
```

## Work budget

For bodies, each lattice solve also counts the momentum samples at
the ends and middle of each interval. Before the solve, the tool uses
the solver's adaptive quadrature to count the sources for each set of
wash targets. These sets include the control points, bound segments,
chordwise legs and both strip stations on exposed surfaces. The estimate
uses both halves of the mesh and allows for repeated evaluations of
the onset velocity. An angle sweep uses the same count at each angle.
Trim projects the work from the initial geometry.

- **Work units.** One unit is one evaluation of an influence kernel for one target and one source element. One solve of a lattice with N panels costs N^2 units. The work of a call is the sum over all solves that the call will run (sweep angles, heights, mesh levels, batch candidates, derivative steps). The unsteady tools also count the wake kernel evaluations and the LU factorisations (an LU factorisation of N unknowns counts N^3 / 600 units, about 200 floating-point operations per kernel evaluation).
- **Budget.** A call whose estimated work is above 200000000 units is refused with `error.type` `invalid_input` before any solve. The message gives the estimate, the budget and how to reduce the work: fewer angles (smaller range or larger `alpha_step_deg`), fewer heights, fewer mesh levels or spacing schemes, fewer candidates, or fewer panels (smaller `n_panels` or `n_chord`).
- **Scope.** The budget covers `ventorum_wing_analysis`, `ventorum_polar_sweep`, `ventorum_ground_effect` (heights plus free air plus 9 Irodov solves per height; when that is above the budget, 9 Irodov solves at the lowest valid height only), `ventorum_stability_derivatives` (5 solves, 14 in ground effect with the Irodov solves), `ventorum_derivative_matrix` (the real solves times N^2: in free air 5 static, 1 + 2 n control (n controls) and 7 rate solves, so 13 + 2 n with all groups; in ground effect 9 static and height solves instead of 5, so 17 + 2 n), `ventorum_dynamic_derivatives` (see below), `ventorum_time_response` (for VLM, `(3.5 + 1.5 [controls]) * n_bound * n_strips * (n_steps * n_initial_wake + n_steps (n_steps + 1) / 2)` kernel evaluations of the wake on the bound rings, the load points and the trailing edge, times 2.3 in ground effect, plus the bound influences and the LU factorisation, once or at each step in ground effect or with a control surface; `n_initial_wake = 0` for `"impulsive"` and `ceil(L0 / dx_w)` for `"steady"`; `dx_w` is the mean trailing-edge panel length of the lattice), `ventorum_indicial_response` (two such marches: the step and the mean state), `ventorum_free_flight` (`max_subiterations` times the time-march value, default 20: the worst-case coupling sub-iterations per step), `ventorum_time_response_batch` and `ventorum_free_flight_batch` (the sum of the single-case work estimates over `cases`), `ventorum_batch_evaluate`, `ventorum_mesh_convergence` (levels times the angles that are really solved), `ventorum_trim` (`(max_iterations + passes) * (1 + 2 * n_unknowns) * N^2`, with 2 unknowns in longitudinal trim and 4 in lateral trim; `passes` is 3 (`GROUND_N_CHORD_MAX_PASSES`) in ground effect with the automatic `n_chord` of the vortex lattice, else 1; N is the panel count at the start point) and `ventorum_error_bars` (`N1^2 + N2^2 + N3^2` of the three spanwise levels, plus `(1 + 2 max(1, k)) N1^2` with `input_uncertainties`, k = number of flow inputs). `ventorum_tune_machine` and `ventorum_undeformed_nodes` are outside the budget.
- **Panel time marches.** The time-domain tools count the full mesh with the tip, hinge and transition panels, even if symmetry permits a half-mesh solve. The count includes source and doublet influences, wake rows, ground images, LU factorizations and triangular solves. Each new wake row adds one right-hand side per strip to the body solve. The estimate allows a new image matrix at each step in ground effect. It also allows a full matrix update when a control moves and a second update to restore the accepted mesh in free flight. A steady start uses one long row. A shorter initial wake does not reduce the panel work estimate. The indicial estimate includes the reference march and the steady perturbations. Free flight reserves the maximum coupling iterations. The batch limit applies to the sum over all cases.
- **Dynamic derivatives.** For `ventorum_dynamic_derivatives`, let `N` be the planned bound ring count, `n_k` the number of reduced frequencies and `n_c` the number of control modes. The wake has `n_wake = n_strips * max(1, round(wake_chords * c_ref / dx_w))` rings. Here `dx_w` is the strip-width-weighted mean trailing-edge panel length in m and `c_ref` is the reference chord in m. The estimate assumes a loaded mean state. Add the following terms and round the total up to the next whole unit.
  - The wake and bound rings cost `g * ((40 + 45 * n_c) * N * n_wake + (10 + 12 * n_c) * N^2)` units. The factor `g` is 1 in free air and 2.1 in ground effect.
  - In ground effect only, add `0.75 * (1 + n_c) * N^2 * n_chord` for the image work. Here `n_chord` is the planned chordwise panel count.
  - Add `(n_k + 2) * N^2 + 2 * N^3 / 600` for the frequencies, the zero-frequency limit, the small-frequency probe and two LU factorisations.
- **Automatic mesh fit.** See [Automatic mesh fit](#automatic-mesh-fit): when the spanwise count is automatic, a call above the budget gets fewer spanwise strips instead of a refusal.
- **Panel method budget.** Dense LU factorization costs N^3 / 3 operations for N solved panels per configuration (the half mesh when the solver folds the symmetry; the full mesh with sideslip or an asymmetric surface). `ventorum_panel_analysis` and `ventorum_error_bars` with `method` `panel3d` (the sum over its 5 meshes) use module constants `MAX_PANEL_PANELS = 15000` panels and `MAX_PANEL_CALL_WORK = 2.0e12` operations. A call that exceeds either limit is refused before any solve.

## Trust and stability verdicts

Every tool that solves gives the trust rating and the warnings of the solver result. The ratings are `HIGH`, `MODERATE`, `LOW` and `UNRELIABLE`. They come from an error model calibrated against known-answer cases, with uncalibrated envelope rules as caps (see the trust score chapter of the theory manual): read the warnings.

- `ventorum_wing_analysis`, `ventorum_panel_analysis`, `ventorum_trim`, `ventorum_derivative_matrix`, `ventorum_dynamic_derivatives`, `ventorum_error_bars` (the fine level, the user mesh) and `ventorum_mesh_convergence` (the recommended mesh, else the reference mesh: see `trust_of`) give `trust` with `score`, `rating`, `warnings`, `recommendations`, `factors` and the heuristic bands.
- Set `settings.fixed_control_points` to true to keep the control points at three quarters of each panel in a multi-row vortex lattice and to match the section lift slope `a0` with a strip incidence correction. The default is false (the control-point shift). A one-row lattice keeps the shift: then `settings_used.fixed_control_points` is false and the result has a note. In ground effect the solve refuses a feedback that amplifies a strip mode by more than 10. An amplification from 2 to 10 gives a trust warning and a penalty.
- Set `settings.section_point` only with `settings.solver` `"linear"` or `"nonlinear"`. Other solvers refuse it, and it cannot go with `fixed_control_points`. The value `"weissinger"` (default) evaluates the section at the three-quarter chord of every surface. The value `"quarter_chord"` uses the classical Phillips and Snyder line, which drifts with the strip count on a swept wing. The value `"auto"` uses Weissinger points only on a surface with more than 1 deg of quarter-chord sweep, so the result can step at 1 deg. The time-march tools do not take this key. Each lifting-line result gives the rule that it used in `settings_used.section_point` (see [Choose the section point](../user/solvers.md#choose-the-section-point)).
- Set `settings.asymmetric_seed` in [0, 1) (default 0) to start a solve with a left-right difference: relative for the nonlinear lifting line, an absolute angle offset in degrees for the V1 lattice coupling. A non-zero seed turns the symmetry fold off. The nonlinear lifting line and the V1 lattice coupling support it; the validator refuses a non-zero value with another solver. The result reports `details["asymmetry"]` and a note. A seed selects a root; it cannot prove that no asymmetric root exists. The tools pass the field to the Python solver.
- Set `settings.report_condition` to true to request the 1-norm condition estimate of the system matrix [-]. The default is false. The vortex-lattice and linear lifting-line solvers compute the estimate on the CPU. The output repeats the setting in `settings_used.report_condition`. An estimate above 1e10 gives a trust warning because the circulation can lose about 10 of the 16 float64 digits.
  - `ventorum_wing_analysis` gives `metrics.condition_number`. The trim tool gives `condition_number` at the reported trim point.
  - `ventorum_polar_sweep` gives `condition_number` in each valid row of `polar_table`. At every detail level, `polar_summary` gives `condition_number_max` and `condition_number_alpha_deg_at_max` [deg].
  - `ventorum_ground_effect` gives `condition_number` at each valid height and in `free_air`. At every detail level, `summary` gives `condition_number_max` and `condition_number_h_m_at_max` [m].
  - If the estimate or the maximum is null, the same object gives `condition_number_reason`. It identifies the solver or GPU precision, a nonfinite estimate or a missing solve result.
- `ventorum_polar_sweep` takes `hysteresis` (default false) with solver `"nonlinear"`: the rows are the up branch. Each row gives `hysteresis` with `other_CL`, `differ` and `differing_deg` [deg]; the descending pass can lower the trust rating and its note gives the `Hysteresis` label in the row `warnings`.
- `ventorum_polar_sweep`: each row of `polar_table` gives `trust_score`, `trust_rating` and `warnings`, the short labels of its warnings (for example `"Severe stall risk"`; at most 3, the count of the others in `warnings_not_shown`). `polar_summary` gives `trust_rating_lowest`, `trust_score_min`, `trust_alpha_deg_at_lowest` and `warnings`: each kind of warning once, as `{"warning": full text at the angle with the lowest score, "alpha_deg": [angles that have it]}` (at most 6, the count of the others in `warnings_not_shown`). These summary keys are also at `detail_level="summary"`, which has no `polar_table`. The executive summary names the lowest rating, its angle and its first warnings.
- `ventorum_ground_effect` and `ventorum_batch_evaluate`: each row gives `trust_score`, `trust_rating`, `warnings` and `converged`; the ground-effect summary gives the lowest rating.
- `ventorum_stability_derivatives`: `trust` covers the five cases. At `detail_level="summary"` it is compact: `score`, `rating`, `warnings` (at most 6) and `warnings_not_shown`. `stepped_trust_min` gives the stepped case with the lowest trust (`case`, `rating`, `score`, `base_rating`, `base_score`) when a stepped case has a lower trust than the base case, else `null`; `notes` then includes a note naming that case.
- `ventorum_derivative_matrix`: `trust` is the trust of the base case. `stepped_trust_min` gives the stepped case with the lowest trust across all groups (`case`, `rating`, `score`, `base_rating`, `base_score`, `group`) when a stepped case has a lower trust than the base case, else `null`; `notes` then includes a note naming that case.

**Irodov height-pitch margin.** Near the ground the lift changes with the angle of attack and with the height. Longitudinal static stability needs the height aerodynamic centre `x_h` ahead of the pitch aerodynamic centre `x_alpha`: `irodov_margin = (x_alpha - x_h)/c_ref > 0` (R. D. Irodov 1970). The criterion applies when the moment reference point is the centre of gravity.

A lifting line (`settings.solver` `"linear"` or `"nonlinear"`) does not model the shift of the lift with the height. Its `x_h` and its margin have the rating UNRELIABLE at every height, and the margin is usually too large. Use `"vlm"` for height stability. The key `irodov.trust_rating` of `ventorum_ground_effect` and `ventorum_stability_derivatives`, and `diagnostics.irodov.trust_rating` of `ventorum_derivative_matrix`, give the rating of the margin for each solver (`null` without a margin). `ventorum_ground_effect` also gives `trust_rating` `"UNRELIABLE"` and `trust_score` 0 in each row of `irodov.rows`; the trust of the aerodynamic rows and of the summary does not include this rating. `ventorum_stability_derivatives` gives the rating in `irodov.note`, `notes`, `stability_assessment` and the executive summary. `ventorum_derivative_matrix`, and `ventorum_error_bars` with an uncertainty `h_m`, give it in `notes`.

- `ventorum_ground_effect` computes the margin at each valid height with the library function `height_derivatives`: local central differences about the state of the row (alpha +/- 0.5 deg at constant height of the pivot, h +/- 5 % of the smallest clearance at constant attitude) on the same chordwise mesh. The spacing of `heights_m` does not change the margin, and one height is enough. Each row of `irodov.rows` gives `h_m`, `pivot_h_m` (height of the pivot), `x_alpha_m`, `x_h_m`, their values over c, `irodov_margin`, `verdict` and `h_step_m`; `detail_level="full"` adds `derivatives` (`CL_alpha_per_rad`, `Cm_alpha_per_rad`, `CL_h`, `Cm_h`). `irodov.headline_h_m` is the lowest height with a margin, and `irodov.trust_rating` is the rating of this margin; `irodov.computed_at` is `"every valid height"`, or `"lowest valid height"` when the work budget does not allow the 9 solves at every height (the other rows then have the verdict `"not computed (work budget: only the lowest valid height)"`). The executive summary gives the headline margin and says when the verdict changes with height.
- `ventorum_stability_derivatives` with `flight_condition.h_m` adds `irodov` (`x_alpha_m`, `x_h_m`, `irodov_margin`, `verdict`, `trust_rating`, `h_step_m`, `alpha_step_deg`, `pivot_point_m`, `note`) with the CG as the pivot. In ground effect the static margin alone is not the static stability criterion, so the pitch verdict is the Irodov verdict: `stability_assessment.pitch` starts with `"statically stable in height and pitch"` or `"statically UNSTABLE in height and pitch"` and gives the static margin as information, and `stability_assessment.height_pitch_irodov` gives the verdict. The executive summary says `"Pitch in ground effect: ..., Irodov margin ...; the static margin alone is not the static stability criterion near the ground."` In free air the verdict is the static margin, as before.
- The library grid tool `GroundEffectSweepResult.compute_stability_derivatives` takes the height derivatives from the height grid. It gives `h_step_over_clearance` and a `warnings` entry when the height step is more than 0.1 of the smallest clearance.

## Error types

| Exception | `error.type` | Meaning |
| --- | --- | --- |
| `ValueError` from the input checks (includes `InputError` and `VentorumError`, for example an absurd position such as 1e300 m). `InputError` is one class, `ventorum.core.errors.InputError` (also `ventorum.InputError` and `ventorum.agent.InputError`); the tool checks and the solver input checks raise it. | `invalid_input` | The input does not agree with the schema or the validity limits. |
| `numpy.linalg.LinAlgError` | `invalid_input` | The linear system is singular. This usually happens with overlapping or degenerate geometry; check the mesh for duplicate or zero-area panels. |
| `ValidityError` | `invalid_method` | The selected method is not valid for this case (for example the Fourier solver in ground effect). |
| `GroundStrikeError` | `ground_strike` | The aircraft touches or crosses the ground plane; no result is computed. |
| Any other exception | `internal` | An unexpected failure. The message gives the exception type and text. |

## Machine capabilities and tuning

`ventorum_machine_capabilities` takes no input. It reports public hardware data, kernel backends, Cython thread mode (`openmp`, `python` or null) and the torch device (or null). `gpu.available` reports detection. Check `gpu_pipeline.available` to plan a GPU solve. The summary gives the pipeline device, precision and reason for any refusal. When the selected GPU kernels cannot run (a manual Tenuon selection), `gpu_pipeline.kernels_reason` gives the reason, and GPU solves are refused. A GPU listed by `nvidia-smi` can be unavailable to PyTorch.

The profile status (`none`, `valid`, `other machine`, `old schema` or `disabled`) describes this process. For a valid profile, `profile.ventorum_version` identifies the version that wrote it. The advice tells you when the file is newer than the loaded state. No tool returns a machine identifier or fingerprint. In a lattice dispatch record, `dispatch.profile` is true when a profile is active and false otherwise.

`ventorum_tune_machine` takes two booleans, `quick` and `save`. Both default to true. A quick run is shorter and corresponds to `ventorum-tune --quick`. Set `quick` to false for a full run. A full run takes many minutes (more than ten on the reference machine). When `save` is true, the tool writes the profile and returns only the file name in `profile_path`. If the system refuses the file, the payload has no `profile_path` and the summary says so.

Tuning blocks the agent server and is outside the work budget. The tool returns `invalid_input` if `VENTORUM_DISABLE_AUTOTUNE` disables tuning or another tool call is in progress. Other calls in the same process receive `invalid_input` while tuning runs. With float32, the GPU results agree with the float64 results of the CPU within the parity tolerance of the GPU tests, 2e-5 relative; [Select the precision](../user/how_to_gpu.md#select-the-precision) gives the measured differences and their cases.

## Control surfaces

- A surface object takes an optional `controls` key: a list of 1 to 10 objects with `name` (string, required, unique on the surface), `eta_start` and `eta_end` (span limits as fractions of the semi-span, no unit, defaults 0 and 1), `hinge_x_c` (hinge position as a fraction of the local chord, no unit, larger than 0 and smaller than 1, default 0.75), `deflection_deg` (degrees, positive = right-hand rotation about the hinge axis: trailing edge down on a horizontal surface, trailing edge to +y on a fin; range -30 to 30, default 0) and `symmetric` (boolean, default true; false = opposite deflection on the left copy, an aileron). All tools that take a geometry accept them with no other change. A surface with `mirror: true` gives the controls to both copies.

## Node displacements and undeformed nodes

- Tools that use the 3D panel method return `invalid_input` if any value in `le_m` or `te_m` is non-zero. Use the vortex lattice method for a displaced surface.
- A surface object takes an optional `node_displacements` key with `le_m` and `te_m` (leading-edge and trailing-edge node displacements in metres, one `[dx, dy, dz]` triple per strip edge of the defining half, from root to tip) and the optional key `eta` (span stations as fractions of the semi-span, no unit). `le_m` and `te_m` must have the same length. The number of items must equal the number of strip edges of the defining half for the solver and settings of the call.
- If both arrays contain only zeros, the tool uses the same mesh and gives the same results as when you omit `node_displacements`. Lattice tools check the array lengths and any supplied `eta` against the original mesh before automatic fitting. A non-zero displacement fixes the spanwise count because each vector belongs to one station.
- `ventorum_undeformed_nodes` (`wing` or `aircraft`, `settings`): returns the `eta` stations (no unit) and the `le_m` and `te_m` node coordinates (metres) of each surface, with `n_edges`. Use it to build `node_displacements`. The Fourier solver has no lattice nodes, so this tool refuses it with `invalid_method`. No solve runs, so this tool is outside the work budget.

## Trim

- `deflections_deg` gives the setting [deg] by control name when all controls of that name agree. If they differ, the name is absent from this map. Use each entry in `surface_deflections` to set only the specified `control` on `surface` to `deflection_deg`. The zero-based `surface_index` refers to the aircraft after expansion of mirror copies. The zero-based `control_index` gives the position of the control in the `controls` list of that surface. The list is empty when all settings can be applied by name.
- `ventorum_trim` (`wing` or `aircraft` with the named controls, `CL_target` (no unit), `pitch_control` (string), optional `roll_control` and `yaw_control` (strings, both or neither), `flight_condition` (`alpha_deg` is the start point of the iteration), `alpha_bounds_deg` (degrees), `max_iterations` (count), `settings`, `detail_level`, `axes`): angle of attack (degrees) and control deflections (degrees) for the target lift coefficient with zero moments, by Newton's method. The solves run on the selected device; the payload states the device and the precision (in float32 the tolerances are at least 1e-6). A target that is not reached is not an error: the payload has `"status": "success"`, `"trim_status"`, `"trimmed"` false and the notes. `max_iterations` is the limit of the Newton steps in total over all passes (a trim in ground effect with the automatic `n_chord` can do up to 3 passes). With `detail_level` `standard` or `full`, the payload gives `residual_history` (all passes joined) and `pass_residual_histories` (one list per pass). The work estimate is `(max_iterations + passes) * (1 + 2 * n_unknowns) * N^2` (2 unknowns in longitudinal trim, 4 in lateral trim; `passes` is 3 in ground effect with the automatic `n_chord` of the vortex lattice, else 1; each evaluated point costs one solve and a Jacobian of `2 * n_unknowns` solves); reduce the work with fewer panels (smaller `n_panels` or `n_chord`) or a smaller `max_iterations`.

## Numerical and input error bars

- `ventorum_error_bars` (`wing` or `aircraft`, `flight_condition`, `settings` (`n_panels` is the fine level N1, at least 16), `axes` (`body`, `stability` or `wind`; `all` is refused), `detail_level`, `input_uncertainties`): layer-1 numerical error bars of the six force and moment coefficients from three spanwise mesh levels. When `input_uncertainties` is omitted, only the numerical layer is included and `status_of_bars` is `numerical_only`.
- `input_uncertainties` gives the layer-2 standard uncertainties (one standard deviation, never negative), with the unit in each key name: `alpha_deg`, `beta_deg`, `phi_deg` [deg], `V_inf_m_s` [m/s], `rho_kg_m3` [kg/m^3], `h_m` [m] (ground effect only), and `sections`, a JSON object of surface name to `a0_per_rad` [1/rad], `alpha_L0_deg` [deg], `Cd0` [-], `Cm0` [-]. The tool converts the angles to rad. The input layer is combined with the numerical layer by root sum of squares and `status_of_bars` is `numerical_and_input`. An error message gives the value in the unit of the input.
- The work estimate is `N1^2 + N2^2 + N3^2`, plus `(1 + 2 max(1, k)) N1^2` for the input layer (one solve, then the adjoint or two solves per flow input; k = number of flow inputs). Reduce the work with fewer panels (smaller `n_panels`).
- `method` selects the solver family. Use `lattice` (the default) with `settings`, or `panel3d` with `panel_settings`. The panel study accepts `n_chord` (default 40), `n_panels` (default 80), `panel_kutta` (`"morino"` only), `panel_backend`, `panel_ground_solver`, `panel_cache` and the body mesh counts `panel_body_n_rings` and `panel_body_n_circ`. The study uses automatic spacing. With `panel3d`, the tool refuses `settings` and `input_uncertainties`. With `lattice`, it refuses `panel_settings`.
- **3D panel bars.** The user mesh is the coarsest level, not the fine level. The tool refines the chordwise and the spanwise panel count separately (3 levels each at ratio 1.5, so 5 solved meshes) and gives, per coefficient, the error estimate of the user mesh: the sum of the chordwise and the spanwise estimates (separable error model, see the theory manual of Ventorum-3DP). With `method="panel3d"`, `aircraft.bodies` accepts slender bodies under the 3D panel release rule (a body clear of every lifting surface, or without sideslip one mid wing that crosses one body of revolution), and the body panels are counted per mesh in the study's solved panel counts, mesh limit and work estimate. The study refines the lifting surfaces only and keeps the two counts of the body mesh, so the bars do not include the error of the body mesh. `notes` and the summary say this, and the trust factor `body_resolution` rates the body mesh. The output has the same fields as for the lattice: `error_bars` (`bars` with `value`, `interval_low`, `interval_high`, `status` `numerical_only`, `layers.numerical` with `half_width`, `state` and `f_extrapolated`, and `notes`), `levels` (the spanwise levels, user mesh first), `notes`, `status_of_bars`, `trust`, `device`, `precision`, `condition_used`, `settings_used` and `axes`. It adds `chord_levels`, `meshes` (`[n_span, n_chord]` of each solved mesh) and `mesh_convergence` (the chordwise and the spanwise convergence of each coefficient). The `state` of a bar is `monotonic` (both directions monotonic), `estimate` (both directions give an estimate) or `no_estimate` (a direction gives none: the bar has no interval). `CD` is the induced drag of the Trefftz plane, as in `ventorum_panel_analysis`.
- **Mesh part only.** The panel bars give the mesh (discretisation) part only. The model-form error is not implemented, for the panel method and for the lattice solvers; the bars are not an error against experiment. The notes and the summary say this.
- **Panel budget.** The panel study counts `N^3 / 3` operations for each of the 5 meshes (N solved panels of that mesh) against `MAX_PANEL_CALL_WORK`, and each mesh against `MAX_PANEL_PANELS` half-mesh panels. The finest meshes have about 2.25 times the panels of the user mesh, so the study costs about 30 solves of the user mesh, and the default panel mesh is above the budget. Give a smaller `n_panels` or `n_chord`.

## Mesh convergence

- `ventorum_mesh_convergence` (`wing` or `aircraft`, `flight_condition`, `tolerance_pct` (percent), `target_metric`, `panel_counts`, `spacing_schemes`, `alpha_sweep_deg` (degrees), `ref_n_panels`, `solver`, `detail_level`): spanwise mesh convergence study against a fine reference mesh. It gives the smallest mesh within the tolerance (`minimal_mesh`) and the recommended mesh (`recommended_mesh`, `recommended_settings`). When no level meets the tolerance, `converged` is false and there is no recommended mesh.
- The selection is reproducible. It uses a deterministic cost (total panel count, then panels solved), not the measured solve time. When two levels have the same cost, the level evaluated first is kept (order of `spacing_schemes`, then of `panel_counts`). Two calls with the same arguments give the same recommended mesh. The `solve_time_ms` values are information only.

## Automatic mesh fit

- **When.** The spanwise count is automatic when `settings` has no `n_panels` and no surface has its own `n_panels`. A lattice tool with an automatic spanwise count and a call above the mesh limit (4000 panels for the largest planned mesh of the call) or above the work budget reduces the spanwise strips first. A wing with a control has at least 16 automatic chordwise panels; the fit keeps them.
- **Rule.** All surfaces get the same spanwise count per semi-span (one settings value, so the spanwise proportions between surfaces stay). The count is the largest one that fits both limits. The floor is 4 strips per semi-span (16 for `ventorum_error_bars`, whose fine level is the spanwise count). Only at the floor is an automatic `n_chord` reduced to the mesh limit, as for a spanwise count of the caller; above the budget at the floor, the call is refused. The work estimate does not change.
- **One mesh.** All the cases of one call (the steps of a finite difference, the angles of a sweep, the heights and free air, the cases of a trim) use the one fitted spanwise count. In `ventorum_batch_evaluate` all the candidates with an automatic spanwise count use one count; a candidate with a surface `n_panels` keeps its count.
- **Counts of the caller.** A spanwise or chordwise count that the caller set is never changed. A call with a spanwise count of the caller above the budget is refused with `invalid_input`, and an automatic `n_chord` above the mesh limit is reduced, as before.
- **Report.** `settings_used.n_panels` is the count of the settings that the call used. A surface can set its own `n_panels`, so `settings_used.surface_mesh` gives the mesh of each surface of the solved lattice: `name`, `n_panels` (spanwise strips per semi-span, as the surface key) and `n_strips` (all spanwise strips of the surface, both halves of a symmetric surface). It is present when the result has a vortex lattice (not for the Fourier and the 3D panel solvers). `settings_used.mesh_note` (or `mesh_note` of each ranking in `ventorum_batch_evaluate`) gives the old and new spanwise counts, the strips of all surfaces, the chordwise count that was kept and the reason (the mesh limit, the work budget or both).
- **Scope.** `ventorum_wing_analysis`, `ventorum_polar_sweep`, `ventorum_ground_effect`, `ventorum_stability_derivatives`, `ventorum_derivative_matrix`, `ventorum_dynamic_derivatives`, `ventorum_time_response`, `ventorum_time_response_batch`, `ventorum_indicial_response`, `ventorum_free_flight`, `ventorum_free_flight_batch`, `ventorum_batch_evaluate`, `ventorum_trim` and `ventorum_error_bars`. `ventorum_mesh_convergence` does not fit: its spanwise counts are the levels of the study.

## Full aerodynamic derivative matrix

- `ventorum_derivative_matrix` (`wing` or `aircraft`, `flight_condition`, `settings`, `groups`, `controls`, `axes`, `x_cg_m`, `detail_level`): full aerodynamic derivative matrix of one flight state. Deflections in degrees in the agent input; derivative output per rad, with the unit in each key name (`..._per_rad`) for angles and deflections, and dimensionless for height and rates. The matrix is returned as a dictionary of rows (`CL, CD, CY, Cl, Cm, Cn`) keyed by column label. Output includes `units`, `methods`, `axes`, `diagnostics`, `trust`, `stepped_trust_min` (the lowest-trust stepped case across all groups when lower than the base case, else `null`) and trust notes.
- `diagnostics` has the unit in each key name: `static_margin_fraction` and `neutral_point_x_m` (body-axis Cm_alpha), `irodov_margin` and `irodov` (`x_alpha_m`, `x_h_m`, `irodov_margin`, `verdict`, `trust_rating`) in ground effect, and `controls`, one entry per control name with `CY_farfield_delta_per_rad`, `Cn_trefftz_delta_per_rad` and the near/far `warnings`.
- All the cases of one call use one mesh. An automatic `n_chord` is resolved once over all the cases. When the mesh is above the panel limit or the call is above the work budget, an automatic spanwise count is reduced first (see [Automatic mesh fit](#automatic-mesh-fit)), and `settings_used.mesh_note` says so.
- In the stability and wind axes, the static, height and control columns turn only their moment rows; the rate columns turn with the rates, so each column equals its source function in the same axes.

Example call:

```python
from ventorum.agent import call_tool

res = call_tool("ventorum_derivative_matrix", {
    "wing": {
        "span_m": 10.0,
        "chord_m": 1.0,
        "controls": [
            {"name": "elevator", "hinge_x_c": 0.75, "deflection_deg": 1.0},
        ],
    },
    "flight_condition": {"V_inf_m_s": 30.0, "alpha_deg": 3.0},
    "settings": {"n_panels": 12},
    "detail_level": "standard",
})
print(res["executive_summary"])
print("CL_alpha:", res["matrix"]["CL"]["alpha_per_rad"])
```

Example output (abridged: the rows CD, CY, Cl and Cn and the keys `rows`, `notes`, `trust`, `stepped_trust_min`, `condition_used`, `settings_used`, `device` and `precision` are not shown; produced by the call above on the CPU):

```json
{
  "status": "success",
  "executive_summary": "[Ventorum RESULT] Derivative matrix of Wing in body axes: 6 columns (alpha, beta, delta:elevator, p_hat, q_hat, r_hat). Computed on cpu in float64.",
  "columns": ["alpha", "beta", "delta:elevator", "p_hat", "q_hat", "r_hat"],
  "units": {"alpha": "1/rad", "beta": "1/rad", "delta:elevator": "1/rad", "p_hat": "-", "q_hat": "-", "r_hat": "-"},
  "methods": {"alpha": "central, 0.5 deg", "beta": "central, 1 deg", "delta:elevator": "central, 1 deg",
              "p_hat": "central, 0.01", "q_hat": "central, 0.01", "r_hat": "central, 0.01"},
  "axes": "body",
  "matrix": {
    "CL": {"alpha_per_rad": 4.829238, "beta_per_rad": 0.0, "delta:elevator_per_rad": 2.911972,
           "p_hat": -0.0, "q_hat": 7.324672, "r_hat": 0.0},
    "Cm": {"alpha_per_rad": -1.174044, "beta_per_rad": 0.0, "delta:elevator_per_rad": -1.3419,
           "p_hat": 0.0, "q_hat": -2.546347, "r_hat": 0.0}
  },
  "diagnostics": {
    "static_margin_fraction": 0.24311,
    "neutral_point_x_m": 0.24311,
    "controls": {
      "elevator": {"CY_farfield_delta_per_rad": 0.0, "Cn_trefftz_delta_per_rad": 0.0, "warnings": []}
    }
  }
}
```

## Dynamic derivatives

- `ventorum_dynamic_derivatives` (`wing` or `aircraft`, `flight_condition`, `x_cg_m`, `k`, `wake_chords`, `settings`, `detail_level`, `axes`, `controls`): frequency-dependent longitudinal dynamic derivatives from the harmonic vortex-ring lattice solver, in free air or in flat-ground effect (`flight_condition.h_m`).
- **Inputs:**
  - `wing` or `aircraft`, `flight_condition`, `x_cg_m`, `settings` and `detail_level`: same pattern as `ventorum_stability_derivatives`. Only the vortex-lattice solver (`"vlm"` or `"auto"`) is accepted. Optional `flight_condition.mach` follows the Python unsteady incompressible limit. It does not add an unsteady compressibility correction.
  - `k`: list of non-negative finite reduced frequencies `k = omega c_ref / (2 V_inf)` [-]. Default `[0.0]` (the `k -> 0` limit only).
  - `wake_chords`: positive discrete wake length in reference chords [-]. Default `5.0`.
  - `axes`: `"body"` (default) or `"stability"` of the mean state.
  - `controls`: optional list of control-surface names for the harmonic control mode (the flap rings rotate about the hinge line). An unknown name is refused.
- **Outputs:**
  - `k`, `k0` (the `k -> 0` limits of all 36 longitudinal derivatives), `derivatives` (the equivalent derivatives per `k` for `C_alpha`, `C_q`, `C_alpha_dot`, `C_h`, `C_h_dot` and `C_h_dot_ground = C_h_dot + C_alpha` across `CL`, `CD`, `CY`, `Cl`, `Cm` and `Cn`), `CL0`, `Cm0`, `mean_state`, `mesh`, `trust`, `trust_notes`, `notes`, `condition_used`, `settings_used` and `axes`. With `controls`, `k0` and `derivatives` also hold `<C>_delta_<name>` [1/rad] and `<C>_delta_dot_<name>` [1/rad] per unit `delta_dot c_ref / (2 V_inf)`.
  - At `detail_level="standard"` and `"full"`, the payload also includes `responses` (complex `H_theta`, `H_z` and `H_pureq`, and `H_delta` with `controls` as `{"re": [...], "im": [...]}`) and `geometry`.
  - Exposed through `ventorum.agent.tools.dynamic_derivatives` and through the MCP server (`tools/list` and `tools/call` under `"ventorum_dynamic_derivatives"`).

Example call:

```python
from ventorum.agent.tools import dynamic_derivatives

res = dynamic_derivatives(
    wing={"span_m": 6.0, "chord_m": 1.0},
    flight_condition={"V_inf_m_s": 30.0, "alpha_deg": 4.0, "h_m": 0.5},
    x_cg_m=0.25,
    k=[0.0, 0.05, 0.2],
    settings={"n_panels": 12, "n_chord": 8},
)
print(res["executive_summary"])
print("Cm_q(k):", res["derivatives"]["Cm_q"])
print("Cm_alpha_dot(k):", res["derivatives"]["Cm_alpha_dot"])
```

## Time-domain response, indicial response and free flight

The five time-domain tools accept `settings.solver` equal to `"auto"` or
`"vlm"` for a vortex lattice, or `"panel3d"` for the 3D panel method.
In Python the same choice is `SolverSettings(solver_type="panel3d")`.

For a lattice run, all five tools accept the top-level inputs `polars` and
`dynamic_stall`. A batch shares both inputs across its cases.

- Give `polars` as one section polar for all strips. Use the `alpha_deg` [deg],
  `Cl` and `Cd` [-] arrays from the converged rows of `ventorum_airfoil_polar`.
  You can include `Cm` [-] about the quarter chord and `Cl_circulation` [-]
  if available. Give arrays of equal length with at least two distinct angles.
  Cover the expected range of strip angles. The march includes the polar
  drag even when `profile_drag` is false.
- Omit `dynamic_stall` for the static polar. To model delayed separation,
  give `"dynamic_stall": {}` with `polars`. This selects the published
  Goman-Khrabrov defaults. To override them, set `tau1` (relaxation) or
  `tau2` (delay) in the object. Both are nonnegative multiples of the
  semichord travel time `c/(2 V)` [s]. Check the trust warnings before
  you use the loads. The defaults have no calibration for your case.

For a panel run, give the airfoil geometry in `shape`. The default is NACA
0012. The panel method uses a prescribed wake. The default
`settings.panel_kutta="morino"` sets the wake strength from the doublet
jump. Use `"pressure"` to match the pressures at the trailing edge.
Pressure Kutta adds work to the [budget](#work-budget). The agent and
MCP server reserve the full Newton iteration limit for each sample,
including time zero and any separate initial sheet. They count the
strip sensitivities, the pressure Jacobian solve, the singular value
check, a least-squares step and the edge updates in the line search.
This applies to both indicial histories and each free-flight coupling
trial. The estimate also covers steady pressure solves, with a dense
bound on the surface gradient. With a fixed mesh, a pressure run can
exceed the budget even when Morino fits. The tools refuse that call before matrix assembly.

Check `settings_used.panel_kutta` and `trust_notes` on each result.
For pressure Kutta, the notes give
the maximum Newton iteration count and the largest absolute edge
pressure jump. An indicial response reports both marches. If the iteration
fails, the solver keeps the last iterate and reduces the trust score.

Set `settings.panel_backend` to `"gpu"` to request a CUDA march or
`"auto"` to use the device setting and the panel cost model. Use
`"numpy"` or `"numba"` for the CPU. Check `device`, `precision` and
`notes` on each result. If CUDA or Warp is unavailable, the march uses
the CPU and gives the reason. If GPU memory is insufficient, automatic
selection uses the CPU. An explicit GPU request fails in this case.
Omit `polars`, `dynamic_stall`, `profile_drag` and positive `mach`.
The panel method also accepts `settings.panel_chord_spacing` (`"cosine"`
or `"uniform"`) and `settings.panel_wake_length_m` [m].

All five tools accept the top-level `resolution` for a panel run.
This positive factor (default 1) multiplies `settings.n_chord` (4 to 200,
default 20). The solver rounds the product to the nearest integer.
Use at least two panels after scaling.
The default time step [s] is the strip-width-weighted mean chord
[m] divided by that count and the speed [m/s]. If `dt_s` differs from
this step, the trust warnings say so. To compare resolutions over the
same time interval, give `t_end_s` and omit `dt_s`. Read
`settings_used.n_chord_used` and the time history to check the grid.
A batch shares the factor and chord count.

The time-response and free-flight tools, including their batch forms, return
control histories as `controls_rad` [rad] and `controls_dot_rad_s` [rad/s].
Input control waveforms remain in degrees. The Python result dictionaries
keep their existing `controls` and `controls_dot` keys.

- `ventorum_time_response` (`wing` or `aircraft`, `flight_condition`, `x_cg_m`, `t_end_s` or `n_steps`, optional `dt_s`, `motion`, `controls`, `gust`, `store`, `initial_wake`, `initial_wake_length_m`, `settings`, `detail_level`): time-domain prescribed-wake response in free air or flat-ground effect (`flight_condition.h_m`).
  - Give exactly one of `t_end_s` [s] or `n_steps` [-].
  - `motion` takes any subset of `x_m`, `y_m`, `z_m` [m] and `roll_deg`, `pitch_deg`, `yaw_deg` [deg]. Each axis accepts a waveform object. Use `{"kind": "samples", "values": [...]}` for explicit samples. The other forms are `{"kind": "harmonic", "amplitude": ..., "frequency_hz": ..., "phase_deg": 0.0}`, `{"kind": "step", "amplitude": ..., "t_start_s": 0.0}`, or `{"kind": "ramp", "amplitude": ..., "duration_s": ..., "t_start_s": 0.0}`. These three forms also accept `"offset"`.
  - `controls` maps control-surface names to the same waveforms [deg].
  - The parser also accepts a bare array of `n_steps + 1` numbers for each motion axis or control. Give the initial value first. Use the same units as for the waveform object. If a client checks the object schema, wrap the array in `{"kind": "samples", "values": [...]}`.
  - `gust` accepts `{"kind": "sharp_edged", "amplitude_m_s": ..., "direction": "vertical", "x_front_m": 0.0}`, `{"kind": "one_minus_cosine", "amplitude_m_s": ..., "length_m": ..., "direction": "vertical", "x_front_m": 0.0}`, or `{"kind": "wind_shear", "profile": "linear" | "logarithmic", ...}` (`du_dz_per_s` with optional `u0_m_s`, `z_ref_m` for `"linear"`; `u_ref_m_s`, `z_ref_m`, `z0_m` for `"logarithmic"`).
  - `initial_wake` is `"impulsive"` (default, zero wake rows at `t = 0`) or `"steady"`. For a steady start, VLM uses `ceil(L0 / dx_w)` rows with default length `L0 = max(20 c_ref, 5 b_ref)` [m]. The panel method uses one long sheet with the specified panel wake length, or 50 times the largest streamwise chord. Use `initial_wake_length_m` [m] to override the length for a steady start.
  - `store` is `"loads"` (default) or `"strengths"`. The latter adds `wake_corners` [m]. VLM also returns `gamma_bound` and `gamma_wake` [m^2/s]. The panel method returns `mu_body` and `mu_wake` [m^2/s], `sigma_body` [m/s] and `cp` [-] at the final step.
- `ventorum_indicial_response` (`wing` or `aircraft`, `flight_condition`, `x_cg_m`, `kind`, optional `s_end`, `amplitude`, `control`, `settings`, `detail_level`): unit-step indicial response as a function of `s = 2 V_inf t / c_ref` [-] for `kind` in `"alpha"` (Wagner), `"gust"` (Kussner), or `"control"` (named control-surface step).
- `ventorum_free_flight` (`wing` or `aircraft`, `flight_condition`, `x_cg_m`, `mass_kg`, `inertia_kg_m2`, optional `dofs`, `t_end_s` or `n_steps`, `dt_s`, `initial_state`, `motion`, `controls`, `thrust`, `gust`, `gravity_m_s2`, `store`, `max_subiterations`, `coupling_tol`, `initial_wake`, `initial_wake_length_m`, `settings`, `detail_level`): free-body flight with the selected time-domain solver coupled to the rigid-body equations of motion, in free air or flat-ground effect.
  - The centre of gravity, the moment reference and the rotation point are `[x_cg_m, y_ref, z_ref]`, with `y_ref` and `z_ref` from `aircraft.ref_point_m`. `inertia_kg_m2` gives the tensor entries `xx`, `yy`, `zz` and optional `xy`, `xz`, `yz` [kg m^2] about the centre of gravity.
  - `dofs` lists the free degrees of freedom (default all six); `motion` prescribes only the frozen ones. `initial_state` takes `x_m`, ..., `pitch_deg`, ... and the rates `x_dot_m_s`, ..., `pitch_dot_deg_s`, ....
  - `thrust` is constant in body axes: `force_N`, `moment_Nm` and the point `point_m`. Controls are waveforms of time only (state feedback needs the Python interface). Their values are absolute deflections, and `steady_imbalance` uses the values at t = 0.
  - By default (`initial_wake="impulsive"`), the start is impulsive (no wake at t = 0). Set `initial_wake="steady"` (with optional `initial_wake_length_m` [m]) to start from the steady flow of the mean state. To trim the mean state, run once with `n_steps: 1` (with the same `initial_wake`) and give `thrust` as minus `steady_imbalance.force_body_N` and `steady_imbalance.moment_body_Nm`. With `initial_wake="steady"`, `steady_imbalance` is the steady load of the march itself, so this trim is exact at t = 0. `initial_imbalance` is the imbalance of the t = 0 load only.
  - A run that reaches the ground stops with a note (`ground_contact`, `ground_contact_step`).
- `ventorum_time_response_batch` and `ventorum_free_flight_batch`: run many time-response or free-flight cases of one aircraft in one call. Take the shared inputs of the single tool plus `cases` (non-empty array of per-case objects holding only the per-case keys of the single tool) and optional `n_jobs` (CPU worker threads, default `"auto"`; ignored on the GPU where cases run sequentially). Return `results` (list of the single-tool outputs in case order), `n_cases`, `condition_used`, `settings_used` and a short `executive_summary`. If any case has invalid input or fails, the call returns an error payload naming `cases[i]` (no partial list).
- `ventorum_time_response` and `ventorum_indicial_response` enforce the work budget of 200000000 units on the time-march estimate (see [Work budget](#work-budget)), `ventorum_free_flight` on `max_subiterations` times that estimate (default `max_subiterations` 20), and `ventorum_time_response_batch` and `ventorum_free_flight_batch` apply the budget to the sum of the single-case estimates over `cases`; all five are exposed through `ventorum.agent.dispatcher.call_tool` and the MCP server.

## 2D airfoil tools

- `ventorum_airfoil_geometry`: normalized geometry of one airfoil section.
  - Inputs: `section` (required: a NACA designation such as `"NACA 2412"`, or coordinate text in Selig or Lednicer format with at most 2000 points), `n_panels` (optional repaneling count, 10 to 1000 panels), `flap` (optional plain-flap object, see below).
  - Output: `name`, `coordinates` (normalized: unit chord, leading edge at the origin, Selig order), `n_points`, `max_thickness` and `max_thickness_x`, `max_camber` and `max_camber_x` (fractions of the chord; `max_camber` is the signed camber of largest magnitude relative to the chord line, so an inverted section or a flap deflected down can give a negative value near the trailing edge), `trailing_edge_gap` (fraction of the chord), `flap` (the flap used, or null), `chord_ref` and `moment_ref` (the default reference chord and moment reference point of a polar of this section, in chords; with a flap, of the section before the deflection) and `problems` (the geometry checks).
- `ventorum_airfoil_polar`: lift, drag and pitching-moment polar of one airfoil section.
  - Give `section` and `Re`. Give the angles in `alphas_deg` or use the range keys `alpha_start_deg`, `alpha_end_deg` and `alpha_step_deg` [deg].
  - Select `source` as `"ventorum2d"` (default) or `"xfoil"`. The optional `flap` object is described below. For ground effect with Ventorum-2D, give `h_c`, the height of the quarter chord in chords (0.05 to 500). Omit it for free air.
  - For Ventorum-2D, set `base_drag` to `true` to add the base pressure loss of a blunt trailing edge to `Cd`. The solver transfers the force to `moment_ref` for `Cm`. The default is `false`. Check `options.base_drag` in the result. The correction assumes a fully separated turbulent base. It can overestimate drag when the gap is smaller than the boundary-layer thickness. XFOIL refuses `base_drag=true` with `invalid_method`.
  - For Ventorum-2D, `check_two_solutions` (default `true`) checks each converged angle of a closed sharp trailing edge for a second converged solution. When it finds one, the result gives the values of the solution with the higher lift (magnitude of `Cl`), and `warnings` names both solutions and the angles; with `hysteresis=true` the values stay those of the first pass. This choice is provisional. Set `check_two_solutions` to `false` to save the work of the check. The `warnings` then say that the angle was not checked. The check needs a smaller solver tolerance (see the server-side settings below), so the loads with and without it can differ in the last digit, or follow different solutions of a flagged pair. Check `options.check_two_solutions` in the result.
  - For Ventorum-2D, `hysteresis` (default `false`) runs the descending pass from the highest angle downward and reports the down branch in each result: the result gives `hysteresis`, one entry per angle with `other_Cl`, `other_Cd`, `other_Cm`, `differ`, `differing_deg` and `start` (null for an angle without an entry). The returned loads stay those of the first pass. A differing pair gets the graded two-solution rating on both branches. Only `source="ventorum2d"` accepts it.
  - Set `n_panels` from 10 to 1000 (default 160) and `ncrit` from 1 to 20 (default 9). Set `xtr_top` and `xtr_bottom` as fractions of the section chord. The default 1 gives free transition.
  - Set `max_iter` from 1 to 200. Ventorum-2D uses this limit per Newton solve (default 50). One angle can require several solves for continuation or retries. XFOIL uses the limit per angle (default 100).
  - For Ventorum-2D, `chord_ref` (0.1 to 10 section chords) sets the reference for the coefficients and Reynolds number. Give `moment_ref` as `[x, y]` in section chords, each from -10 to 10. The defaults use the normalized section before repaneling or flap deflection. For a NACA designation they are 1 and `[0.25, 0]`. The wake stays one section chord long. The input and output transition fractions always use the section chord.
  - The result gives `source`, `alpha_deg`, `Cl`, `Cd`, `Cm`, `converged` (one flag per angle), `transition_positions` (upper and lower fractions), `Re`, `h_c`, `flap`, `chord_ref`, `moment_ref`, `options` and `warnings`, and with `hysteresis=true` the `hysteresis` entries above. Failed angles have null coefficients and transition positions. XFOIL gives null transition positions and reference values. Its version line is in `options`.
- **Flap object.** `x_hinge` (hinge position, fraction of the chord, 0.05 to 0.98, required), `y_hinge` (hinge height as a fraction of the local thickness: 0 lower surface, 1 upper surface; default 0.5) and `deflection_deg` (positive trailing edge down, -60 to 60 deg, required). Other keys are refused. The same tuple `(x_hinge, y_hinge, deflection_deg)` is used by every section polar source of the library.
- **Work budget.** One polar call accepts at most 61 angles and 1000 panels. Ventorum-2D has a separate limit of 5000000000000 work units. The dense system has three unknowns per node on the section and the wake, so its size is `N = 3 * (n_panels + 1 + 31)`. Each LU factorization costs `N^3 / (3 * 200)` units. The estimate allows one Newton solve and up to 12 damping trials per iteration.
  - The tool first checks the work at the requested angles, including a possible restart. At a closed sharp trailing edge with `check_two_solutions=true` it adds the work limit of the two-solution check for each angle. It then uses the inviscid zero-lift angle to count the longest continuation path. It allows that path at each angle with both sets of wake weights. With `hysteresis=true` it counts the work of an angle and its path twice, and the restart and the check once. The solver limits the iterations at the angle, at the cold start and at each continuation step separately.
  - XFOIL keeps the limit of 200000000 units for angles x `max_iter` x `n_panels`^2. Above a limit the tool returns `invalid_input`. Split the range when possible or reduce the panel count.
- **Server-side settings.** The solver tolerance of `ventorum2d` and the run-time limit of each XFOIL start (120 s) are fixed by the server. The tolerance is 1e-4. It is 1e-6 at a closed sharp trailing edge while `check_two_solutions` is `true`, because the check needs it. `options.tol` gives the value used. There is no free-form options object.
- **XFOIL.** `source="xfoil"` runs the XFOIL of the server: the program in the environment variable `VENTORUM_XFOIL`, else `xfoil` on the PATH. A tool call cannot name another program. The section text is parsed to coordinates first; only the coordinates go to XFOIL. XFOIL runs headless (see the installation guide). When XFOIL is missing, the tool returns `invalid_input` and advises `source="ventorum2d"`. XFOIL has no ground effect: `h_c` with `xfoil` gives `invalid_method`. The reference inputs `chord_ref` and `moment_ref` with `xfoil` also give `invalid_method`.

Example call:

```python
from ventorum.agent import call_tool

res = call_tool("ventorum_airfoil_polar", {
    "section": "NACA 0012",
    "Re": 1e6,
    "alpha_start_deg": 0.0,
    "alpha_end_deg": 4.0,
    "alpha_step_deg": 2.0,
    "source": "ventorum2d",
})
print(res["alpha_deg"], res["Cl"], res["converged"])
```

## 3D panel analysis

- `ventorum_panel_analysis`: 3D potential flow panel solver (Ventorum-3DP) for closed thick lifting surfaces in free air and in ground effect.
- **Inputs:**
  - `wing` or `aircraft` (required: exactly one of the two). Surfaces can define airfoil sections with `shape` (for example `"NACA 0012"`) or `sections`. Control surfaces are not exposed yet and are refused when present at all.
  - `flight_condition`: one flight condition object (`V_inf_m_s`, `alpha_deg`, optional `beta_deg`, `rho_kg_m3` or `altitude_m`). Optional `h_m` (ground clearance height in metres) activates ground effect. A list of conditions is refused.
  - Optional top-level `n_chord` (chordwise panel count per surface [-], default 40, minimum 4) and `n_span` (spanwise panels per semi-span [-], default 80, minimum 4).
  - Optional reference values in `aircraft`: `S_ref_m2` [m^2], `c_ref_m` [m], `b_ref_m` [m], `ref_point_m` [m].
  - `aircraft.bodies` accepts slender bodies for the 3D panel method. A body alone (give `aircraft.surfaces` as `[]` or omit it) or a body clear of every lifting surface is solved with the default body mesh counts, with the counts of `settings`, or with smaller counts that fit the panel cap (see the limits below). When `S_ref_m2`, `b_ref_m` and `c_ref_m` are omitted for a body-only aircraft, they come from the body with the largest volume. One symmetric mid wing that crosses one body of revolution with pointed ends is solved without sideslip, in free air and in ground effect, up to a body radius of 0.2 of the semi-span (see [Wing-Body Junction](../theory/panel3d.md#wing-body-junction)). Each other body that touches or enters a lifting surface is refused with `invalid_input`, and the message gives the reasons. Two contacting bodies are refused too. An aircraft with neither surfaces nor bodies is refused with `invalid_input`.
  - The optional `settings` object accepts `n_chord` (chordwise panels per surface [-], default 40, minimum 4), `n_panels` (spanwise panels per semi-span [-], default 80, minimum 4), `spacing`, `panel_kutta`, `panel_backend`, `panel_ground_solver`, `panel_cache`, `panel_body_n_rings` (axial panel intervals of each body mesh [-], default 32, minimum 4) and `panel_body_n_circ` (panels around each body [-], default 32, minimum 16). Give an even `panel_body_n_circ`, and a multiple of 4 for a wing on a body.
  - Set `settings.panel_kutta` to `"morino"` for the default linear condition or `"pressure"` for the iterative condition that matches the pressure across the trailing edge.
  - Set `return_mesh` to true to get the solved surface for a plot. The default is false. You can request the mesh with or without `cp` at any detail level.
  - `cp`: optional boolean (default false). When true, the output contains the surface pressure coefficients (`cp`) [-] per panel and the panel centroids `panel_centroids_m` [m].
  - `axes`: optional moment axes (`"body"`, `"stability"`, `"wind"`, or `"all"`, default `"body"`).
  - `detail_level`: optional detail level (`"summary"`, `"standard"` (the default), or `"full"`).
- **Outputs:**
  - Aerodynamic force and moment coefficients: `CL`, `CD`, `CDi`, `CY`, `Cl`, `Cm`, `Cn` for the flight condition. `CD` is the induced drag of the Trefftz plane (equal to `CDi` and `CDi_trefftz`): on a panel mesh it converges faster than the pressure integral. The potential flow has no profile drag, so the metrics have no `CDp`. `CD_pressure` is the drag of the surface pressure integral (the near-field drag). `L_over_D` is `CL / CD`. `drag_basis` states this.
  - `trust`: trust score and warnings. For a body clear of the wing it includes the notes that the body has no wake in the Trefftz induced drag and that the result has no carry-over at a junction. A wing on a body has notes on its root wake and on the lift between the wing and the body instead, in ground effect a note on the height derivative of the moment, and a note outside the range of the checks. Each result with bodies has the potential-flow limits note (no viscous cross-flow lift, Munk moment usually larger than that of a real body, blunt base separation, and the spurious force of a blunt base or sharp edge in potential flow) and a small wing-body gap note (the body component loads change most at small gaps), the warning of a body mesh with a predicted error of 2 % or more (`body_resolution` is graded from the enclosed-volume error of each body mesh, and from the corners of a body with straight lines between its stations) or of a configuration above 8000 solved panels. A body alone with a blunt end (a flat nose or base disk) is rated LOW or below (a blunt body together with a lifting surface is refused with `invalid_input`), a body alone in ground effect is at most MODERATE (a wing with bodies in ground effect gets the ground note only), and a body at a large incidence gets a warning and then a lower rating (no viscous cross-flow force). A body alone is rated by the body rules and the pressure force check, not the wing rules. A linear body (straight lines between its stations) can get a note on its pressure force without a lower rating: the corners give this force also on a correct solution, but the moment can have an error of 5 % or more, so compare it with a finer body mesh.
  - `component_loads`: present when the geometry has bodies. One row per surface and per body, with `name`, `kind` (`"surface"` or `"body"`), `component`, `n_panels`, `force_N` [N] in geometry axes, `moment_Nm` [N m] about the reference point and the pressure coefficients `CL`, `CD_pressure`, `CY`, `Cl`, `Cm`, `Cn`. The rows add up to the totals.
  - `dispatch`: execution record (`backend`, `device`, `ground_solver`).
  - `cp`: surface pressure coefficient array [-] per panel when `cp` is true. With a symmetric solve (no sideslip and every surface symmetric, and every body on the centreline) it covers the solved right half (y >= 0) only.
  - `panel_centroids_m`: panel centroid coordinates [x, y, z] in metres [m], geometry axes (x aft, y right, z up), when `cp` is true.
  - When `return_mesh` is true, `mesh.nodes_m` gives the node coordinates [x, y, z] in metres in geometry axes, rounded to 6 decimal places. Each row of `mesh.panels` gives four zero-based indices into `mesh.nodes_m`. Draw the corners in that order. A triangle (for example at a tip) repeats its third index in the fourth position. The rows follow the order of `cp`. A symmetric solve returns the right half only.
- **Work budget and limits:**
  - Factorization work is N^3 / 3 operations for N solved panels. When sideslip `beta != 0`, any surface has `symmetric: false` or any body is off the centreline, mirrored, rolled or yawed, the full mesh is solved instead of the half mesh. The body panels are included in the half-mesh panel count, the solved panel count (`settings_used.solved_panels`), the mesh limit and the work estimate of `ventorum_panel_analysis` and of `ventorum_error_bars` with `method` `panel3d`.
  - The tool refuses a mesh larger than `MAX_PANEL_PANELS = 15000` half-mesh panels.
  - The 3D panel solver refuses one body mesh above 2000 panels and a configuration with bodies above the hard cap of 10000 solved panels; above 8000 solved panels it adds a trust warning.
  - The default mesh of a slender body (for example of fineness 20) or of a body with many stations has more than 2000 panels. When the settings give no body counts, `ventorum_panel_analysis` and `ventorum_error_bars` then use smaller counts that fit. `notes` and `settings_used.mesh_note` name the body and the counts, and `settings_used` gives the counts of each call with bodies. The trust factor `body_resolution` rates the mesh that the call used. The tools never change counts of the caller: above the cap the solver refuses them, and the message gives counts that fit. An aircraft without bodies does not use the two counts, and the answer does not give them.
  - The tool refuses total call work above `MAX_PANEL_CALL_WORK = 2.0e12` operations before any solve. The refusal message gives the estimate and how to reduce it.
- **Defaults and unexposed features:**
  - Defaults use backend `"auto"`, ground solver `"auto"`, and the solver cache enabled.
  - Control surfaces are not exposed for the panel solver yet. Calls with control surfaces defined on any surface are refused when present at all with `invalid_input`.

Example call:

```python
from ventorum.agent import call_tool

res = call_tool("ventorum_panel_analysis", {
    "wing": {
        "span_m": 10.0,
        "chord_m": 1.0,
        "shape": "NACA 0012",
    },
    "flight_condition": {"V_inf_m_s": 30.0, "alpha_deg": 4.0},
    "settings": {"n_chord": 20, "n_panels": 30},
})
print("CL:", res["metrics"]["CL"], "CD (Trefftz):", res["metrics"]["CD"], "CD_pressure:", res["metrics"]["CD_pressure"])
```

## Example

```python
from ventorum.agent import call_tool

res = call_tool("ventorum_wing_analysis", {
    "wing": {"span_m": 12.0, "root_chord_m": 1.6, "tip_chord_m": 0.8, "sweep_le_deg": 5.0},
    "flight_condition": {"V_inf_m_s": 45.0, "alpha_deg": 5.0},
    "detail_level": "summary",
})
print(res["executive_summary"])
```

Unknown keys are refused. This example, moved from the front page, asks for
an ambiguous angle key and prints the input error. The allowed-key list
comes from the current schema.

```python
bad = call_tool("ventorum_wing_analysis", {
    "wing": {"span_m": 12.0, "chord_m": 1.4},
    "flight_condition": {"aoa": 4.5},
})
print(bad["error"]["message"])
```

`get_tool_schemas(format=...)` exports the same schemas for OpenAI, Anthropic, Gemini and MCP.

For a client with a small context, call `get_tool_schemas("openai", compact=True)`
or set `compact=True` with another format. This keeps the first sentence of
each tool description and omits parameter descriptions. Each JSON Schema
uses local `$defs` and `$ref` for repeated objects. Resolve each reference
from the input schema of its tool. Gemini keeps these objects inline and
retains its compatibility hints. The input checks stay the same.

The Gemini form uses the OpenAPI 3.0 subset that Gemini accepts. Gemini refuses an object without properties, so a tool without arguments has no `parameters`, and a map of names (`input_uncertainties.sections` of `ventorum_error_bars`) is a string of JSON text. The dispatcher decodes this text back into the object.

```{toctree}
:maxdepth: 1

tool_reference
```
