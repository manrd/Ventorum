# Trust score and error bars

:::{warning}
**Experimental.** The rating of the lifting line, the vortex lattice and the 3D panel method comes from a calibrated error model (see *Calibrated error model* below), against a converged inviscid lifting-surface or panel solution, not against experiments. The envelope rules that act as caps are heuristic rules and are not calibrated. The uncertainty bands (`uncertainty_CL`, `uncertainty_CDi`, `uncertainty_LD`) are **not** calibrated against experimental data. Do not use them as error bars in a report.
:::

## Model

Every result carries a trust score from 0 to 1 and a rating (HIGH, MODERATE, LOW, UNRELIABLE), with the warnings and recommendations that caused it. Two parts give the score:

1. The calibrated error model. For the lifting line, the vortex lattice and the 3D panel method, a fitted model predicts the error $E$ of the result from the geometry and the mesh. The score is a function of $k E$, a probable upper bound of the error (see below). The rating is the error band of $k E$: HIGH below 2 %, MODERATE below 5 %, LOW below 15 %, UNRELIABLE at 15 % and above.
2. The envelope rules. Each rule adds a penalty when the case is near or outside a limit of the method that the error model does not cover (stall, Mach number, side edges, polar range, convergence, non-finite results, saw-tooth, strip spike, thickness and viscous effects near the ground, thick wings near the ground at low lift, panel validity, post-stall branches). The rules come from the envelopes in the chapters of this manual. Their penalties give a cap score $1 - \min(1, \sum \text{penalties})$. These rules are caps: they can lower the rating, but they cannot raise it. They are not calibrated.

The score is the smaller of the two, $\min(\text{score}(kE),\ 1 - \min(1, \sum \text{penalties}))$, and the rating follows from fixed bands of the score (HIGH from 0.85, MODERATE from 0.65, LOW from 0.40). A score of exactly a limit gets the higher rating: the comparison rounds the score to 12 decimals, because a sum of penalties has round-off. A result of another solver has only the envelope rules.

For the [numerical lifting lines](numerical_lifting_line.md) and their
viscous coupling, the solver records the section rule of the main wing.
For quarter-chord points the mesh limit applies above `LLT_MESH_SWEEP_DEG`
(1 deg). For Weissinger points the mesh limit applies
only above the checked range of 45 deg of absolute quarter-chord sweep
on any main-surface segment. A crank counts even at small mean sweep.
A swept tail, dihedral, a gull break or a V-tail does not start the limit.
The numerical convergence penalty of 0.55 limits the rating to LOW or
worse. It applies once even if the equation solve also fails. The warning
names the vortex lattice. A direct call of `evaluate_aerodynamic_trust`
without a correction record keeps the limit above 1 deg. It uses the
main surface of `Aircraft.main_surface_index` or, without surfaces,
`max_sweep_rad`.

The sweep factor in the lifting-line error model comes from a fit to
the quarter-chord method. When the main wing uses Weissinger points,
the solver sets this factor to one. It keeps the aspect ratio and taper
terms and the mesh refinement note. This also applies above the checked
sweep range, where the LOW limit still applies. The reported sweep keeps
its geometric value. The estimate uses the straight-wing part of the fit
until the Weissinger method has its own calibration.

The VLM can override the rating directly. With
`report_condition=True`, the CPU reports an estimate of the 1-norm
condition number of the circulation matrix. An estimate above
`CONDITION_NUMBER_WARNING` ($10^{10}$), or a non-finite estimate,
sets the rating to UNRELIABLE. The warning explains the loss of
accuracy. A small residual alone does not establish an accurate
solution. This override leaves the calibrated score, penalty factors
and bands unchanged. The linear lifting line keeps its warning only.
If the estimate is absent, this check cannot apply.

A separate check uses the largest absolute jump $J$ in section lift
coefficient between neighbouring strips on a cambered lattice.
The check excludes strips at deflected controls and their neighbours.
The warning limit is $J_w=0.3$. Consider a common local lift estimate
$m$ for two neighbours with coefficients $a$ and $b$. Then

$$
\max(|a-m|, |b-m|) \geq |a-b|/2 .
$$

Even the midpoint estimate has an error of $J/2$ on this pair.
If $J>2J_w$, the VLM sets the rating to UNRELIABLE. The rule uses
the computed loads on both devices. It needs no condition estimate
or assumption about strip spacing. The limit is a heuristic. A large
physical change near the tip can also trigger it. Check a second
mesh even if the integrated lift changes little.

At a [joint with different mean lines](vortex_lattice.md), the VLM
blends the larger camber profile into the smaller profile. This also
applies to coplanar surfaces. Only a fold above `WINGLET_KINK_NOTE_DEG`
(30 deg) limits the rating for this approximation. The approximation
is unverified at these folds. The CPU and GPU add a case note and a
trust warning. A HIGH rating becomes MODERATE. Lower ratings, the
score and the factors stay the same.

The [wake outflow check](vortex_lattice.md) records a projected fold
in the case notes and the trust warnings. The rigid free-stream wake
then crosses the planform, and the tip loads can change with the mesh.
The fold has no penalty, but a HIGH VLM rating becomes MODERATE. The
score and the factors do not change. The note recommends the body-axis
wake or a relaxed wake.

A second rule measures the load of the strips whose trailing edge lets
the stream in ([inflow edge](vortex_lattice.md#strips-with-an-inflow-trailing-edge)).
The flow equations do not determine the circulation of these strips, so
the loads can be wrong by any amount without a large condition number or
residual. Past the limits the factor `inflow_wake` is 0.65, and the
rating is UNRELIABLE. Above two thirds of the limit of the circulation,
or with a long inflow edge, a note limits the rating to LOW. It leaves
the score and the factors unchanged. An inflow edge can also occur
without sideslip, for example at the rounded tip of a winglet below the
wing. A surface without load does not trigger the rule.

For the separate core check, let $\mathbf r$ [m] go from the
ray origin to a control point. For a unit wake direction $\mathbf d$
the gap is $\|\mathbf r-\max(0,\mathbf r\cdot\mathbf d)\mathbf d\|$ [m].
The maximum excludes the upstream extension of the ray. Compare the
gap with the source core radius. For a different core group add the
target radius in quadrature, as in [Vortex filaments](vortex_kernels.md).

The shared CPU and GPU setup keeps each hit in `details["notes"]`
with the wake direction for that case. A hit also gives a trust
warning if the absolute condition check or the strip jump overrides
the rating. A later case on the same lattice checks its own rays.

## Calibrated error model

`ventorum.core.trust.predicted_error` gives the predicted error $E$ (a fraction) and the factor $k$ of each method family. The coefficients are the module constants `ERROR_*` of `ventorum.core.trust`.

| Family | Predicted error $E$ | $k$ |
| --- | --- | --- |
| Lifting line (linear and nonlinear lifting line, Fourier) | $e^{-1.1}\,AR^{-0.67}\,e^{0.063\,\Lambda_{qc}[\text{deg}]}\,e^{-0.82(1-\lambda)}$ | 1.3 |
| Vortex lattice | $e^{-2.7}\,AR^{-1}\,n_c^{-2.4} + e^{-5.5}\,e^{3.4\,\Lambda_{qc}[\text{rad}]}\,n_s^{-0.68}$, plus in ground effect $e^{-6.9}\,(h/c)^{-2.4}\,n_c^{-2.2}$, plus for each deflected chordwise control $e^{-1.7}\,\delta\,n_f^{-1.3} + e^{0.042}\,\delta\,n_s^{-0.94}$ | 1.8 |
| 3D panel method | $e^{-0.46}\,n_\text{chord}^{-1} + e^{-2.7}\,n_\text{span}^{-0.66}$ | 1.5 |

Symbols: $AR$ is the aspect ratio of the main wing, $\Lambda_{qc}$ the quarter-chord sweep (for the lattice solvers the area-weighted mean of the bound-vortex segments of the main surface, `ventorum.solvers.lattice_base.quarter_chord_sweep_deg`; a swept tail or fin does not change it), $\lambda$ the tip chord over the root chord of the main surface (`lattice_tip_chord_ratio` or `surface_tip_chord_ratio`). For the vortex lattice, $n_c$ is the effective chordwise panel count (1 in the section mode), $n_s$ the smallest spanwise strip count per semi-span of the surfaces, $h/c$ the smallest ground clearance over the largest physical chord, $\delta$ the absolute deflection of a control [rad] and $n_f = n_c (1 - x_h/c)$ the chordwise panels aft of the hinge $x_h$. For the 3D panel method, $n_\text{chord}$ is the chordwise panel count per surface and $n_\text{span}$ the smallest spanwise panel count per semi-span of the surfaces. `ventorum.core.trust.lattice_error_inputs` reads these inputs from a lattice; the CPU and the GPU paths use the same function, so they give the same rating.

For the lifting line, a spanwise-count term and a ground term were fitted and came out as zero, so the model has no such terms. The control term of the vortex lattice is calibrated on 4 geometries only (rank correlation 0.03 on held-out controls); it stays in $E$. Two or more deflected controls add their terms.

Calibration. A study of 1157 known-answer cases fitted the model. The error measure is $E_3 = \max(e_{CL}, e_{CDi}/2, e_{Cm})$: the relative errors of CL and of the Trefftz-plane CDi, and $e_{Cm} = |\Delta C_m| / |C_L|$, the shift of the centre of pressure as a fraction of the reference chord. The truth was a three-level Richardson extrapolation of the vortex lattice (a lifting surface) and a separable Richardson extrapolation of the 3D panel method with the exact kernel. The factor $k$ is the 90th percentile of the ratio of the true error to $E$ on the training cases. On 336 cases of geometries not used in the fit, the band of $k E$ gave the right rating in 76.5 % of the cases and an optimistic rating in 1.5 % (HIGH: 133 cases below 2 %, 2 at 2 to 5 %, none above 5 %). The rank correlation of $E$ with the true error was 0.96 (lifting line 0.97, vortex lattice 0.92, vortex lattice in ground effect 0.87, 3D panel method 0.99). The former penalty rules rated 62 % of the same cases in the right band and were optimistic in 31 %. The calibration results were measured on 2026-10-29.

Score. `ventorum.core.trust.error_score` is a continuous, decreasing, piecewise-linear function of $\ln(kE)$: 1.0 at and below $kE = 0.2\,\%$, 0.85 at 2 %, 0.65 at 5 % and 0.40 at 15 %. Above 15 % the slope of the last segment continues down to 0. The rating from the score and the rating from the band of $kE$ therefore agree, and the score is continuous in every input of the model (no threshold jumps). The factor `error_model` is $1 - \text{score}(kE)$.

Messages. When $kE$ is 2 % or more, the result gets a warning with the predicted error and its band, and a recommendation from the term that dominates $E$: for the lifting line the vortex lattice (for swept wings, or for a low aspect ratio); for the vortex lattice more chordwise panels, more spanwise panels, chordwise panels shorter than the ground gap, or more panels at the control; for the 3D panel method more chordwise or spanwise panels.

Limits. $kE$ is a probable bound of the error against a converged inviscid solution of the same method family, in attached flow. It does not include the model error of potential flow (viscous effects, separation, compressibility); the caps handle the limits of the envelope. The model holds for the kind of cases of the study.

For the lattice, Fourier and 3D panel solvers, including viscous coupling
on the lattice and 3D panels, the aspect ratio for trust uses
the projected span squared divided by the projected area of the main
wing, including its mirror copies. User values of `b_ref` and `S_ref`
still set the reported aspect ratio and the coefficient references.

## Rules

`ventorum.core.trust.evaluate_aerodynamic_trust` applies the error model and these rules.

| Rule (`factors` key) | Applies to | Reason | Chapter |
| --- | --- | --- | --- |
| `error_model` | lifting line, vortex lattice, 3D panel method (not a body-only 3D panel case) | The calibrated error model (see above): $1 - \text{score}(kE)$. It replaced the former rules of the aspect ratio and of the sweep of the lifting line, the slender-wing rule of the vortex lattice, the penalty of the coarse spanwise mesh, the penalty of "chordwise panels longer than the ground gap", the chordwise-count rule of the 3D panel method and the penalty of its elongated-panel rule | this chapter |
| `aspect_ratio` | all | Cap: a non-positive or undefined aspect ratio gives the full penalty | |
| `sideslip` | steady methods that support sideslip | The magnitude of sideslip limits the score. The calibration excludes lateral loads. | [Sideslip](#sideslip) |
| `stall_proximity` | all methods with a lifting surface | Cap: linear sections have no stall. With tabulated polars, each polar gives its own lift limit and stall angle: those of its first real lift peak from zero lift (see [Stall of a tabulated section polar](#stall-of-a-tabulated-section-polar)). A state from the restarts of the viscous lattice coupling, or from the continuation of the panel coupling, also counts the strips past an earlier lift peak of their polar, also a small one. The fixed limits apply only to strips without a polar stall limit for their lift sign. The two lifting lines read the section lift coefficient on the speed $|W_s|$ of their [section relation](numerical_lifting_line.md#section-relation): the polar lift at the section angle for the nonlinear line, and $a_0(\alpha_\text{eff}-\alpha_{L0})$ for the linear line. In sideslip on a swept wing, $|W_s|$ is much lower than the onset speed, so the strip $c_l$ on the onset speed is much lower than the lift of the section, and the warning would come too late. The lattice and the couplings read the strip $c_l$. Without strip loads the rule takes 1.25 times the total lift coefficient as the section load. A body alone (3D panel method) has no wing section, so the rule does not act on it | [Numerical lifting line](numerical_lifting_line.md) |
| `polar_range` | tabulated polars | An effective angle lies outside the table. Table lookups use the end values. The Fourier solver extrapolates its fitted lift law. Any held end value gives the full penalty 0.30. In the viscous coupling, reads inside failed intervals alone give 0.30 times the larger of their fractions of span and absolute lift. | [Numerical lifting line](numerical_lifting_line.md), [Viscous coupling](viscous_alpha_correction.md#coverage-of-the-section-angles) |
| `joint_slit` | vortex lattice with a deflected chordwise control, also with a viscous coupling and in unsteady runs | The trailing edge of a deflected control does not meet the edge of the other surface at a joint. The lattice closes the joints that it finds. A slit stays at a joint of two surfaces with two hinge fractions, when the gap between the two controls is too narrow for a strip of its own. With an open edge the lift is often too low and the induced drag too high. A closed gap on the inner side with opposite deflections can give too much lift. The penalty is one minus the score of a predicted error (the score function of the error model, so the rating follows the error bands). The predicted error depends on the gap over the strip width at the joint. It is a fit to lattices with a joint against the same wing as one surface. It is larger when the deflected edge moves along another surface, for example along a winglet. It is smaller when one of the two surfaces has almost no circulation. At an inner edge of another surface (a rudder below a tail, or an elevator above a fin in sideslip) the error is larger. It goes with the gap over the strip width and with the trailing vortex at this edge | [Open slit at a joint](control_surfaces.md#open-slit-at-a-joint) |
| `near_field` | vortex lattice, also with a viscous coupling and in unsteady runs (from their steady solve) | The near-field force of a group of joined surfaces is far from the force of its circulation: on its strips, or on the legs at its strip edges whose two sides have other bound points. The penalty is one minus the score of the largest share, so the rating follows the error bands | [Near field and circulation](#near-field-and-circulation) |
| `short_polar_table` | viscous coupling by angle-of-attack correction (lattice solvers and 3D panel method) | Cap: a section polar table is too short. Tip strips hold an end value of the table and need a correction of 90 deg or more, but the coupling keeps the result. Its induced drag and its total drag are not usable. The penalty is 0.35. The held end values also give the 0.30 of `polar_range`, so the rating is UNRELIABLE (owner rule). A note names the strips and says to extend the table. The factor also applies when the strips outside the table make the lift wrong: the estimated error is above 5 % of the lift and above 0.015 in `CL`. A note gives the estimated lift coefficient, when it is known. The rule does not check the drag, the side force and the moments, and it does not see a stall past the end of the table | [Limit of the correction](viscous_alpha_correction.md#limit-of-the-correction), [Lift error of a short table](viscous_alpha_correction.md#lift-error-of-a-short-table) |
| `polar_completion` | tabulated polars with post-stall completion | A strip reads a model value of `complete_post_stall`: a blend shaped by the Kirchhoff relation into the Viterna and Corrigan branch, past the input data. The penalty is 0.30 times the larger of the fractions of span and absolute lift on such reads. It replaces `polar_range` inside the completed table (to 90 deg); a hold beyond 90 deg also gives `polar_range`. The Fourier solver is exempt: it reads drag and moment at zero lift. | [Viscous coupling](viscous_alpha_correction.md#optional-post-stall-completion) |
| `polar_two_solution` | viscous coupling by angle-of-attack correction | A strip reads a section polar interval whose PCHIP interpolation uses a point flagged with two converged solutions at the UNRELIABLE level (the source found two solutions at a closed sharp trailing edge and their spread is above the graded limits, see [Ventorum-2D](panel2d_viscous.md)). The penalty is 0.30 times the larger of the fractions of span and absolute lift on such reads: the strength of a gap read of `polar_range`. The read also gets `two_solution_rating` | [Viscous alpha correction](viscous_alpha_correction.md) |
| `two_solution_rating` | viscous coupling by angle-of-attack correction | A strip reads a section polar interval whose PCHIP interpolation uses a point flagged with two converged solutions at any level. The rating is lowered one band with the [band step](#band-step). The field records the score change. An UNRELIABLE-level read gets this step and `polar_two_solution` on top. The step keeps the order of the scores, so the rating, the score and the uncertainty bands of an UNRELIABLE-level read are never better than those of a lower-level read of the same strips | [Ventorum-2D](panel2d_viscous.md) |
| `side_edge_vortex` | vortex lattice | For $0 < AR < 2$ and $\lvert\alpha\rvert > 10$ deg, the penalty is 0.25 at any sweep. Potential flow omits side-edge vortex lift (Lamar 1974) and leading-edge vortex lift on highly swept wings (Polhamus 1966). Above 55 deg of sweep only the warning text changes. | [Vortex-lattice method](vortex_lattice.md) |
| `inflow_wake` | vortex lattice, linear and nonlinear lifting line, their viscous coupling | Cap: the stream enters a surface through the trailing edge of some strips, and their free-stream wake lies over the surface. Their circulation is above its limit, or their wake has more than 0.15 of the lift of the other strips. The penalty is 0.65, so the rating is UNRELIABLE. The factor is present only when the rule applies | [Inflow edge](vortex_lattice.md#strips-with-an-inflow-trailing-edge) |
| `compressibility` | all | Cap: the methods are incompressible. The penalty starts above 0.3. The Mach number uses the speed of sound of the ISA atmosphere at the given air density. When a stated Mach number and V_inf/a differ by more than 0.05, the larger of the two is rated | [Conventions](conventions.md) |
| `ground_proximity` | all in ground effect | The cap uses minimum clearance over the largest physical chord $h_\text{min}/c_\text{max}$ (penalty 0.20 below 0.3, 0.45 below 0.1); for a body-alone 3D panel case the reference size is the largest body diameter $D$ ($h_\text{min}/D$). A body alone in ground effect (3D panel method) is at most MODERATE (owner rule): the penalty is at least the strong ground effect value, and a note gives the measured ground suction error of the default body mesh. A wing with bodies in ground effect gets that note without the cap. The 3D panel method includes section thickness. Thin-wing methods omit it. Neither ground model resolves viscous flow in the gap. Chordwise panels longer than the gap give a separate warning without a penalty. The ground term of the error model rates them for the vortex lattice. | [Ground effect](ground_effect.md) |
| `thick_wing_ground` | vortex lattice and 3D panel method in ground effect, also in unsteady runs and with a viscous coupling | Cap: a thick main wing near the ground at low lift. The vortex lattice gives too much lift, and the 3D panel method gives too little. Each solver has its own height limits and penalties. The larger of this penalty and the `ground_proximity` penalty counts, and this factor is the rest above that penalty. The result gets a note with the direction of the error. The rule does not apply when section polars at the strip height cover the main wing | [Thick wing near the ground](#thick-wing-near-the-ground) |
| `numerical` | all | The convergence penalty applies once if the solve fails or the numerical lifting line has a mesh limit (see above). A saw-tooth in the spanwise circulation adds the penalty 0.40. A strip spike in the converged primary post-stall root of the viscous lifting line adds a separate penalty 0.40. The two penalties are independent numerical indicators and add if both rules apply. A coarse spanwise mesh (fewer than 8 panels) gives a warning without a penalty. | [Saw-tooth rule](#saw-tooth-rule), [Strip-spike rule](#strip-spike-rule-viscous-lifting-line) |
| `mesh_adequacy` | 3D panel method | Cap: panel validity: skewed panels (the median panel), warped panels, a mesh that is not watertight, folded (non-convex) panels, a surface that intersects itself or its mirror image. Elongated panels give a warning without a penalty | [Ventorum-3DP](panel3d.md) |
| `mesh_resolution` | 3D panel method with a lifting surface, or a body alone (pressure force check) | Cap: the near-field and far-field drag differ. For a body alone a closed body without a wake has no pressure force in potential flow (d'Alembert); a blunt base or a sharp edge gives a spurious force. The body check measures the force on q times the largest body section area, so it does not depend on `S_ref`. A spheroid and a linear body (straight lines between the stations, so with corners) each have their own level, and that of a linear body grows with the square of its largest corner, convex or concave. A linear body also has a level for a note without a penalty. With body rates the force is physical, and the check does not act (the numbers of the body rules are below the table) | [Pressure force of a body alone](panel3d.md#pressure-force-of-a-body-alone) |
| `body_resolution` | 3D panel method with bodies | Graded from the run-time error of the enclosed volume of each body mesh against the exact body volume: the predicted Munk moment error is the volume factor of the body profile times the absolute volume error. A linear body (straight lines between the stations) has a second part for its convex corners, which grows with the turn at each corner and with the axial length of the panels there. With a wing, the force at a corner is also in the drag comparison of `mesh_resolution`, and of the two penalties the larger one counts. The penalty is one minus the score of that predicted error (the score function of the error model, so the rating follows the error bands). `validation/panel3d_body_mesh.py --volume-table` sets the factor of a spheroid to the 90th percentile of the ratio of the two errors, the percentile of the error model factors. `--corner-table` derives the two constants of a linear body from round bodies with corners, against an independent Munk moment. A predicted error of 2 % or more gives the warning `Body mesh error`. A hand-made mesh entry without a volume error keeps the count rule (penalty 0.20 below 32 x 32, warning `Coarse body mesh`). The factor also enters the cap sum of a wing with bodies, so it can lower a wing + body score where the cap sets the score (the penalty of the default mesh is below the table). The tests in `tests/test_panel3d_body_mesh.py` check a spheroid of fineness 8 | [Ventorum-3DP](panel3d.md) |
| `body_blunt_end` | 3D panel method with a body alone | Cap: a body has a blunt end (a flat nose or base disk of the body mesh). The panel solve gives attached potential flow there. At a base disk this gives no base drag and no base lift, while a real base separates (base pressure coefficient about -0.1 for small bodies, Hoerner; for a base only). At a flat nose a real flow separates at the sharp rim and reattaches on the body side (a separation bubble, Sigurdson 1986); the result includes the attached-flow pressure on the nose disk and not the bubble or its drag. The warning gives the text of each end type. The penalty alone gives LOW (owner rule). A blunt body with a lifting surface is refused. Both are interim rules until a base-separation model exists. The pressure force check (`mesh_resolution`) reads the same spurious end force, so the two penalties do not add | [Ventorum-3DP](panel3d.md) |
| `body_incidence` | 3D panel method with bodies | The angle between a body axis and the free stream is large: the panel solve has no viscous cross-flow force (Allen and Perkins 1951). Owner rule: a warning, then one band lower with the [band step](#band-step), then also at most LOW (the limits are below the table). The step keeps the order of the scores, so it does not make the score rise with the incidence; the field records the score change | [Ventorum-3DP](panel3d.md) |
| `non_finite_result` | all | Cap: a total coefficient (`CL`, `CY`, `Cl`, `Cm`, `Cn`, `CDi`, `CDp`, `CD_total`) or a section value that is not a finite number gives the full penalty and the rating UNRELIABLE. The direct solves then also report `converged` False | |
| `negative_drag` | all | Cap: a total drag (`CD_total`, or `CDi` when there is no profile drag) or a total profile drag `CDp` below `-NEGATIVE_DRAG_TOLERANCE` (1e-8, a round-off allowance), or a negative section profile drag of a strip (the polar drag in use), gives the full penalty and the rating UNRELIABLE. A negative drag is not physical; the input checks refuse a negative section drag (`Cd0`, `Cd_data`) | |
| `post_stall_branch` | viscous coupling by angle-of-attack correction (lattice solvers and 3D panel method) | Cap: a strip is past the maximum lift of its polar (section slope at or below zero), and the branch search finds more than one converged solution: their CL differ by more than `ventorum.viscous.alpha_correction.BRANCH_CL_DIFFERENCE`. The post-stall result is not unique. The penalty is `ventorum.core.trust.POST_STALL_BRANCH_PENALTY` | [Viscous alpha correction](viscous_alpha_correction.md) |

The penalty values and the thresholds of the caps are in the code; they are design settings, not calibrated values (the drag rule and the panel shape rules of the 3D panel method come from the mesh-error study below). The cap score is $1 - \min(1, \sum \text{penalties})$ over the caps; the score is the smaller of the cap score and the error-model score. The uncertainty bands grow with $1 - \text{score}$, with fixed coefficients; this is why they are not error bars. The band of the lift has one more lower bound for a [thick wing near the ground](#thick-wing-near-the-ground). The notes of the solver (for example a lifting line near the ground) are added to the warnings.

The default body mesh spheroid range is:

:::{include} ../_measured.inc
:start-after: <!-- body-mesh-default:start -->
:end-before: <!-- body-mesh-default:end -->
:::

The penalty of the default body mesh, and its effect on a wing with bodies:

:::{include} ../_measured.inc
:start-after: <!-- body-mesh-penalty:start -->
:end-before: <!-- body-mesh-penalty:end -->
:::

The numbers of the body rules are:

:::{include} ../_measured.inc
:start-after: <!-- body-trust-rules:start -->
:end-before: <!-- body-trust-rules:end -->
:::

The following checks add a warning without a penalty.

- On a [vortex lattice](vortex_lattice.md), an explicit count of 2 to 15 chordwise panels per side on a lifting surface with nonzero geometric camber (a mean line with nonzero ordinates or cambered section data) gives a trust warning without a penalty. A flat symmetric mean line such as NACA 0012 has no camber and gives no warning. On the main surface the warning says that a coarse chordwise grid can change the sign of the pitching moment: a chordwise mesh study on cambered sections found that NACA 23012 at aspect ratio 40 with 4 uniform chord rows gave a pitching moment of opposite sign to the 2D panel reference and to finer grids. Repeat the case with at least 16 chord rows. On another lifting surface the warning says that the mean line has too few chordwise panels to resolve the camber moment. In both cases the panel loads supply the camber moment in place of the polar `Cm0`. The automatic count is at least 16. The score and the factors do not change.
- On a surface with a mean line or a chordwise control, a strip with $|a_0/(2\pi)-1| > 0.05$ gives a note about the control point shift. This shift can change camber lift, flap effectiveness and the aerodynamic centre.

- The near-field side force and yawing moment are compared with the far-field values of the Trefftz plane (`CY_farfield`, `Cn_trefftz`). The rule and its reason are in [Forces and moments](forces_and_moments.md) (section *Far-field lateral diagnostics*).
- The nonlinear lifting line gives the number of strips at a round wing tip that have the chordwise speed of the free stream, and their part of the area (see [Round wing tips](numerical_lifting_line.md#round-wing-tips)).
- The nonlinear lifting line gives a note that the solution may not be unique for a state that its usual solves did not find, when the last solve moved single strips or when no strip has the chordwise speed of the free stream (see [Round wing tips](numerical_lifting_line.md#round-wing-tips)).
- The nonlinear lifting line refuses a state with strips of that rule, or of the last solve, that is too far from the linear lifting line. The result is then not converged, with a note (see [Round wing tips](numerical_lifting_line.md#round-wing-tips)).
- Morino Kutta condition of the 3D panel method: the condition is linear, so the panel solve has no Kutta iteration (`kutta_converged` is always True and `kutta_iters` is 0) and the convergence flag refers only to the linear solve. The note gives the trailing-edge pressure jump (`kutta_residual`) when the result has it (`ventorum.core.trust.morino_kutta_note`, inputs `kutta` and `kutta_residual` of `evaluate_aerodynamic_trust`).
- Mean-line lattice conditioning: on a vortex lattice on a cambered section mean line, straight horseshoe legs would leave the curved mean surface; with narrow strips they passed close to control points of other strips, and the solve was near-singular. The legs now follow the mean surface (see [Vortex kernels](vortex_kernels.md)). The rule stays as a diagnostic: the vortex lattice warns when the strip lift changes by more than 0.3 between neighbouring strips of such a surface (strips at a deflected control are left out).

### Band step

Four rules lower the rating by one band after the score is known:

- two converged solutions of a section polar (`two_solution_rating`);
- two converged solutions of a lifting line whose loads are close
  (`two_solution_pair`);
- reverse flow or stagnation at a trailing edge with the pressure Kutta
  condition (`pressure_kutta_reverse_flow`);
- a large body incidence (`body_incidence`).

A HIGH or MODERATE score goes to the lower limit of the next band. A lower
score is multiplied by 0.40/0.65, the LOW limit over the MODERATE limit: a
LOW score becomes UNRELIABLE, and an UNRELIABLE score also falls. The step
keeps the order of the scores: a better result never gets the lower score.
Each factor records the change of the score.

Some rules act later, on a finished score: a second branch from a hysteresis
pass or a seeded search, the residual limit of the float32 solves, open
separation of the strip layers, and the stall, Mach number and convergence
rules of a time history. The new score is the lower of the old score and one
minus the sum of the factors without the error model. A later rule thus never
gives a higher score, a higher rating or a narrower uncertainty band.

### Ground proximity text

For a wing, the penalty of `ground_proximity` is the same for all methods. The
text of the warning depends on the method:

- Vortex lattice, also with the viscous coupling and free-air section polars:
  the model has no thickness and no viscous effects in the gap. At low lift, a
  real thick section gains less lift here, or loses lift.
  [Section thickness near the ground](../user/ground_effect.md#section-thickness-near-the-ground)
  gives the reason, the sources and the measured size of this effect. The
  sentence about low lift stays away when the result has the note of the next
  section.
- Viscous coupling of the vortex lattice with section polars at the strip
  height: the polars include 2D thickness and viscous effects. The model has no
  three-dimensional viscous flow in the gap. When only some strips read a polar
  at their height, the text names both parts.
- 3D panel method: the method includes the section thickness. It does not model
  viscous flow in the gap.
- Viscous coupling of the 3D panel method with section polars at the strip
  height (V1) or with strip boundary layers (V2): the coupling adds 2D viscous
  effects at the strip height. The model has no three-dimensional viscous flow
  in the gap. With free-air section polars the text is that of the 3D panel
  method.

### Thick wing near the ground

Section thickness lowers the lift of a wing near the ground. The vortex lattice
misses this effect, and the inviscid 3D panel method overstates it. In a
wind-tunnel test of thick wings the measured lift is between the two results.
The rule `thick_wing_ground` lowers the rating of both solvers when these
conditions apply:

:::{include} ../_measured.inc
:start-after: <!-- thick-wing-rule:start -->
:end-before: <!-- thick-wing-rule:end -->
:::

$C_L$ is the lift coefficient on the projected area of the main wing, $\Lambda$
its mean quarter-chord sweep, $\bar c$ its mean chord and $\bar h$ the mean over
its span of the smallest clearance. The
[user page](../user/ground_effect.md#rating-of-a-thick-wing-at-low-lift) defines
each value. It also gives the measured limits and the sources of the test.

The height limits and the ratings are owner rules, with one set for each solver.
A viscous coupling of the 3D panel method follows the set of that method. The
limit of the lift coefficient is a fit, not a theory.
`validation/thick_wing_ground.py` measures the lift coefficient at which the
ground lift gains of the two solvers differ by 5 % of the lift. One formula
describes wings of different thickness, aspect ratio, sweep, taper, twist,
dihedral, camber and flap angle, up to the height limit of the 3D panel method.
Two of its factors have a simple meaning:

- $AR/(AR + 2)$ is the lift slope of an elliptic wing in the Lanchester–Prandtl
  lifting-line theory divided by the section slope $2\pi$.
- $\cos^2\Lambda$ is the ratio of the dynamic pressures normal to the
  quarter-chord line and in the free stream. The normal component alone sets the
  pressures of a long swept wing
  ([Jones, 1947](https://ntrs.nasa.gov/citations/19930091936)).

The band `uncertainty_CL` of a result with the rule is not smaller than this
estimate of the thickness effect:

$$\Delta C_L = 0.05\,C_{L,\mathrm{lim}} + r\,(C_{L,\mathrm{lim}} - C_L),
\qquad r = \frac{t/2}{\bar h - t/2}$$

$C_{L,\mathrm{lim}}$ is the limit of the lift coefficient and $t$ the mean
thickness. At the limit the effect is 5 % of the lift, which defines the limit. The
effect grows when the lift falls. The slope $r$ of the vortex lattice is the half
thickness divided by the gap below the skin, with the mean clearance $\bar h$ of the
sheet. The lift of the 3D panel method already contains the effect. From its lift
$C_L - \Delta C_L$, the same line has the slope $r/(1 + r) = (t/2)/\bar h$. The slope is
an estimate, not a theory. `validation/thick_wing_ground.py` compares the band with
the measured effect and stops when it covers less than 95 % of the cases with the
rule. The [user page](../user/ground_effect.md#rating-of-a-thick-wing-at-low-lift)
gives the result. The bands of the drag and of L/D do not have this term.

The clearance ratio falls when the wing goes down, and the limit of the lift
coefficient rises. The sum of the two ground penalties thus never falls when the
wing goes down, and it never rises when the lift coefficient rises. The code is
in `ventorum/core/_thick_wing.py`.

## Sideslip

The calibration covers lift, Trefftz induced drag and pitching moment.
Even a HIGH rating gives no error estimate for side force $C_Y$, roll
$C_l$, yaw $C_n$ or their sideslip derivatives. This also applies to
analytical and finite-difference derivatives at zero sideslip. Check
their signs and magnitudes against data for the same geometry and
attitude. On a planar wing, a lifting line can give the wrong sign of
the roll response.

For a nonzero sideslip angle $\beta$ the steady score gives a warning.
The following rule uses $B = \lvert\beta\rvert$ in degrees. The code
compares angles in radians without wrapping them.

| Range [deg] | Penalty | Maximum score | Highest rating |
| --- | --- | --- | --- |
| $0 < B \le 5$ | 0 | 1.00 | HIGH |
| $5 < B \le 10$ | 0.20 | 0.80 | MODERATE |
| $B > 10$ | 0.40 | 0.60 | LOW |

Add the penalty once to the other envelope penalties. Keep the lower
of the envelope score and the calibrated score. The same 0.60 limit and
warning apply at and above 20 deg. Sideslip alone cannot give UNRELIABLE.
A body alone (3D panel method, no lifting surface) has no sideslip
penalty and no sideslip warning: the body incidence rule rates the angle
between the body axis and the free stream, with alpha, beta and the body
attitude, so an axisymmetric body gets the same rating in sideslip as at
the same angle of attack. A wing with bodies keeps the sideslip rule.
Other checks can still give that rating. At zero sideslip the
rule adds no factor or warning. The near-field and far-field comparison
has its own warning. A small absolute load can pass that comparison at
large sideslip. The comparison does not test roll.

The limits are engineering judgements. Goodman and Brewer (1948) used
local yaw increments of 5 deg. Shah et al. (2025, Fig. 13 and Table 5)
found differences in yaw even within their fit over ±5 deg.
Poland et al. (2026, Figs. 11 and 13) found different trends for roll,
pitch and yaw on a kite. DeVoria and Mohseni (2017, Fig. 10) found
increasing roll discrepancies above 20 deg for their vortex model.
These comparisons establish no universal failure angle or error percentage.

In free air, compare the body and free-stream wake directions for the
vortex lattice. The steady panel wake follows the body x axis there.
In ground effect the wake stays parallel to the ground. Check bank,
both tip clearances and possible separation. The height limits still
apply. There is no separate calibrated sideslip range in ground effect.

## Drag rating near the ground

The rigid wake starts at the actual shedding edge. Its distance from the
opposite image affects the Trefftz induced drag. A real wake can descend
and roll up. The clearance check leaves the wake, the image, the half
factor in the drag integral and all coefficients unchanged. See
[Forces and moments](forces_and_moments.md).

Let $H$ be the normal distance to the ground plane in m. For each shedding
endpoint $i$, use its height $H_i$ and section chord $c_i$ in m. Use the
strip chord if the endpoint chord is unavailable. Let $H_{\min}$ be the
smallest clearance of the lattice or the complete panel skin in m, and
let $c_{\max}$ be the largest physical chord in m. The two ratios are

$$
g_{\mathrm{TE}} = \min_i (H_i/c_i), \qquad
g_{\mathrm{min}} = H_{\min}/c_{\max}.
$$

The VLM, the linear and nonlinear lifting lines, the 3D panel method
(Morino and pressure Kutta) and their viscous couplings use the same
rule for each case on the CPU and GPU. The lifting lines still refuse
cases below their ground limit. Fourier has no ground model.

At $g_{\mathrm{TE}} \le 0.15$ the solver warns about wake height.
At $\min(g_{\mathrm{TE}},g_{\mathrm{min}}) \le 0.10$ it sets
`drag_rating` to `UNRELIABLE` for CDi, total drag, L/D and quantities
derived from drag. Only the heuristic bands of CDi and L/D use a score
of zero in this case. The overall score, rating, penalties and CL band
keep their usual rules, including the ground proximity penalty.
Otherwise `drag_rating` follows the overall rating and all three bands
use the overall score.

The limit is a conservative use rule. The gap scale follows
K. V. Rozhdestvensky, *Aerodynamics of a Lifting System in Extreme Ground
Effect* (2000), chapters 2 to 4 (chapter range to be checked). Neither threshold guarantees accuracy
at larger gaps.

## Height stability of the lifting lines

The linear and nonlinear lifting lines keep the lift of each section at its
quarter chord. The aft shift of the lift near the ground is missing (see
[Lifting lines: the missing shift of the lift](ground_effect.md#lifting-lines-the-missing-shift-of-the-lift)).
Each result of these solvers in ground effect that gives the height derivative
of $C_m$, the height centre $x_h$ or the Irodov margin has a note. The note
starts with "Trust rating UNRELIABLE for" and names the quantities. The rule
does not depend on the height. It applies also to a wing with a tail and to the
viscous coupling of the lifting lines.

| Result | Place of the rating |
| --- | --- |
| `height_derivatives` | `notes`, and `irodov["trust_rating"]` for the margin |
| `derivative_matrix` | `notes`, below each table of `as_table()`, and `diagnostics["irodov"]["trust_rating"]` for the margin |
| `GroundEffectSweepResult.compute_stability_derivatives` | `warnings` |
| `plot_pitch_stability` | Title and legend |
| `input_error_bars` with an uncertainty of `h` | `notes` of the result and of the bar of $C_m$, and below the table of `summary()` |
| `gradients` of $C_m$ with respect to `h` | `notes` |
| `gradient_vjp` with a seed for $C_m$ and the input `h` | `RuntimeWarning` |
| Agent tools | `trust_rating` of `irodov` and of the Irodov rows, `trust_score` (0) of these rows, and the notes |

In the wind axes with sideslip, $C_l$ also holds a part of the pitching moment.
The note then names $C_l$ too.

The key `trust_rating` of an `irodov` dictionary gives the rating of the margin for
each solver. For the vortex lattice it is the lowest rating of all solved cases
(the base state and the steps).

The rule changes no coefficient. The trust score, the rating and the bands of
$C_L$ and $C_{D_i}$ do not use it, because the height centre does not enter them.
`ventorum.core.trust._lifting_line_height_note` gives the text.

## Stall of a tabulated section polar

The rule `stall_proximity` reads one stall point on each side of each section polar. The lift and the angle of this point are the limits of the rule. `ventorum.core.trust.polar_limits` gives them to all solvers, to the load histories and to the viscous coupling. The loads do not depend on them. The [lift estimate of a short table](viscous_alpha_correction.md#lift-error-of-a-short-table) does not use this point: it stops only past the largest lift of a table.

The largest lift of a table is not always its stall. A table of wide angles contains the deep stall. There the lift can reach a second maximum near 45 deg (the flat-plate branch of L. A. Viterna and R. D. Corrigan, NASA CP-2230, 1982). For a thin section at a low Reynolds number, this maximum can be larger than the lift of the attached flow. The attached lift of a thin section can also stay almost constant after a first small fall (the thin-airfoil stall of G. B. McCullough and D. E. Gault, NACA TN 2502, 1951).

Therefore the rule finds the first real lift peak of this walk:

1. Start at the zero lift of the attached flow: the zero lift next to an angle of 0 deg. A table that does not reach this zero lift starts at the table end on that side. A second zero lift in reverse flow does not count.
2. Go to larger angles for the positive stall. Go to smaller angles with the negative lift for the negative stall.
3. A lift maximum of this walk is a real peak when all of these conditions apply: the lift falls below it by at least 0.5 % of its value; the lift does not rise above it again within 2 deg; and the maximum is at least 25 % of the largest lift of the walk. The first real peak is the stall.
4. Without a real peak, the stall is at the largest lift of the walk. A point at an end of the table is not a stall: the table can stop before the stall. With the completion option, the walk reads the input points only.

The values 2 deg, 0.5 % and 25 % are code settings. They are not calibrated. A dip that the lift passes within 2 deg is, for example, a step of a table of several Reynolds numbers, a short dip from a laminar separation bubble or the noise of digitised data. The share of 25 % keeps a small lift reversal near zero lift from being a stall.

The rule reads the lift only. These cases are wrong:

- The lift never falls before the deep stall. The rule then finds no stall before the deep stall.
- The lift rises above the attached peak again within 2 deg of it. The rule does not find this peak.
- A dip of more than 2 deg is not a stall, for example a long separation bubble at a very low Reynolds number. The rule takes it as the stall. The rating is then lower than necessary.
- Noise near a flat top can move the stall by a small angle.

## Saw-tooth rule

The rule `numerical` adds the penalty 0.40 when the spanwise circulation of a surface has a saw-tooth: the strips alternate up and down. Such an odd-even oscillation is the mode of a near-singular system. An example is the former mean-line lattice with straight horseshoe legs (see the item *Mean-line lattice conditioning* above): on narrow strips its circulation oscillated at the wing tips, and the totals were wrong.

Detection. Let $\Gamma_j$ be the circulation of strip $j$ of one surface, in spanwise order, and $d_j = \Gamma_{j+1} - \Gamma_j$ the strip-to-strip step. A step with $|d_j| \le 10^{-6}\,\Gamma_{\max}$ has no sign. The scale $\Gamma_{\max}$ is the largest $|\Gamma|$ of all strips of all surfaces of the case. A surface whose largest $|\Gamma_j|$ is below $10^{-6}\,\Gamma_{\max}$ is not measured. Such a surface has no load (for example a vertical fin at zero sideslip and zero rates, or an untwisted, uncambered surface at its zero-lift angle): its circulation is round-off, and the steps of round-off have random signs. With the largest $|\Gamma_j|$ of the surface as the scale, these steps gave a false saw-tooth. With one surface, $\Gamma_{\max}$ is the largest $|\Gamma_j|$ of that surface. If $\Gamma_{\max}$ is zero or not finite, each surface uses its own largest $|\Gamma_j|$. Step $j$ is a sign change when $d_j d_{j-1} < 0$. The measure is the longest run of consecutive sign changes (`ventorum.core.trust._sign_change_run`). A step without a sign is not a sign change, so it stops the run. The rule acts when the run of one surface is 3 or more (`ventorum.core.trust._SAW_TOOTH_RUN`). The warning gives the run.

Rationale. A smooth load has physical extrema: the maximum at the root, and two extrema at each edge of a part-span control, of a gap between controls or of a strong change of twist. These extrema are isolated: each gives one sign change. A load feature only one strip wide (a narrow control or gap on a coarse mesh) gives two consecutive sign changes, up then down. Three or more consecutive sign changes need two neighbouring one-strip features of opposite sign, which is the saw-tooth. The number of physical extrema grows with the number of controls, but their run does not; when the mesh is refined the features get wider and the run gets shorter. The measure therefore does not depend on the number of controls and does not grow with the mesh for a converged solution. The former rule counted all local extrema of the circulation (penalty for more than six). Each part-span control adds about two extrema per side, so a smooth solution with a flap and an aileron got the penalty, and the rating changed with the mesh.

Control edges. A control edge is a spanwise strip boundary inside one surface where the control changes: a control starts or ends there, or two controls with different names, hinges or deflections meet. This includes a control at zero deflection (for example the base case of the control derivatives): such a control still changes the lattice at its span edges (the hinge nodes and the legs of the control strips). The root of a symmetric surface with a deflected antisymmetric control is also a control edge. A jump of the deflection gives a jump of the spanwise slope of the load with a logarithmic shape, and the change of the lattice at the edge gives a small local change of the load. When the mesh resolves the edge, these features can give a small peak, a dip one strip wide and a bump next to the edge. An example is a swept wing (25 deg, taper 0.5, aspect ratio 8, NACA 2412 mean line) with a flap and an aileron at zero deflection, 96 spanwise and 32 chordwise panels, at alpha 6 deg: the inner flap edge gives a run of 3 (test `test_zero_deflection_control_edge_is_not_flagged`). This is three consecutive sign changes of a correct result, not a numerical problem. The measure therefore does not count the steps near a control edge: a step $d_j$ whose two strips $j$ and $j + 1$ are both within two strips of a control edge (`ventorum.geometry.lattice.CONTROL_EDGE_STRIPS`) has no sign, as a step below the tolerance. These are the three steps across the edge. A saw-tooth that starts at a control edge and continues beyond these steps still gives a run of 3 or more. The lattice keeps the masked steps in `VortexLattice.control_edge_step` (`ventorum.geometry.lattice.control_edge_steps`), from the controls of the strips. The threshold (3) and the penalty (0.40) do not change.

The single path (`ventorum.core.trust.lattice_spanwise_stats`, used by the lattice solvers and by the angle-of-attack coupling on a lattice), the batch path (`spanwise_stats_batch`, with the entry `control_edge_step`) and the GPU loads kernel (with the mask as an input) compute the same measure; the tests check that the paths agree. A result without a lattice (for example the 3D panel method) gets the measure without the control-edge mask. A wing with two or more controls that are each about one strip wide and have alternating deflections can still give a run of 3 or more. Such a mesh does not resolve the controls; use more spanwise panels.

## Near field and circulation

The vortex lattice takes its near-field loads from the velocity at the bound
vortices and at the chordwise legs. The Kutta-Joukowski force of the
circulation of strip $s$, $\rho\,\Gamma_s\,\mathbf{U}_s\times\mathbf{t}_s$,
with the onset velocity $\mathbf{U}_s$ [m/s] (free stream, body rates and body
wash) and the trailing-edge span vector $\mathbf{t}_s$ [m], does not use the
velocity near the vortices. On a right lattice the two forces are close. A
lattice can fail where the legs of two parts come close, for example on thin
strips at a joint of two surfaces. Then the near-field force can be many times
the right one, although the circulation can still be right. The rule
`near_field` reads two shares of the force across the free stream for each group
of joined surfaces (surfaces that share edges), and it uses the largest share of
the groups (`ventorum.aero.loads.near_field_shares`). A share of all strips
together can hide a wrong tail behind a large right wing.

- The near field: the near-field force of the group minus the force of its
  circulation. The limit is 0.15 for a main-wing aspect ratio of 2 or more in
  free air or at a ground clearance of one chord or more, else 0.3. The tip and
  side-edge loads of a low aspect ratio and the ground images are real
  differences.
- The legs at strip edges whose two sides have other bound points, for example
  where two controls with other hinge fractions meet: the induced-velocity
  force of these legs. The legs of the two sides are one vortex, so it should
  almost cancel. The limit is 0.05 for an aspect ratio of 2 or more, else 0.25.
  The rule does not use it below a ground clearance of 0.15 chord.

The reference of a share is the force of the circulation of the group. It is not
less than the force of a force coefficient of 0.1 on the strip area of the
group, so a tail at zero lift does not have a large share. It is also not less
than 5 % of the reference of all strips together, so a very small part in the
flow of a wing does not have a large share of its own small force.

A share above its limit gives the penalty of an error of that size. The limits
are design values. They are above the shares of almost all right results in a
study of random lattices. A false force below them gets no penalty. The rule
does not see a fault that changes the circulation and the near field together.
The induced drag of the Trefftz plane does not use the near field. The march,
the harmonic solver and the free flight take the rule from the steady solve of
their mean state.

## Strip-spike rule (viscous lifting line)

The rule `numerical` also adds the penalty 0.40 when the converged primary post-stall root of the viscous lifting-line coupling has a strip spike. The coupling is the Lanchester–Prandtl lifting line with the angle-of-attack correction for the section polars. The rule applies only when the primary root has at least one post-stall strip. It does not apply to an alternative post-stall branch, an attached-flow result, the vortex lattice, the 3D panel method or an inviscid lifting-line result. The lifting-line restart rejects a candidate root with a strip spike. A converged primary root can still have one, so the trust score reports it. The physical test is the same test that the restart uses to reject a candidate root.

Detection. Use the full span of the lattice. Ignore steps across surfaces and at control edges, as for the saw-tooth rule. A strip $j$ at the centre of three strips $j-1, j, j+1$ triggers the rule in either of two cases. The second difference of the binary post-stall mask $s_j$ is largest in magnitude, $\lvert s_{j-1}-2s_j+s_{j+1}\rvert=2$: one stalled strip between attached strips, or one attached strip between stalled strips. Alternatively, the strip angles $\alpha_{v,j}$ [rad] have a turn: adjacent centre gradients $g_{j+1/2}=(\alpha_{v,j+1}-\alpha_{v,j})/h_{j+1/2}$ [rad/m], with $h_{j+1/2}=(w_j+w_{j+1})/2$ [m], have opposite signs, and both steps exceed the local angle range of the linear section:

$$
G_j=\frac{\max P_j-\min P_j}{a_j c_{j,\mathrm{chord}}} \quad [\mathrm{rad/m}].
$$

Here $w_j$ is the strip width [m], $c_{j,\mathrm{chord}}$ the strip chord [m], $a_j$ the section lift slope [1/rad] and $P_j$ the lift table used in the residual. An unresolved turn within the round-off margin of the restart test counts as sharp. A strip without a lift table has an infinite angle range and does not trigger the angle-turn test. For the one-strip test, resolve a post-stall flag within the round-off margin of an interior lift-extremum knot to the flag at the knot, where the interpolated slope is zero, as the restart checks do. The stored `details["post_stall_strips"]` keeps the original flags. The warning names the full-span strip indices [0 to $n_\text{strips}-1$] at the centre of each spike.

Penalty and messages. The trust score adds the penalty 0.40 to the `numerical` factor and adds a warning that names the strip indices to the trust warnings. The solver also writes the same warning to `details["notes"]` and records `details["strip_spike"]` and `details["strip_spike_strips"]`. The penalty is applied once for each result. Loads, convergence flags and the sweep continuation do not change. The saw-tooth rule and the strip-spike rule are independent numerical indicators: if both apply to one result, both penalties add to the `numerical` factor (0.80 in total). The rule is a cap and is not calibrated. The restart checks the same condition on each candidate, continuation and clean start, and rejects a candidate with a strip spike.

## 3D panel method

`ventorum.core.trust.panel3d_mesh_checks` gives the mesh rules of Ventorum-3DP. The thresholds are the `PANEL3D_*` constants of `ventorum.core.trust`. A mesh-error study of the method calibrated them. The mesh errors were measured on 2026-10-16.

The calibrated error model (see above) rates the chordwise and the spanwise panel counts of the 3D panel method. `evaluate_aerodynamic_trust` calls `panel3d_mesh_checks` with `error_model=True`: the chordwise-count rule is then not applied, and the elongated-panel rule gives its warning without a penalty. Without `error_model` the function applies all the rules below, as calibrated by the earlier study.

Error levels. A *warning* means a probable mesh error above 2 % in CL or above 4 % in the Trefftz-plane CDi. A *strong warning* means a probable mesh error above 5 % in CL or above 10 % in CDi. The CDi limits are twice the CL limits because the induced drag goes with the square of the lift: one circulation error gives about twice the relative error in CDi. As a cap, a drag warning limits the result to the MODERATE band and a strong warning to the LOW band.

Indicators of the discretization error (factor `mesh_resolution`, the penalty of the worse level):

- Near-field and far-field drag. In potential flow the pressure drag of the surface and the induced drag of the Trefftz plane are equal; on a mesh they differ. The rule compares `|CD_nearfield - CDi| / |CDi|` with a warning limit and a strong limit (`PANEL3D_DRAG_WARN_REL`, `PANEL3D_DRAG_STRONG_REL`). It does not act when the difference is below an absolute floor (`PANEL3D_DRAG_ABSOLUTE_FLOOR`): at zero lift both drags are zero and the relative difference has no meaning. For a body alone the same comparison is the pressure force check: a closed body without a wake has no pressure force in potential flow (d'Alembert's result), and a blunt base or a sharp edge gives a spurious force. The body check does not use the relative difference and the floor: it compares the force on q times the largest body section area with one level for each body profile, so the check does not depend on the reference area. Above the level the penalty is that of the strong limit. The section [Pressure force of a body alone](panel3d.md#pressure-force-of-a-body-alone) gives the levels, their measurement and what the check cannot see.
- Chordwise panel count (only without the error model). The chordwise count controls most of the mesh error of CL and CDi. The rule compares `n_chord` with two minimum counts (`PANEL3D_N_CHORD_WARN`, `PANEL3D_N_CHORD_STRONG`). The panel solver gives its chordwise count per surface (`SolverSettings.n_chord`, or the default count of the solver). With the count, the warning "chordwise panels longer than the gap" also acts for the panel method, with the largest strip chord as for the vortex lattice.

Panel shape and validity (factor `mesh_adequacy`, the penalties add):

- Panel aspect ratio and skew. The study found that the largest panel aspect ratio and the largest skew do not predict the mesh error. On a normal wing mesh the largest aspect ratio comes from the trailing-edge base panels, the tip caps and the short panels of the cosine spacing, and the largest skew comes from the triangles of the tip caps and of the control-surface edges. The rules therefore use the median panel (`PANEL3D_ASPECT_RATIO_PERCENTILE`, `PANEL3D_SKEW_PERCENTILE`). At a fixed chordwise count, a large median aspect ratio means few spanwise strips and a larger error, so the aspect-ratio limit (`PANEL3D_MAX_ASPECT_RATIO`) is a calibrated warning that adds to the drag rule (with the error model: a warning without a penalty). The skew limit (`PANEL3D_MAX_SKEW`) is not calibrated: the median skew of the study meshes stayed well below it.
- Warp. The limit `PANEL3D_MAX_WARP` is not calibrated: the study meshes had no warped panels.
- A mesh that is not watertight, and folded panels. A panel that is not convex (`n_nonconvex` of `check_mesh`) comes from a folded strip, and the result of such a mesh has no value. This rule has a large penalty (`PANEL3D_PENALTY_NONCONVEX`). A surface that intersects itself or its mirror image (`n_self_intersections` of `check_mesh`) gets the same penalty; the 3D panel solver refuses such a mesh before the solve, so the rule acts only on meshes that other code checks.
- A steep root. When the first panel row of a symmetric surface has a dihedral of 60 deg or more (`ventorum.panel3d.mesh.STEEP_ROOT_DIHEDRAL_DEG`), with the root thickness scaling the factor gets a note without a penalty: the result needs a spanwise convergence study. Without the scaling the pressure coefficient at the root is singular: the factor gets a warning and the cap penalty `PANEL3D_PENALTY_STEEP_ROOT_UNSCALED` (0.40, a choice, not calibrated).

Calibration method. Wings of different aspect ratio, taper, sweep, dihedral, section (symmetric and cambered), ground clearance and flap deflection were solved on a grid of chordwise and spanwise panel counts, with the default spacings. The reference value of each wing is the Richardson extrapolation of a chordwise refinement and of a spanwise refinement (`ventorum.panel3d.convergence.order_and_extrapolation`), added with a separable error model. The same procedure was checked on a sphere and an ellipsoid against the exact solutions of `ventorum.reference.analytic3d`. Each threshold is the value that best separates the meshes above the error limit of its level from the meshes below it (the largest balanced accuracy; on a flat optimum, a round value inside it).

Recalibration. Repeat the study with the new solver version: the same wing set, the same reference procedure and the same error limits of the two levels. Set each threshold again to the value with the largest balanced accuracy. Keep the error limits, so that the meaning of a warning does not change.

Limits. The indicators give a probable error, not a bound. The thresholds hold for the cases of the study: attached flow, sections with a closed trailing edge, and the default chordwise (cosine) and spanwise spacings. For an error estimate of one result, use `panel_estimate_mesh_error` (separate chordwise and spanwise Richardson extrapolations of three mesh levels each, added with a separable error model; see [Ventorum-3DP](ventorum_3dp.md), section *Mesh convergence and Richardson extrapolation*).

Bodies. A body-only 3D panel case (no lifting surface) skips the wing rules and the calibrated error model: the coarse spanwise count warning, the error model, the chordwise lift bias note, the chordwise panels-longer-than-gap rule, the Morino Kutta note, the near-field/far-field Trefftz lateral comparison, the section stall rule, the side-edge vortex warning and the sideslip penalty do not apply (the body incidence rule counts beta). The near-field pressure drag and far-field induced drag comparison stays as the body pressure force check: a closed body without a wake has no pressure force in potential flow, and a blunt base or a sharp edge gives a spurious force. The check measures the force on q times the largest body section area (see the near-field and far-field drag rule above). Its rating comes from the body rules: the body mesh resolution factor `body_resolution` (graded from the enclosed-volume error of the body mesh), the pressure force check factor `mesh_resolution`, the blunt end factor `body_blunt_end`, the body incidence rule `body_incidence` and the panel validity factor `mesh_adequacy`. A body alone at any wing setting that does not change its body mesh keeps the same rating and notes. In ground effect the ground proximity rule uses the largest body diameter $D$ instead of the largest chord, and a body alone in ground effect is at most MODERATE (a wing with bodies in ground effect gets the ground note only). The rules for the body mesh and a body at incidence also act on a wing with bodies; a body with a blunt end is solved alone only (with a lifting surface it is refused). The blunt end rules are interim rules until a base-separation model exists. The volume error does not see the axial panel count of a linear body (straight lines between stations), so the factor of the linear profile is larger. Every body result adds the potential-flow limits note: the panel solve has no viscous cross-flow lift, the Munk moment is usually larger than the moment of a real body (afterbody separation), and a blunt base separates in real flow; a closed body without a wake has no pressure force in steady potential flow, so a blunt base or sharp edge gives a spurious force (Munk 1924; Multhopp 1942; Allen and Perkins 1951; Jorgensen 1977). A small wing-body gap (below the small-gap threshold, from the mesh-pair spread measured by `validation/panel3d_body_gap.py`) adds a note without a penalty that the result depends on the mesh at this gap; the rating is not lowered because that measured spread is not in the LOW band of the error table. The note also says that the body component loads change most at small gaps, with the body Cm change that the script measures at its smallest gaps.

:::{include} ../_measured.inc
:start-after: <!-- body-gap-threshold:start -->
:end-before: <!-- body-gap-threshold:end -->
:::

## Slender bodies in the lattice solvers

Each result of a lattice solver with slender bodies has trust notes on the
[load of a body in the field of the lifting surfaces](bodies.md#load-of-the-body-in-the-field-of-the-surfaces)
(`ventorum.core.trust._body_field_notes`). The notes do not change the score.
The solver does not issue them as run-time warnings.

The first note gives the model (two terms, without viscosity), the range of
the comparison with the panel model and the accepted error of the moment
slope. More notes come only when they apply:

| Note | Condition |
| --- | --- |
| Outside the comparison, with the value and the range | The fineness, the height over the width of the section, the aspect ratio of the surface with its joined surfaces, the half width over the semi-span of the surface, or the height of the surface over the half height of the section is outside the range of the layouts. |
| Outside the comparison, with the reason | The body is beside the plane of symmetry, or it has roll or yaw. More than one body is on one surface. The body has a blunt nose, an open end or a separation station. A vertical surface crosses the body beside its axis. An end of the body is inside the chord of a surface. A wide body has a nose that is at least twice as long as its tail. |
| Ground clearance | The clearance of the body is below the smallest value of the layouts in ground effect. |
| Body mostly ahead of the wing near the ground | The moment can be too small. The comparison gives this error. |
| Surface that clears a body | The comparison has only plain wings and a plain tail above a round body. The note gives the range of the height. |
| Vertical part only | With sideslip, a roll rate or a yaw rate: the side force, the rolling moment and the yawing moment of the bodies do not contain the field of the surfaces. |

A fin in the plane of the body axis gives no load on the body, so no note
names it.

`validation/body_field.py` measures the errors of all layouts, and
`tests/test_body_field_validation.py` checks that each limit is inside the
range of the layouts.

:::{include} ../_measured.inc
:start-after: <!-- body-field-ground:start -->
:end-before: <!-- body-field-ground:end -->
:::

The older warnings for a fineness below 4 and for a ratio of the radius to
the semi-span above 0.3 stay run-time warnings. They also hold for the
isolated loads and for the carry-over lift.

## Unsteady vortex-ring dynamic derivatives

`ventorum.dynamic_derivatives` keeps the steady trust score and rating of the mean state (`base.totals.trust`), and applies four unsteady diagnostic rules (`ventorum.unsteady.derivatives`). None of these rules changes the steady score or rating: the chordwise-count rule and the wake-step rule add a warning to `trust.warnings` and `trust_notes`, and the other two add notes to `trust_notes`.

| Condition | Level | Reason |
| --- | --- | --- |
| `n_chord < 8` (`MIN_UNSTEADY_N_CHORD`) | warning (in `trust.warnings` and `trust_notes`) | Unsteady pitching-moment derivatives (`Cm_q`, `Cm_alpha_dot`) converge at second order with the trailing-edge load correction, and need at least 8 chordwise panels for chordwise convergence. |
| Strip ratio `dx_TE,s / dx_w` outside `[0.8, 1.25]` (`DX_TE_RATIO_MIN`, `DX_TE_RATIO_MAX`) | warning (in `trust.warnings` and `trust_notes`) | All strips share one wake time step `dt = dx_w / V_inf`, where `dx_w` is the strip-width-weighted mean trailing-edge panel length. Strong taper causes a local phase-step mismatch between the bound trailing-edge panel and the first wake row. |
| Maximum reduced frequency `k > 1.0` (`MAX_VERIFIED_K`) | note (in `trust_notes`) | Reduced frequencies above 1.0 lie outside the verified range of the test suite. |
| Discrete wake length `wake_chords < 5.0` (`MIN_TRUST_WAKE_CHORDS`) | note (in `trust_notes`) | Although the closed-form 3D far-wake tail closes the wake beyond the discrete rows, a discrete wake shorter than 5 chords increases near-wake discretisation error. |

## Stall in unsteady load histories

The time, indicial and free-flight solvers apply the leading-edge pressure
lag of [J. G. Leishman and T. S. Beddoes (1989)](https://doi.org/10.4050/JAHS.34.3.3).
For each strip, the input is the potential normal force. It includes
the circulatory and apparent-mass loads. The solver divides this force by
the local dynamic pressure and strip area. It then applies a first-order
lag with the NACA 0012 time constant $T_p=1.7$ in semichord times.
See the [time-domain equations](unsteady_time_domain.md#pressure-lag-for-the-stall-check).

The steady section rules use the lagged coefficient in place of section
lift. They reconstruct the equivalent angle with the same local slope
as the steady check. They use the static polar limits for each sign.
Where a limit is absent, the fixed limits apply. These are lift limits.
Leishman and Beddoes compare the lagged normal force with the critical
normal force of the section. At positive incidence the normal force is
not less than the lift, so this check is slightly conservative. The check
omits strips at unresolved open slits and reports the omission. The worst accepted
sample can lower the mean-state rating. The check uses the perturbed
indicial history before baseline subtraction and step normalisation.

The reported `strip_cl` projects the force on the mean lift axis and uses
the nominal dynamic pressure. A steady headwind at fixed incidence raises
both the force and the local dynamic pressure. The local coefficient can
therefore stay below stall while `strip_cl` exceeds a limit. A short pulse
can also end before the pressure reaches the limit. In these cases a
trust note explains the difference. The check does not change any load.

## Planned error-bar layers

A calibrated error bar is planned for the force and moment coefficients. It is built in layers, so that each result gets the layers that the available data support, and each layer states its status:

### Layer 1: numerical error (implemented)

Each of the six force and moment coefficients (CL, CD, CY, Cl, Cm, Cn) of a case gets a numerical error bar: the spanwise discretisation error from three mesh levels, with the Grid Convergence Index (GCI) of P. J. Roache (1998). `ventorum.core.error_bars.numerical_error_bars` solves the case on the three levels and builds one bar per coefficient.

The user mesh is the fine level. The nominal counts are `N1 = settings.n_panels`, `N2 = round(N1 / sqrt(2))` and `N3 = round(N2 / sqrt(2))`. The spacing and chordwise count stay fixed. The solver resolves an automatic chordwise count once on the fine mesh because it can depend on the mesh in ground effect.

The fine count and each explicit surface count must be at least 16 per semi-span. A surface override scales by `N_i / N1`, rounded to the nearest integer. A repeated override count cannot give a refinement ratio. When all surfaces override the count, the GCI uses the actual counts of the main surface. In this case, if the unused nominal count is below 16, the main surface count also sets the scale for the three meshes. With the selected counts the representative cell size is `h_i = 1 / N_i`, and the ratios are `r21 = N1 / N2` and `r32 = N2 / N3`.

Observed order. For non-constant ratios the observed order comes from the fixed-point iteration of Celik et al. (2008), with index 1 = fine: `eps21 = f2 - f1`, `eps32 = f3 - f2`, `s = sign(eps32 / eps21)`, `p = | ln|eps32 / eps21| + q(p) | / ln(r21)`, `q(p) = ln((r21^p - s) / (r32^p - s))`. The iteration starts from `p` without `q` (`p = |ln|eps32 / eps21|| / ln(r21)`), runs at most 100 times and stops when the change of `p` is below 1e-10. For monotonic values (`s = +1`) the order is the positive root of the equation without the absolute value, `eps32 / eps21 = g(p) = r21^p (r32^p - 1) / (r21^p - 1)`. The function `g` increases strictly with `p`, from `ln(r32) / ln(r21)` at `p -> 0` to infinity, so a positive order exists only when `R = eps21 / eps32` is below the limit `R_lim = ln(r21) / ln(r32)` (1 for a constant ratio). A fixed point of the iteration where the absolute value changed its sign is not accepted. When the fixed-point map is not a contraction (for example with `r32` much larger than `r21`), the same equation is solved by bisection on `0 < p <= 100`, which has one root.

The convergence state determines the half-width `U`. Use `R = eps21 / eps32` and the limit `R_lim` above.

- `roundoff` applies when both changes are at round-off level. Use `U = 3 * max(|eps21|, |eps32|)`.
- `monotonic` applies when `0 < R < R_lim` and the iteration finds the order. For `0.5 <= p <= 2`, the GCI gives `U = 1.25 * |eps21| / (r21^p - 1)`. Below 0.5, use order 0.5 and a safety factor of 3. Above the formal order of 2, a small fine-level change can give a misleading GCI. Use `U = 3 * max(|eps21|, |eps32|)` and give a note. The comparison at order 2 allows for the iteration tolerance.
- `oscillatory` applies when `R < 0`. Three levels give no interval.
- `divergent` applies when `R >= R_lim` or when `eps32 = 0` and `eps21 != 0`. These levels give no positive order and no interval. Finer levels can still converge. A non-finite value also gives this state, no interval and a note.
- `not_converged_order` applies when `0 <= R < R_lim` and the iteration finds no order. Use `U = 3 * |eps21|`. If the fine and medium values agree exactly but the coarse value differs, use `U = 3 * |eps32|` to avoid a zero interval.

The classification uses the actual ratios. With the levels 48, 32 and 24, the ratios are 3/2 and 4/3. A first-order sequence has `R = 1`. A sequence with order between 0 and 1 has `1 < R < R_lim`. Both are monotonic.

The interval is `[f1 - U, f1 + U]`. The separate Richardson value retains its order limits of 0.5 and 4 for information. For a directional panel estimate above the formal order, add the absolute difference between the base and fine values to `U` to cover the base mesh. If either direction gives no interval, there is no combined estimate.

The dispatch record gives the precision at each level. The scale is `max(1, |f1|, |f2|, |f3|)`. The float64 round-off limit is `1e-12` times this scale. If any level uses float32, the limit and minimum half-width are `1e-6` times the scale, as for the float32 coefficient tolerance in trim. The notes list the precisions in level order. The directional panel estimate applies this check separately to each direction.

Ventorum sets the order limits for the GCI and the rules for oscillation, round-off and an unknown order. These limits are project choices.

Output structure. An `ErrorBar` holds the coefficient name, the fine-level value, the interval bounds (`None` without an interval), a status, a coverage (always `None` here) and one `LayerContribution` per layer (here only `"numerical"`, with the half-width, method, state, observed order, safety factor, extrapolated value, levels and values). The status is one of `"statistically_calibrated"`, `"model_form_estimated"`, `"numerical_only"`, `"input_only"`, `"numerical_and_input"` or `"outside_envelope"`; layer 1 sets only `"numerical_only"` (also for a divergent coefficient, whose interval is `None`). A coverage exists only on a calibrated bar.

Limits. The bar covers the spanwise discretisation error only; the chordwise error is not in the bar. The bar is about the mesh, not about the model: it is not an error against experiment.

Every mesh-level production solve must converge. If one does not converge, the numerical layer raises
`ValueError` and names the level. An iterative residual is not spanwise discretisation error.

### Layer 2: input uncertainty (implemented)

Each of the six force and moment coefficients of a case gets an input-uncertainty bar when the user gives the standard uncertainties (one standard deviation) of the flow inputs and of the linear section properties. The method is first-order (linear) propagation of uncertainty, the law of propagation of uncertainty of the GUM (JCGM 100:2008, section 5.1, equation 10 for independent inputs and equation 13 of section 5.2 with correlations): `u_c(f)^2 = J U J^T` with `J` the gradient of the coefficient with respect to the inputs and `U` the covariance matrix of the inputs. The expanded half-width is `k u_c` with the coverage factor `k` (default 2, GUM section 6). The combination of the numerical layer and the input layer by root sum of squares of independent contributions follows Oberkampf and Roy (2010).

Inputs. `ventorum.core.input_uncertainty.input_error_bars` takes a dict `uncertainties` with optional keys `alpha` [rad], `beta` [rad], `phi` [rad], `V_inf` [m/s], `rho` [kg/m^3], `h` [m] (ground effect only), and `sections` (a dict of surface name to dict with optional `a0` [1/rad], `alpha_L0` [rad], `Cd0` [-], `Cm0` [-]). A section uncertainty of a surface applies to every strip of that surface and is fully correlated along the span: the gradient is summed over the strips of the surface before the propagation. An optional `correlations` dict gives correlation coefficients of pairs of flow inputs in [-1, 1]; the default is independent inputs.

Gradients. The gradients come from `ventorum.gradients` (discrete adjoint) when the configuration is in its scope. Outside its scope (the Fourier solver) the flow-input gradients come from central differences of the production solve with the steps alpha 0.5 deg, beta 1 deg, phi 0.5 deg, `V_inf` 1 %, `rho` 1 % and `h` 5 % of the smallest ground clearance; section inputs are then refused. The result states the method per input (`"adjoint"` or `"central differences"`). The adjoint runs on the device of the production solve, with the precision of `ventorum.gpu.get_precision()` (default float32, also on the CPU). The CPU kernels evaluate the O(n^2) partials in float64 arithmetic, but from float32 inputs, and the adjoint solve and the O(n) parts use float32: the gradients have float32 accuracy (relative floor 1e-3), as on the GPU. The central differences use the production solve itself.

Output structure. The layer-2 `LayerContribution` has `layer="input"`, `half_width = k u_c`, a method that names the GUM law and the gradient method, and an empty `values` field. `ErrorBar.coverage` stays None (the bar is not calibrated); a note states that `k = 2` assumes a normal distribution of the output. Each bar also gives the share of each input in `u_c^2` (they sum to 1 when `u_c > 0`; with correlations a share can be negative), so the user sees which input dominates. The layer-2 result has status `"input_only"`. `ventorum.core.error_bars.combine_error_bars` combines a layer-1 result and a layer-2 result of the same case into one `ErrorBarResult` with status `"numerical_and_input"`: the half-width is `sqrt(h_num^2 + h_input^2)` and the interval is centred on the fine-level value of layer 1. A bar whose layer 1 has no interval keeps no interval, and a note says why.

Limits. The bar is first order: it is exact only for small uncertainties of a near-linear response. The coverage factor is not calibrated. Geometry (node) uncertainty is not covered.

Refusals. The positive-semidefinite check uses the dimensionless correlation matrix of inputs with
positive standard uncertainty. Thus an unrelated uncertainty with different units cannot hide an
invalid correlation block. A propagated variance that is negative beyond round-off raises `ValueError`.
The base production solve and every central-difference perturbation must converge. A failed solve
raises `ValueError`; it cannot authorize the finite-difference fallback.

Combination checks the flight condition and the geometry, as well as the axes and solver. The two layers may use different meshes.
Each layer keeps an internal snapshot made with the existing exact surface and mesh cache fingerprints.
The geometry snapshot includes the resolved reference values and moment reference point. It excludes the surface panel counts and spacing overrides. The mesh
snapshot keeps the complete surface fingerprint and the resolved chordwise count. A case mismatch raises `ValueError` and names the differing
part. Missing case metadata is also refused. These internal snapshots do not change the JSON payload.

The later layers are planned:

3. **Model-form uncertainty.** The difference between the model and reality, from validation comparisons that include the uncertainty of the experiment, with the method of ASME V&V 20 (2009) and Oberkampf and Roy (2010). Only graded reference data are used.
4. **Statistical coverage.** A stated probability of coverage, only where enough good reference cases exist. The calibration method is not chosen yet.

Until these layers exist, a result has only the trust score of this chapter plus layers 1 and 2.

## Implementation

- `ventorum.core.trust`: `evaluate_aerodynamic_trust`, `predicted_error`, `lifting_line_error`, `vlm_error_terms`, `panel3d_error_terms`, `error_score`, `error_band`, `lattice_error_inputs`, `polar_limits`, `polar_stats`, `isa_speed_of_sound`, `spanwise_stats_batch`, `lattice_spanwise_stats`.
- `ventorum.core.datatypes.TrustScore`.
- `ventorum.geometry.mesh_convergence`: the GCI.
- `ventorum.core.error_bars`: layer 1 (numerical error bars from three mesh levels) and the combination.
- `ventorum.core.input_uncertainty`: layer 2 (input uncertainty by linear propagation).

## Verification

The rules are tested in the test suite (for example the penalties at the limits of the polars and of the flow envelope). `tests/test_trust_error_model.py` checks the three formulas against hand-computed values, the score function, the continuity of the score, that every cap still lowers the rating, and that the GPU and the CPU paths give the same rating. The error model is calibrated against converged inviscid solutions; the score is not validated against experiments.

## References

- A. Goodman and J. D. Brewer, [Investigation at low speeds of the effect of aspect ratio and sweep on static and yawing stability derivatives of untapered wings](https://ntrs.nasa.gov/citations/19930082295), NACA TN 1669, 1948.
- H. Shah et al., [Aerodynamic performance evaluation of a small UAS using multi-fidelity numerical analyses](https://doi.org/10.2514/6.2025-0024), 2025.
- J. A. W. Poland et al., [Wind tunnel load measurements of a leading-edge inflatable kite rigid-scale model](https://wes.copernicus.org/articles/11/911/2026/), *Wind Energy Science* 11, 2026.
- A. C. DeVoria and K. Mohseni, [A vortex model for forces and moments on low-aspect-ratio wings in side-slip with experimental validation](https://doi.org/10.1098/rspa.2016.0760), *Proceedings of the Royal Society A* 473, 2017.
- L. W. Sigurdson, [The Structure and Control of a Turbulent Reattaching Flow](https://doi.org/10.7907/prfm-x404), PhD thesis, California Institute of Technology, 1986.

- JCGM 100:2008 (GUM), *Evaluation of measurement data: Guide to the expression of uncertainty in measurement*, Joint Committee for Guides in Metrology, 2008.
- W. L. Oberkampf and C. J. Roy, *Verification and Validation in Scientific Computing*, Cambridge University Press, 2010.
- ASME V&V 20-2009, *Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*, American Society of Mechanical Engineers, 2009.
- P. J. Roache, *Verification and Validation in Computational Science and Engineering*, Hermosa Publishers, 1998.
- I. B. Celik, U. Ghia, P. J. Roache, C. J. Freitas, H. Coleman and P. E. Raad, "Procedure for estimation and reporting of uncertainty due to discretization in CFD applications", *Journal of Fluids Engineering* 130(7), 078001, 2008.
- E. C. Polhamus, "A concept of the vortex lift of sharp-edge delta wings based on a leading-edge-suction analogy", NASA TN D-3767, 1966.
- J. E. Lamar, "Extension of leading-edge-suction analogy to wings with separated flow around the side edges at subsonic speeds", NASA TR R-428, 1974.
