# Numerical lifting line

## Model

The numerical lifting lines (`solver_type="linear"` and `"nonlinear"`) couple
the strips of a wing as in the method of W. F. Phillips and D. O. Snyder
(2000). Each strip carries one [horseshoe](vortex_kernels.md) with its bound
vortex on the quarter chord. Both solvers take the section lift at the local
speed and angle in the section plane. The nonlinear solver reads a polar there
and solves the equations with Newton's method. The linear solver uses a linear
section lift curve and small angles, so its equation is linear. By default
(`section_point="weissinger"`), every surface uses
the section points of J. Weissinger (1947) and the velocity correction of
O. Cayon, M. Gaunaa and R. Schmehl (2023). The option
`section_point="quarter_chord"` keeps the classical points on the bound
vortex: on straight surfaces this is the Lanchester–Prandtl lifting-line
theory. The option `section_point="auto"` uses Weissinger points only on
surfaces above the sweep threshold. See
[Choose the section point](../user/solvers.md#choose-the-section-point).

## Equations

Strip $i$ has the bound-vortex vector $\mathbf{dl}_i$ [m], the chord $c_i$ [m], the unit normal $\hat{\mathbf n}_i$ and the unit chord direction $\hat{\mathbf a}_i$. Let $\mathbf v_{ij}$ [1/m] be the section influence defined below, per unit circulation of strip $j$. The local velocity [m/s] is

```{math}
\mathbf W_i = V_\infty \hat{\mathbf u} + \sum_j \mathbf v_{ij}\, \Gamma_j .
```

### Section relation

The section plane of a strip contains its chord direction and its normal. In this plane the strip is a two-dimensional airfoil in a stream of speed $W_{s,i}$ [m/s] at the angle $\alpha_i$ [rad]. The Kutta-Joukowski law gives the lift per unit span as $\rho\,W_{s,i}\,\Gamma_i$. The polar gives it as $\tfrac12 \rho\,W_{s,i}^2\,c_i\,C_l(\alpha_i)$. Both must have the same speed. The residual of strip $i$ [m^2/s] is thus

```{math}
:label: eq-llt-nonlinear
R_i = 2\,\Gamma_i - c_i\, W_{s,i}\, C_l(\alpha_i) = 0 ,
```

with

```{math}
:label: eq-llt-section
W_{s,i}^2 = (\mathbf W_i\cdot\hat{\mathbf n}_i)^2 + (\mathbf W_i\cdot\mathbf a_{s,i})^2 ,\qquad
\alpha_i = \operatorname{atan2}(\mathbf W_i\cdot\hat{\mathbf n}_i,\ \mathbf W_i\cdot\mathbf a_{s,i}) ,
```

```{math}
:label: eq-llt-axis
\mathbf a_{s,i} = \hat{\mathbf a}_i - \hat{\mathbf e}_i\,
\frac{\mathbf{dl}_i\cdot\hat{\mathbf a}_i}{\mathbf{dl}_i\cdot\hat{\mathbf e}_i} ,\qquad
\hat{\mathbf e}_i = \hat{\mathbf n}_i\times\hat{\mathbf a}_i .
```

Equation {eq}`eq-llt-nonlinear` is the relation of [M. Drela (2006, equation 16)](https://web.mit.edu/drela/Public/web/qprop/qprop_theory.pdf) for the section of a propeller blade. [A. van Garrel (2003, section 2.1.5)](https://publications.tno.nl/publication/34628334/xt4R73/c03079.pdf) also reads the polar of a strip at the local speed and angle in its section plane.

The axis $\mathbf a_{s,i}$ lies in the plane of the strip. It is normal to the bound vortex, and its length is $1/\cos\Lambda_i$, with the sweep $\Lambda_i$ of the bound vortex. Without sweep it is the chord direction. The axis is necessary on a swept strip when the flow has a component along the span. On an infinite swept wing, the flow along the bound vortex makes no lift (the independence principle). The polar of a streamwise section belongs to the flow without sideslip. In that flow, the speed normal to the bound vortex is $\cos\Lambda$ times the chordwise speed. The polar therefore needs the speed normal to the bound vortex, divided by $\cos\Lambda$, in each flow. This is $\mathbf W\cdot\mathbf a_s$. For a level wing with the sideslip angle $\beta$ and a small angle of attack, it is $V_\infty\cos(\Lambda\mp\beta)/\cos\Lambda$ on the two halves. [T. A. Toll and M. J. Queijo (1948, page 12)](https://ntrs.nasa.gov/citations/19930082233) use the same factor for the speed normal to the quarter-chord line of a swept wing in sideslip.

For a thin section, $C_l = 2\pi\sin(\alpha-\alpha_{L0})$. The relation is then linear in the circulation:

```{math}
:label: eq-llt-thin
\Gamma_i = \pi\, c_i\, \mathbf W_i\cdot\left(\hat{\mathbf n}_i\cos\alpha_{L0} - \mathbf a_{s,i}\sin\alpha_{L0}\right).
```

Without camber, this is the condition of no flow through the strip at the three-quarter chord, as in the [vortex lattice](vortex_lattice.md).

Phillips and Snyder use the free-stream speed in the section lift and the local speed in the vortex force. In their linear equation, the two sides have the free-stream speed. The circulation of both forms has an error where the local speed in the section plane differs from the free-stream speed: in sideslip, and near the ground, where the images lower the speed.

### Linear system

For a linear section, $C_l = a_0(\alpha - \alpha_{L0})$. At small angles, $W_{s,i}\,\alpha_i \approx \mathbf W_i\cdot\hat{\mathbf n}_i$ and $W_{s,i} \approx \mathbf W_i\cdot\mathbf a_{s,i}$. Equation {eq}`eq-llt-nonlinear` is then linear in the circulation:

```{math}
:label: eq-llt-linear-section
\frac{2\,\Gamma_i}{a_{0,i}\, c_i} = \mathbf W_i\cdot\mathbf z_i ,\qquad
\mathbf z_i = \hat{\mathbf n}_i - \alpha_{L0,i}\,\mathbf a_{s,i} .
```

The vector $\mathbf z_i$ is normal to the zero-lift line of the strip at small angles. With the sum of the influences for $\mathbf W_i$, the system is

```{math}
:label: eq-llt-linear
\frac{2}{a_{0,i}\, c_i}\,\Gamma_i - \sum_j (\mathbf v_{ij}\cdot\mathbf z_i)\,\Gamma_j
= V_\infty\, \hat{\mathbf u}\cdot\mathbf z_i .
```

The local speed is on both sides, as in the nonlinear solver. A lower speed along the chord thus also lowers the lift of the camber. A level strip without induced velocity has no lift at $\tan\alpha = \alpha_{L0}$. For a linear section, the two solvers have the same equation at small angles (see [Checks of the section relation](#checks-of-the-section-relation)).

The linear solver solves equation {eq}`eq-llt-linear` with one dense LU factorisation.

With `SolverSettings.report_condition = True` (default False), the CPU solve uses the LU factorisation of `scipy.linalg.lu_factor` and estimates the 1-norm condition number $\kappa_1(A) = \|A\|_1 \|A^{-1}\|_1$ with the LAPACK routine `xGECON` (`ventorum.solvers.core.lu_solve_with_condition`). The routine uses the estimate of W. W. Hager (1984) as refined by N. J. Higham (1988): a lower bound of $\kappa_1$, normally within a factor of 3 of it. It costs a few solves with the LU factors, $O(n^2)$ against $O(n^3)$ for the factorisation. The estimate is in `SolveInfo.condition_number` and `result.details["condition_number"]`. The GPU pipelines do not give it. Thus the automatic device keeps a solve that asks for the estimate on the CPU; with the device "gpu" the value is None and a note says so. With the default the solve is `numpy.linalg.solve` and the results do not change. With the estimate, a value above $10^{10}$ (`ventorum.core.trust.CONDITION_NUMBER_WARNING`), or a value that is not finite, gives a trust warning (no penalty). The reason: the relative error of the solution of a backward-stable solve is bounded by about $\kappa u$, with $u = 1.1 \times 10^{-16}$ the unit round-off of float64 (N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, chapter 7). At $\kappa = 10^{10}$ the bound is $10^{-6}$: about 10 of the 16 significant float64 digits of the circulation can be lost, and about 6 remain.

### Section angle

The linear solver gives the circulation. The profile drag, the section moment, the stall warning and the hinge moment of a control in section mode also need the section angle. Equation {eq}`eq-llt-nonlinear` with the linear section gives the angle that belongs to the circulation:

```{math}
:label: eq-llt-section-angle
\alpha_i = \alpha_{L0,i} + \frac{2\,\Gamma_i}{a_{0,i}\, c_i\, |\mathbf U_{s,i}|} ,\qquad
\mathbf U_{s,i} = \mathbf U_i - \frac{\mathbf U_i\cdot\hat{\mathbf e}_i}{\mathbf{dl}_i\cdot\hat{\mathbf e}_i}\,\mathbf{dl}_i .
```

$\mathbf U_i$ [m/s] is the onset of the strip at its quarter chord: the free stream, the velocity of the body rates and the wash of a body. $\mathbf U_{s,i}$ is its part in the section plane. The remaining part is along the bound vortex and makes no lift. Thus $\mathbf U_{s,i}\cdot\hat{\mathbf n}_i = \mathbf U_i\cdot\hat{\mathbf n}_i$ and $\mathbf U_{s,i}\cdot\hat{\mathbf a}_i = \mathbf U_i\cdot\mathbf a_{s,i}$, as in equation {eq}`eq-llt-section`. The code is `ventorum.aero.section_speed.section_onset`.

The free-stream speed does not belong in this equation. In sideslip, the flow in the section plane is slower than the free stream on one half of a swept wing, and faster on the other half. With the free-stream speed, the angle of the slow half is too small, and the stall warning comes too late.

Equation {eq}`eq-llt-nonlinear` has the local speed $W_{s,i}$, which is the onset plus the induced velocity. The angle above $\alpha_{L0}$ is of first order in the circulation, and the linear solver keeps only the terms of this order. The speed in the equation is therefore the speed without circulation. The effect of the induced velocity on this speed depends on its direction:

- On a flat wing in free air, the induced velocity is nearly normal to the onset. The change of the speed is a product of two small angles.
- A vortex above or below the strip gives a velocity along its chord. Near the ground, the image of the bound vortex lowers the speed by about $\Gamma/(4\pi h)$ at the height $h$ [m]. This is the part $C_l c/(8\pi h)$ of the speed. The linear solver does not have this part in the section angle, so the angle is a little too small near the ground. Use the nonlinear solver for the stall there.
- A section polar of the ground height has its lift coefficient on the onset speed, and it holds the velocity of the image. The viscous coupling with such a polar thus needs the onset speed. For the same reason, $a_0$ and $\alpha_{L0}$ in this equation are those of the polar with its image, also in the linear solver.

Body rates change the onset along the span, and this change is in $\mathbf U_i$. The point on the chord is not important: the velocity of the rotation has the same component along the chord at each point of the chord line.

The strip lift coefficient of the result (`Cl`) stays on the speed of the whole onset. The section angle is thus not $\alpha_{L0} + C_l/a_0$ when the onset has a part along the bound vortex. This occurs in sideslip, with a yaw rate, on a strip with dihedral, and on a swept strip with incidence or twist. On a strip without this part, the two speeds are equal. The [viscous coupling](viscous_alpha_correction.md#section-plane-of-a-strip) of the linear solver uses the same onset.

The table compares the linear solver and its viscous coupling with the nonlinear solver.

:::{include} ../_measured.inc
:start-after: <!-- lifting-line-section-angle:start -->
:end-before: <!-- lifting-line-section-angle:end -->
:::

### Newton's method

The nonlinear solver starts from the solution of the linear system {eq}`eq-llt-linear`, or from a given start value (for example the previous angle of a sweep). For a tabulated airfoil, $a_0$ and $\alpha_{L0}$ are those of its linear fit.

Newton's method then solves equation {eq}`eq-llt-nonlinear`. The Jacobian is exact. The derivatives of the local speed and of the local angle act on one vector $\mathbf t_i$ [m] per strip:

```{math}
\frac{\partial R_i}{\partial \Gamma_j} = 2\,\delta_{ij} - \mathbf v_{ij}\cdot\mathbf t_i ,\qquad
\mathbf t_i = \frac{c_i}{W_{s,i}}\left[
\left(C_l\,W_{n,i} + C_l'\,W_{a,i}\right)\hat{\mathbf n}_i
+ \left(C_l\,W_{a,i} - C_l'\,W_{n,i}\right)\mathbf a_{s,i}\right],
```

with $W_{n,i} = \mathbf W_i\cdot\hat{\mathbf n}_i$, $W_{a,i} = \mathbf W_i\cdot\mathbf a_{s,i}$, and $C_l$ and $C_l' = dC_l/d\alpha$ at $\alpha_i$. For the thin section of equation {eq}`eq-llt-thin`, one step gives the solution.

The step is globalised as follows:

1. A backtracking line search on the merit function $f = \tfrac12 \sum_i (R_i / (V_\infty c_i))^2$ halves the step until $f$ falls by a sufficient amount (a sufficient-decrease test of Armijo type; J. Nocedal and S. J. Wright 2006, chapter 3).
2. If no Newton step is accepted (past the maximum lift the section slope is negative and the Newton direction can fail), a damped fixed-point step towards $\Gamma_i = \tfrac12 c_i W_{s,i} C_l(\alpha_i)$ is tried, with the largest step fraction (from one half down) that lowers $f$.
3. If the solve does not converge, the solver starts again from scaled solutions of equation {eq}`eq-llt-linear` and keeps the result with the smallest residual.
4. If no start converges, a last solve follows. The last solve also has strip steps. When no step lowers $f$, the strip with the largest residual takes the solution of its own equation, with a constant circulation of the other strips. This is one step of the nonlinear Gauss-Seidel method ([J. M. Ortega and W. C. Rheinboldt 1966, section 7](https://ntrs.nasa.gov/citations/19660026788)). Newton's method then goes on. Without this step, one strip at the maximum of its lift curve can stop the iteration at a local minimum of $f$.

At a round wing tip, some strips take the chordwise speed of the free stream from the first solve on (see [Round wing tips](#round-wing-tips)). The solves with these strips take the same steps.

In a sweep, a case without these strips does not start from a state that has them. It starts as after a case without convergence. A case with these strips starts from such a state.

A state that continues from the case before can keep a false section angle at a tip strip, which a solve of the case alone does not reach. When only strips at the ends of the surfaces are past their stall in such a state, the solver also solves the case alone, from the linear solution (with the seed of a seeded sweep). It takes that state when it converges and no strip is past its stall. A strip is at an end when the strips between it and the nearer end of its surface have at most 5 % of the area of the surface. This applies to every case of a sweep, also to cases without the strips above. A stall of the wing that reaches farther from the ends keeps the state of the case before, so a hysteresis sweep keeps its stalled branches.

The solve converges when $\max_i |R_i| / (V_\infty c_i)$, the largest error in the section lift coefficient, is below `SolverSettings.tolerance`. A solve that does not converge gives a warning, `converged=False`, and a trust penalty.

### Round wing tips

On a wing with round or elliptic tips, equation {eq}`eq-llt-nonlinear` can have no solution, also in attached flow. The cause is the outer trailing leg of the last strip. The chord falls to a small value at the tip, so this leg can leave the wing upstream of the [section point](#section-points-and-swept-lines) $P_i$ of its own strip. The leg then goes along the free stream and passes over $P_i$ at a distance smaller than the strip width. It gives a spanwise velocity of the order of $V_\infty$ at $P_i$. The bound vortex has a large sweep there, and the axis $\mathbf a_{s,i}$ turns the spanwise velocity into a chordwise velocity against the free stream. This velocity increases with the lift. Above a limit of the lift, the chordwise speed $\mathbf W_i\cdot\mathbf a_{s,i}$ is negative at the circulation that gives a small normal speed. The section angle is then near 180 deg. A linear section has a very large lift at this angle, and no circulation satisfies the equation. The linear solver has only the normal speed when the section has no camber, so it has no such limit. With a wake along the body axis, the leg stays in the plane of a flat wing and gives no spanwise velocity.

Below this limit, Newton's method can converge to a false solution in place of the right one. The last strip then has a very large section angle, up to near 180 deg, far from that of the linear solver. A section table that includes the stall gives such a false solution more often.

The chordwise speed at $P_i$ has no meaning in this case. It is the velocity at one point near one concentrated vortex. On the wings of the table, the chordwise speed at the bound vortex of the same strip, upstream of the leg, is almost that of the free stream. On other wings it can be much higher, for example with dihedral, in sideslip or with a very low aspect ratio. With the speed at the bound vortex in place of the speed of the free stream, the total loads change very little. The solver thus uses the chordwise speed of the free stream $\mathbf U_i$ on such a strip, from the first solve on. In this section, the free stream of a strip also has the velocity of the body rates and the wash of a body (see [Section angle](#section-angle)).

```{math}
:label: eq-llt-onset-speed
\mathbf W_i\cdot\mathbf a_{s,i}\ \rightarrow\ \mathbf U_i\cdot\hat{\mathbf a}_i .
```

The normal speed keeps the induced velocity. The speed of the free stream is the leading term of the chordwise speed, and the linear solver uses it for the [section angle](#section-angle). It is positive and does not change with the circulation. The section angle thus stays between -90 and 90 deg and has no jump. When the vortices of a strip give a downwash at the strip itself, its equation then has a solution. The rule applies to the strips where the induced velocity takes more than one half of $\mathbf U_i\cdot\mathbf a_{s,i}$, and to the strips where the free stream crosses the bound vortex from behind ($\mathbf U_i\cdot\mathbf a_{s,i} \le 0$, sideslip on a strip with a large sweep). The solution of equation {eq}`eq-llt-linear` gives these strips, so the first set depends on the geometry and the onset only; a converged state can add strips (see below). All other strips keep equation {eq}`eq-llt-section`. The limit of one half is a code setting.

The solves with these strips start from the linear solution with the same chordwise speed on them, or in a sweep from the case before. Without camber, this start is the solution of the linear solver. With an asymmetric seed, the starts have the seed. If a solve does not converge, the solver starts again from scaled values of the start, and then the last solve follows, in which the last state can add strips. A converged state is tested again. Strips that meet the rule there join the others, and the solve runs again from this state, at most three times. The solver keeps the converged state before when a new solve does not converge or when the strips have too much area (see below). When the linear solution gives no strip, a converged state of the full relation is tested in the same way.

When a strip without the rule is past the stall of its polar in the state of the rule, the solver solves with the full relation on all strips, as on a wing without the rule, and a note says so. A strip is past its stall when its section angle is beyond that of the largest or the smallest lift of its table. A linear section has no stall. If the solves with the full relation do not converge, the state of the rule stays. This gate keeps the results of earlier versions past the stall. It does not choose a better solution. Past the stall the equations can have more than one solution, and the solution of the full relation often has a larger section angle at a tip strip than that of the rule. The gate also acts in attached flow when only a strip next to a tip is past its stall. Past the stall, a sweep on the GPU can end on another solution than on the CPU, mainly in float32.

A state with strips of the rule, or of the last solve, that is far from the linear solver is not a solution. The distance is the largest difference between the circulation of a strip and that of equation {eq}`eq-llt-linear`, divided by the largest circulation of equation {eq}`eq-llt-linear`. This divisor is at least the circulation of a section lift coefficient of 0.1 on the largest chord at the free-stream speed. Above a distance of 1.5, the solver reports `converged=False` with a note, and the rating is UNRELIABLE. Past the stall, the strips of a right state have between no lift and about the lift of the linear solver, so the distance stays about one or less. The limit of 1.5 and the value of 0.1 are code settings.

A note and `details["onset_speed_strips"]` give the strips of the rule. An empty array shows that the result is from the last solve and that all strips have the full relation. When the strips of the rule have more than 5 % of the area of one surface, no strip takes the rule. A second note marks a state of the last solve that needed strip steps or that has no marked strip, because the solution may not be unique. A state of the last solve without a mark and without a strip step comes from the solution of the case before it in a sweep.

A state can still have a large section angle at a tip strip. The rule does not act on a strip whose chordwise speed is between one half of that of the free stream and the whole of it. Its section angle can then be larger than that of the linear solver by up to about two times. Near the stall of a table, such a strip can converge to a large section angle. A tip strip of a lifting line can also carry much more lift than the same strip of the [vortex lattice](vortex_lattice.md), and more than its section can give. The stall rule of the [trust rating](trust_score.md) then usually gives UNRELIABLE, and the result warns about sections past the stall. Compare such a result with the linear lifting line (`solver="linear"`) or with the vortex lattice (`solver="vlm"`).

In sideslip, a trailing leg can pass beside the section point of a tip strip and give a large normal speed there. The rule changes only the chordwise speed, so it does not remove this false state: a strip can then have a very large section angle, also with the rule. The linear lifting line has the same limit and can be almost singular on round tips in sideslip. Use the vortex lattice there.

:::{include} ../_measured.inc
:start-after: <!-- lifting-line-round-tips:start -->
:end-before: <!-- lifting-line-round-tips:end -->
:::

### Multiple solutions, hysteresis and asymmetric seeds

Past the maximum lift equation {eq}`eq-llt-nonlinear` can have more than one solution. Numerical lifting-line methods that couple a non-monotonic section curve directly to the lifting-line equation have a non-unique circulation when the local lift-curve slope is negative, and the solution depends on the initial condition (L. Avoni et al. 2026). A stalled wing can also show asymmetric flow on a symmetric geometry (M. Sereez, N. Abramov and M. Goman 2024). The start state selects the solution that Newton's method reaches. Two options make the choice explicit. Both are off by default, so the default results do not change.

**Hysteresis sweep.** `NonlinearLLTSolver.solve_sweep(..., hysteresis=True)` and `analyze_sweep(..., hysteresis=True)` solve the angle list twice and return the up branch as a list in the input order. `solve_hysteresis` is a private implementation and there is no public sweep type. The up branch goes from the lowest angle upward. Out of ground effect with a zero seed it is the usual batch sweep. In ground effect, or with a non-zero seed, it is a case-by-case continuation pass through `solve_lattice`. The down branch goes from the highest angle downward. The top case starts from the converged circulation at the top of the up branch; when the top angle did not converge, the down branch starts from the highest converged lower angle. Each case runs on the selected device, with `gamma0` set to the circulation of the case before it. A seeded pass applies the seed to every case except the exact top start of the down branch (when the top converged), and it keeps the symmetry fold off for every case.

Each result has the same `details["hysteresis"]` entry in the lifting line, V1 and 2D solvers: `branch` (`"up"` or `"down"`), `other` (the $C_L$, $C_{D_i}$ or $C_d$, $C_m$, convergence and angle [deg] of the other branch), `difference` (signed other minus this branch), `differ` (both branches converged and $|\Delta C_L|$ above `tolerance`), `tolerance`, `range_deg` (lowest and highest differing angle [deg], or None), `differing_deg` (the list of differing angles [deg]), `start` (`"top"` when the down branch started from the converged top angle, else `"cold"`), and `other_result` (the full result of the other branch). For the lifting line the tolerance is $\max(10^{-3}, 1000 \cdot \text{SolverSettings.tolerance})$. A loop shows that the model equations have more than one root, so the solution depends on the initial condition (L. Avoni et al. 2026, section 3.2); it is not a prediction of physical hysteresis. The angles in the entries are rounded to 12 decimal places to remove radian conversion noise.

The trust rule of a differing pair does not depend on the detector that found the second root. The lifting line applies the graded two-solution rule: UNRELIABLE when a spread of CL, CDi or Cm is above 1 % of the value or its absolute floor (0.01, 1e-4 and 2e-3), else the rating drops one band with the spread as an uncertainty. Both branches get the rating, and the note goes into `totals.trust.warnings` and `details["notes"]`. The 2D solve uses the same rule and merges with an existing two-solution pair. V1 applies the `post_stall_branch` cap on both branches and records the down root in `details["branches"]`. A new root adds one record and the branch count note gives the full count.

**Asymmetric seed.** The symmetric solve folds the left half onto the right half, so its state cannot be asymmetric. `SolverSettings.asymmetric_seed` (float, default 0, range [0, 1)) multiplies the nonlinear lifting-line start circulation by $1 + s\,\operatorname{sign}(y)$, with $s$ the seed and $\operatorname{sign}(y)=+1$ at $y \ge 0$, $-1$ at $y < 0$ (the control-point $y$ [m]). For the V1 lattice coupling it is an absolute antisymmetric offset of the start correction in degrees: $\delta_i \leftarrow \delta_i + s\,\operatorname{sign}(y_i)$. A non-zero seed turns the fold off and solves on every panel. The seed is a start state, not a physical asymmetry: a small seed can still converge to the symmetric solution, and a large enough seed can reach an asymmetric root when it exists. L. Avoni et al. (2026, section 3.2) describe such non-physical asymmetric spanwise distributions as a non-uniqueness of the lifting-line equations; an asymmetric root shows that the model has more than one root and is not a prediction of one-sided physical stall. A seed selects a root; it cannot prove that no asymmetric root exists. A single solve (`analyze`) and `solve_batch` read the seed from the settings, and `validate_solver_settings` raises ValueError for a non-zero seed with a solver without support. Both options cost work only when used. Each case of a seeded pass is solved on the selected device through `solve_lattice`, with the start circulation built on the host and passed as `gamma0`. Each result of a seeded pass reports `details["asymmetry"]` = $\max|G - G_{\mathrm{mirror}}| / \max|G|$ and a note that states this limit of the seed.

An asymmetric root found by a seed on a symmetric case is the same evidence as a hysteresis pair when the symmetric root of the same condition also converges. When a seeded result converged, its asymmetry measure is above the stated limit $10^{-3}$ and the unseeded (symmetric) root of the same condition also converges, the lifting line applies the graded two-solution rule to the two roots: UNRELIABLE when a spread of $C_L$, $C_{D_i}$ or $C_m$ is above $\max(1\,\% \cdot |\text{value}|, \text{absolute floor})$, else one band lower with the spread as an uncertainty. The limit $10^{-3}$ sits in a gap. A seeded start that decays to the symmetric root has an asymmetry below $10^{-6}$. The asymmetric roots of a wing with a lift fold (16 panels, 10 to 19 deg, seeds 0.1 and 0.5) have an asymmetry above 0.2. `tests/test_steady_hysteresis.py` checks both values. The solver solves the unseeded start once for each condition when it is needed and reuses it for the other branch of a seeded sweep. The asymmetric result gets the pair record in `details["two_solutions"]` and one consolidated note in `details["notes"]` and `totals.trust.warnings`. One record and one note stay per root, also when a hysteresis pair already exists for the same result: the record keeps the worst rating, spread and limits, and the note joins the two detectors.

### Section points and swept lines

Let $Q_i$ [m] be the point on the quarter-chord vortex at the mid parameter
of the spanwise spacing. With `section_point="quarter_chord"` the section influence is the
horseshoe velocity per unit circulation at $Q_i$. The strip's own straight
bound segment induces zero velocity there.

Each row uses the same physical horseshoes. On a swept
wing the trailing legs can leave the bound vortex at an oblique angle. At a
break in the quarter-chord line the tangent changes abruptly. Near these
points, the induced velocity on the line can depend on the strip width.
Newton iteration reduces the residual on one mesh. It cannot remove this
dependence.

[J. T. Reid (2020)](https://digitalcommons.usu.edu/etd/7842/) and
J. T. Reid and D. F. Hunsaker
([2020](https://doi.org/10.2514/6.2020-1287), [2021](https://doi.org/10.2514/1.C035994))
give two local conditions for mesh convergence. The effective line has
zero curvature at the control point. The first part of each trailing leg
leaves the effective line at a right angle.

C. D. Goates and D. F. Hunsaker
([2021, equation 7](https://doi.org/10.2514/6.2021-0118),
[2023](https://doi.org/10.2514/1.C036748)) construct a different line
for each receiving point $i$. Let $s$ be the span fraction, $\mathbf r(s)$
the line position [m] and $\sigma>0$ the blending parameter [-]. With
$\Delta s=s-s_i$ and $w=\exp[-\sigma (\Delta s)^2]$, their line is

```{math}
\widetilde{\mathbf r}_i(s)=(1-w)\mathbf r(s)
  +w\left[\mathbf r(s_i)+\mathbf r'(s_i)\Delta s\right].
```

The tangent term dominates near $i$. Farther away the original geometry
dominates. This construction changes the influence of a source from one
row to the next. It also requires a consistent treatment of swept sections.

Ventorum takes a different published approach.
[J. Weissinger (1947, NACA TM 1120)](https://ntrs.nasa.gov/citations/20030064148)
imposes flow tangency at the three-quarter chord. To use a section polar
there, O. Cayon, M. Gaunaa and R. Schmehl
([2023, equation 3](https://doi.org/10.3390/en16073061)) subtract the
two-dimensional velocity of the section. The relative velocity [m/s] is

```{math}
\mathbf U_{\rm rel}=\mathbf U_\infty
  +\mathbf u_{\rm ind,3D}(3c/4)-\mathbf u_{\rm ind,2D}(3c/4).
```

Use the streamwise section of chord $c_i$ [m]. An infinite positive section
vortex gives downwash $-\Gamma_i/(\pi c_i)$ [m/s] at a distance $c_i/2$
aft. Let $\mathbf H_j(P)$ [1/m] denote the physical horseshoe influence
at $P$, including any mirror and ground images. For a corrected surface,

```{math}
P_i=Q_i+\tfrac12 c_i\hat{\mathbf a}_i,\qquad
\mathbf v_{ij}=\mathbf H_j(P_i)+
\delta_{ij}\frac{\hat{\mathbf n}_i}{\pi c_i}.
```

Apply the diagonal term once per physical section. This removes the
two-dimensional part already in the polar. For a flat wing in axial flow
with $a_0=2\pi$ per radian, it cancels the linear section diagonal.
The remaining equation is Weissinger tangency for zero camber. The
receiver stays a finite distance from the bound line as the mesh changes.
This choice needs no joint length or blend parameter.

On an infinite swept wing, the perpendicular distance from the receiver
to the vortex is $d=c\cos\Lambda/2$ [m]. The downwash magnitude is
$\Gamma/(2\pi d)$ [m/s]. Tangency at small incidence therefore gives
$dC_l/d\alpha=2\pi\cos\Lambda$ per radian for a section of slope
$2\pi$ per radian. The [vortex core](vortex_kernels.md) multiplies the
downwash by $d^2/(d^2+r_c^2)$. The long-wing test checks the middle of
each semi-span with the default core and in the zero-core limit.

Use this influence in the linear equation, the nonlinear residual and its
Jacobian. The method uses equation 3 of Cayon et al. for the section
velocity. Their iteration and their relation between the circulation and the
section lift are different. With body rates, use
the onset at $P_i$ in the section equation. The viscous correction still
uses the streamwise section. Its lift coefficient is
$2\Gamma_i/(|\mathbf U_{qc,i}| c_i)$, where $\mathbf U_{qc,i}$ [m/s]
is the onset at the quarter-chord midpoint. The same speed sets the
Reynolds number for the polar. The influence changes the response to
incidence, while the polar keeps its two-dimensional slope.

Recover the force direction at the bound vortex, as in section 2.2 of
Cayon et al. Evaluate $\mathbf H_j(Q_i)$ again. Use this induced velocity
with the local onset at $Q_i$ for the Kutta-Joukowski strip force [N] and
its moment [N m]. Read section drag and moment at the section angle.
Use the actual trailing edges and the solved circulations in the Trefftz
plane. A converged far-field drag does not establish convergence of
near-field drag or of lateral moments.

The nominal planform of
[D. Küchemann, J. Weber and G. G. Brebner, ARC R&M 2882, Part II](https://reports.aerade.cranfield.ac.uk/handle/1826.2/3441)
shows the effect. It is a public case: a flat wing of aspect ratio 3 with
45 deg of sweep and constant chord. The uncorrected line loses lift and
its induced drag factor $C_{D_i}/C_L^2$ increases with refinement.
`tests/test_swept_llt.py` reproduces that drift and checks the corrected
solution separately against the [vortex lattice](vortex_lattice.md).

## Section polars

A linear airfoil has the constants $a_0$, $\alpha_{L0}$, $C_{d0}$ and $C_{m0}$. A tabulated airfoil gives $C_l$, $C_d$ and (optionally) $C_m$ as functions of the angle of attack:

- The tables are interpolated with a shape-preserving piecewise cubic Hermite interpolant (`scipy.interpolate.PchipInterpolator`; F. N. Fritsch and R. E. Carlson 1980; F. N. Fritsch and J. Butland 1984), so that $dC_l/d\alpha$ is continuous for Newton's method.
- A lookup outside the table uses the end values ($dC_l/d\alpha = 0$). A linear lift fit continues outside the table. The trust score checks the effective angle against the table limits (see [Trust score](trust_score.md)).
- For the linear solvers (the linear lifting line, the vortex lattice and the classical lifting line), $a_0$ and $\alpha_{L0}$ come from a least-squares line through the table points near the zero-lift angle (`TabulatedAirfoil._compute_linear_fit`). In ground effect, the linear lifting line takes the image out of a ground polar first (see [Section polars of a ground height](#section-polars-of-a-ground-height)).
- A polar can come from a file (`ventorum.aero.polars.load_xfoil_polar`, `load_csv_polar`) or from a run of XFOIL as a separate program (`ventorum.aero.xfoil_runner.run_xfoil`; M. Drela 1989). Ventorum takes the polar as given; its accuracy is that of its source.
- Between two linear sections, the solver interpolates each coefficient linearly along the span. For two tables, it blends the values at all angles in the common range. It gives a warning if the ranges differ (`ventorum.aero.polars.blend_tabulated`). For a linear section next to a table, the solver first samples the linear model at the table angles. It then blends the two tables. The linear model gives the same values for the pressure lift and the circulation lift, so a blend keeps the circulation lift when both ends have it. The nonlinear lifting line uses the circulation lift and its slope when the polar has them, on the CPU and the GPU.

### Section polars of a ground height

A polar can come from a section above the ground (`PolarTable.at(..., h_over_c=...)` or
the 2D solver with a height). It then holds the 2D ground effect of the section. The
ground images of the wing hold the same effect. `TabulatedAirfoil.h_over_c` gives the
height $h_p$ of such a polar: the distance of its quarter chord from the ground, divided
by its chord. The normal velocity of the image is about proportional to $1/h_p^2$. A blend
of two polars therefore has the mean of $1/h_p^2$, and free air is an infinite height.

The 2D part of the ground images is the velocity of one image: that of the bound vortex of
the strip in the ground line of its section plane. Let $\hat{\mathbf g}$ be the ground
normal, $\hat{\mathbf g}_s$ its unit vector in the section plane, and $x_i$ [m] the
distance of the section point $P_i$ from the bound vortex ($c_i/2$ or zero). For a unit
circulation, the image gives at $P_i$ the velocity [1/m]

```{math}
:label: eq-llt-polar-image
\mathbf v_{{\rm img},i} = \frac{(\mathbf r_i\cdot\hat{\mathbf a}_i)\,\hat{\mathbf n}_i
 - (\mathbf r_i\cdot\hat{\mathbf n}_i)\,\hat{\mathbf a}_i}{2\pi\,|\mathbf r_i|^2} ,\qquad
\mathbf r_i = x_i\,\hat{\mathbf a}_i + 2\, h_p\, c_i\, \hat{\mathbf g}_s .
```

**Nonlinear solver.** The nonlinear solver removes it from the diagonal of the influence:
$\mathbf v_{ii} \rightarrow \mathbf v_{ii} - \mathbf v_{{\rm img},i}$. The polar then gives
the 2D ground effect, and the images of the wing give the rest. The
[viscous coupling](viscous_alpha_correction.md#section-of-the-lifting-line-in-ground-effect)
of the linear lifting line removes the same velocity along $\mathbf z_i$. The force of the strip keeps
the full velocity at the bound vortex. A strip steeper than 60 deg to the ground plane has
no such section, so it keeps its influence. The polar needs its circulation lift
(`Cl_circulation_data`): with the pressure lift alone, the circulation is too small near
the ground.

**Linear solver.** The linear solver needs a line, and a ground polar is not a line. The
image lowers the speed in the section plane in proportion to the lift. With the section
point at the three-quarter chord, equation {eq}`eq-llt-linear` for one strip and its image
gives the polar of a thin section ($a_0 = 2\pi$ per radian). For a small angle
$x=\alpha-\alpha_{L0}$ above the zero-lift line it is

```{math}
:label: eq-llt-ground-polar
C_{l,\Gamma}(x) \approx 2\pi\, x\left(1 + \frac{1}{16\,h_p^2} - \frac{x}{4\,h_p}\right).
```

The second term is the upwash of the image. The third term is the loss of speed. A line
through the points of the polar holds the image of a mean angle, and a strip has another
angle. The solver thus takes the image out of the polar before it fits the line. The
section of the polar turns about its quarter chord at the height $h_p$, and its onset is
parallel to the ground (the unit vector $\hat{\mathbf x}$). At the angle $\alpha_k$ it has the
circulation $\Gamma_k = \tfrac12 V c\, C_{l,\Gamma}(\alpha_k)$. Its local velocity at the
section point is

```{math}
:label: eq-llt-polar-local
\mathbf W_k = V\,\hat{\mathbf x} + \mathbf v_{\rm img}(h_p, \alpha_k)\,\Gamma_k .
```

The section relation {eq}`eq-llt-nonlinear` gives the lift coefficient
$2\,\Gamma_k/(c\,|\mathbf W_k|)$ on the local speed, at the local angle of equation
{eq}`eq-llt-section`. The least-squares line through these local points gives $a_0$ and
$\alpha_{L0}$ of the linear system. The points are those of the linear fit of the polar. For
a thin section they lie on the line of free air, at each height $h_p$. The strip keeps all
its ground images, so the images of the wing give the 2D ground effect. The rule does not
need a section above the ground, so it is also correct on a steep strip. It extends the rule
of Cayon et al. (2023) for free air: the two-dimensional velocity that the section data hold
must act once. The method of images gives the velocity (J. Katz and A. Plotkin, *Low-Speed
Aerodynamics*, 2nd ed., 2001). The calculation at each point of the polar is our own. The code
is `ventorum.aero.section_speed.line_without_image`.

**The height of the image.** Both solvers take the image at the height of the polar $h_p$, not
at the height of the strip. A very long, unswept wing at the height $H$ [chord] shows the
reason. Its strip has the slope $a(H)$ of a section with its image at this height (see
[Section of the lifting line in ground effect](viscous_alpha_correction.md#section-of-the-lifting-line-in-ground-effect)).
The polar has the slope $a(h_p)$. Without its image at $h_p$, the polar gives the slope of
free air, and the images of the wing then give $a(H)$ at each height. With an image at the
height of the strip, the wing would have the lift of the polar at each height. Its lift
would not change with the height. For a polar from `PolarTable.at` at the height of the strip,
$h_p=H$, and the two rules are the same.

**Section point at the quarter chord.** The argument above needs the section point at the
three-quarter chord. At the quarter chord, the image of the bound vortex of a strip gives a
loss of speed and no upwash. Both solvers then take only this loss out of the polar at $h_p$,
and the images of the wing give it at the height of each strip. The upwash of the 2D ground
effect stays that of the polar at $h_p$. A polar of another height than its strip thus keeps
the upwash of its own height. With this section point, give the lifting lines a polar of the
height of each strip.

**The circulation lift.** The relation has the circulation on both sides, and the image
velocity comes from the circulation. The lift of the force is lower, because the image
lowers the speed at the bound vortex. The solver calculates this loss in the force of the
strip. The linear solver therefore uses the circulation lift of a ground polar. Without
circulation lift, the image is not known. The polar then keeps its image and the line of its
`Cl`, the 2D ground effect counts twice, and the solver gives a note. When the circulation
lift does not rise with the angle of attack, for example with the wrong sign, its line has no
positive slope. The strips of this polar then carry no lift, and the solver gives a note.

**What stays at the height of the polar.** The effects of the thickness and the viscosity stay
those of $h_p$. The effect of the shape of the mean line stays there too, because one vortex
per strip does not have it. The linear solver gives a note when the height $h_p$ of a polar
and the height $h$ [chord] of its strip have $|1/h_p^2 - 1/h^2|$ above a limit: 0.15 with the
section point at the three-quarter chord and 0.06 at the quarter chord (code settings). The
2D ground effect is about proportional to $1/h^2$, so this difference is about proportional
to the error of the lift. The limits are for thin sections. A section with thickness can
change more below them: the last table of this part gives values for one thick section. One
vortex is not accurate for a section below one chord. Give the lifting lines a polar that was
made at one chord or higher.

The check uses ideal polars of thin sections. The polar of a flat plate has no viscous
effect and no thickness effect, so the lift increment must be that of the free-air polar.

:::{include} ../_measured.inc
:start-after: <!-- lifting-line-ground-polar:start -->
:end-before: <!-- lifting-line-ground-polar:end -->
:::

The vortex lattice uses only the lift slope and the zero-lift angle of a polar. It does not
remove the image, so it counts the 2D ground effect twice. In ground effect, the vortex
lattice and the nonlinear lifting line always give a note about such polars. The height of
a polar in a wing section does not follow the height of the strip. For polars at the height
of each strip, use the viscous coupling with a polar table that has a height axis. In free
air, all solvers without a viscous coupling read a ground polar as a polar of free air. The
lift then has the 2D ground effect of the polar. The viscous coupling takes it out (see
[One polar of a ground height](viscous_alpha_correction.md#section-relation-of-a-lattice-strip-and-the-effective-angle)).

## Assumptions

- One horseshoe per strip: no chordwise extent. Forces act on the bound vortex only. So the lifting line gives almost no rolling moment due to sideslip on a flat (planar, unswept) wing, where measurements show a stable rolling moment (Goodman and Brewer 1948); use the vortex lattice for lateral derivatives of planar wings.
- The section behaves as in two-dimensional flow at the local angle of attack and the local velocity (strip theory). The profile drag and the section moment use the polar at the local angle. The profile drag has the dynamic pressure of the local speed ([Speed of the profile drag](forces_and_moments.md#speed-of-the-profile-drag)). The section moment uses that of the onset (without the induced velocity) in the section plane, with a sweep factor, and is normal to the onset (see [Section couple of a strip](forces_and_moments.md#section-couple-of-a-strip)).
- Rigid, straight wake (see [Vortex filaments](vortex_kernels.md)); inviscid, incompressible flow.

## Envelope

- **Sweep.** The default `section_point="weissinger"` uses Weissinger points on every surface. The [automatic rule](../user/solvers.md#choose-the-section-point) selects Weissinger points on an entire surface when any quarter-chord segment exceeds `LLT_MESH_SWEEP_DEG` (1 deg) in either direction. This keeps one rule across a crank. A swept tail does not move the points of a straight wing. The discrete change of method can cause a step in the result. Set `section_point="weissinger"` or `"quarter_chord"` to keep the same rule on all surfaces when taking gradients. The [trust rating](trust_score.md) remains LOW or worse above 45 deg of main-surface segment sweep with Weissinger points and above 1 deg with quarter-chord points.
- **Kinks.** The lifting line is not verified at a winglet kink. A fold above `ventorum.core.trust.WINGLET_KINK_NOTE_DEG` inside a surface or at a joined edge (a winglet) gives a run-time warning without a penalty. The induced drag of the Trefftz plane converges to one value for all spacings. The near-field lift and lateral loads do not converge: each halving of the strip width adds about the same step (see [Loads at a fold](forces_and_moments.md#loads-at-a-fold)). A lifting line has one bound vortex per strip, so it cannot make this step smaller. Use the vortex lattice with several chordwise panels for winglets. Dihedral, a gull break and the folds of a tail do not limit the rating.
- **Root dihedral.** As for the vortex lattice (see [Vortex lattice](vortex_lattice.md), Envelope), the near-field CL of a flat wing with root dihedral increases by about the same step at each doubling of the spanwise panel count. The result gets a trust note without a penalty.
- **Ground effect.** One horseshoe per strip cannot follow the chordwise variation of the image flow. The lifting line is refused below `LLT_GE_MIN_H_OVER_C` (the smallest clearance divided by the largest physical chord) and gives a note below `LLT_GE_WARN_H_OVER_C` (see [Lift increment near the ground](#lift-increment-near-the-ground)).
- **Round tips.** On a round tip with a large lift, the strips at the tip can have the chordwise speed of the free stream (see [Round wing tips](#round-wing-tips)). Their load is less accurate. The table there gives their part of the area. A tip strip can still have a large section angle, mainly near the stall of a section table. The stall rule can then give the rating UNRELIABLE because of this strip alone. Compare the total loads with the linear lifting line or with the vortex lattice. In sideslip, a tip strip can also reach a false state from a large normal speed, which the linear lifting line has too; use the vortex lattice there.
- **Stall.** Past the maximum lift the solution of equation {eq}`eq-llt-nonlinear` need not be unique. The nonlinear solver reports `converged=False` when Newton's method does not reach the tolerance. Results past the stall of a polar get a trust penalty. The options of `solve_sweep(..., hysteresis=True)`, `analyze_sweep(..., hysteresis=True)` and `SolverSettings.asymmetric_seed` (see [Multiple solutions](#multiple-solutions-hysteresis-and-asymmetric-seeds)) report both branches of a sweep and start from an asymmetric state; the default path is unchanged.
- **Low aspect ratio.** Chordwise effects are not modelled; the trust score lowers the rating at low aspect ratio.
- **Tips with a finite chord.** Near a tip with a finite chord the load falls to zero over a region of about one chord, where strip theory does not hold. For a rectangular wing at equal $C_L$, the Fourier and linear lifting-line solvers gave more induced drag than the vortex lattice. The excess was 0.94 % at $A = 2$, 5.10 % at $A = 20$ and 5.30 % at $A = 30$. We computed $e$ at an angle of attack of 0.5 deg. We used 60 Fourier terms, 80 strips per semi-span for the linear lifting line and 80 by 16 panels per semi-span for the vortex lattice. At equal lift the ratio of the induced drags is $e_{\mathrm{VLM}}/e_{\mathrm{LL}}$. The elliptic wing has no tip chord and shows no such difference. A main surface with a tip chord above `ventorum.core.trust.FINITE_TIP_CHORD_RATIO` (0.1) times its largest chord gets a trust note (no penalty). Use the vortex lattice for the induced drag of wings with blunt tips.

### Lift increment near the ground

The script `validation/lifting_line_ground.py` compares the lift increment
$C_L(h) - C_L(\infty)$ of the lifting lines with the increment of the vortex
lattice at the same smallest clearance. A positive value means that the lifting
line gives the larger increment.

:::{include} ../_measured.inc
:start-after: <!-- lifting-line-ground:start -->
:end-before: <!-- lifting-line-ground:end -->
:::

For sections without camber, both solvers agree with the vortex lattice with the
section point at the three-quarter chord (the default). The verification case
[V7](../verification_report.md) also shows this for the linear solver. At the
quarter chord, the ground images give no upwash at the section point, and this
agreement does not hold.

The ground images decrease the streamwise speed at the bound vortex. The lattice
includes this decrease in the circulation and in the force. The section relation of
the lifting lines, equation {eq}`eq-llt-nonlinear`, includes it in the section lift,
also in the part of the camber.

With camber, both solvers agree with a lattice whose normal is turned by the
zero-lift angle. The difference from a lattice on the mean line of the section can be
larger than in the table. One vortex per strip puts the lift of the camber at the
quarter chord. A mean line in the lattice distributes this lift along the chord.

A lifting line keeps the section lift at the quarter chord. Near the ground the
lattice moves the lift aft. A lifting line does not model this shift, at any
height. For a flat, unswept wing alone, its height centre $x_h$ stays at the
quarter chord. The margin of the [Irodov criterion](ground_effect.md#irodov-criterion)
is thus usually not on the safe side. With 45 deg of sweep or more, it can also be
too small (see
[Lifting lines: the missing shift of the lift](ground_effect.md#lifting-lines-the-missing-shift-of-the-lift)).
The height derivative of $C_m$, $x_h$ and the Irodov margin of a lifting line
therefore have the rating UNRELIABLE. Use the vortex lattice for the pitching
moment and for $x_h$ near the ground.

## Implementation

- `ventorum.solvers.linear.LinearLLTSolver` and `ventorum.solvers.nonlinear.NonlinearLLTSolver` (both on `ventorum.solvers.lattice_base.LatticeSolver`).
- `ventorum.aero.section_speed`: the section relation of the two solvers. The solvers, the low-memory path, the viscous coupling and the gradients call these functions. The GPU kernels have the same equations.
- `ventorum.solvers.core`: `assemble_llt_linear`, `solve_llt_linear`, `solve_llt_linear_batch` (all angles of a sweep in one kernel call and one call of the dense solver), `solve_llt_nonlinear`.
- The lattice keeps `collocation="llt"`, one panel per strip and the physical point $Q_i$ in `lattice.cp`. The solver builds the section points separately. To assemble a matrix for a fixed rule, pass `LLTSettings` to `LinearLLTSolver.build` and pass its lattice to `assemble_llt_linear`. The generic `assemble_system_matrix` diagnostic uses the default section rule.
- For a slender body in ground effect, use `assemble_system_matrix` or the solver methods `solve`, `solve_lattice` and `solve_batch`. These calls apply the image wash for each case. Direct core assembly and `solve_circulation` on a lattice with bodies accept free air only.
- The GPU pipelines (`ventorum.gpu`) solve the same equations in float32 or float64.

## Verification

- [V1](../verification_report.md): elliptic wing, both solvers.
- [V2](../verification_report.md): rectangular and tapered wings against Glauert's solution.
- [V4 and V5](../verification_report.md) check sweep and taper with automatic section points. V4 also measures the step at the switch.
- `tests/test_analytical_verification.py` checks the infinite swept-wing lift slope with Weissinger points.
- `tests/test_swept_llt.py` compares $C_L$ and $C_{D_i}/C_L^2$ under spanwise refinement with the vortex lattice. The cases include the nominal swept planform of [D. Küchemann, J. Weber and G. G. Brebner, ARC R&M 2882, Part II](https://reports.aerade.cranfield.ac.uk/handle/1826.2/3441), a tapered wing in free air and ground effect, and a cranked wing. A separate test checks the straight elliptic wing.
- [V7](../verification_report.md): lift increment in ground effect against the vortex lattice. `tests/test_lifting_line_ground.py` checks the values of the ground effect note.
- `tests/test_nonlinear_round_tips.py` checks the convergence of the nonlinear solver on elliptic, round and pointed tips, in sideslip, near the ground, with body rates and with a polar that has a stall.
- `tests/test_linear_section_speed.py` checks the section angle of the linear solver and of its viscous coupling on the CPU and the GPU, and the profile drag with a relaxed wake.
- `validation/nonlinear_line_speed.py` checks the section relation of both solvers against exact and independent results (see [Checks of the section relation](#checks-of-the-section-relation)).

### Checks of the section relation

The middle of each half of a very long wing has the flow of an infinite swept wing.
Its circulation has a closed form. For a thin section it is equation
{eq}`eq-llt-thin` with the free stream in place of $\mathbf W_i$, times the cosine
of the sweep in the plane of the strip.

:::{include} ../_measured.inc
:start-after: <!-- lifting-line-long-wing:start -->
:end-before: <!-- lifting-line-long-wing:end -->
:::

Both solvers have the exact circulation within the error of the finite aspect ratio, also
in sideslip and with dihedral. For a linear section, the two solvers have the same lift at
small angles. The check `two_solvers` of the script compares them on eleven wings, with and
without sideslip and camber.

In free air without sideslip, the relation is not always nearer to the vortex lattice than
that of Phillips and Snyder. On a flat wing with little or no sweep, one vortex per chord
gives a small lift deficit. The error of the former relation of the nonlinear solver partly
hid it at a high angle of attack, so the lift of such a wing is now a little further from the
lattice. On a wing with a large sweep, the lift is nearer. The check `former` of the script
measures the change of the lift of both solvers.

## References

- W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic lifting-line theory", *Journal of Aircraft* 37(4), 2000, pp. 662-670.
- W. F. Phillips, *Mechanics of Flight*, Wiley, 2004, section 1.9.
- M. Drela, "QPROP Formulation", MIT Aeronautics and Astronautics, 2006, equation 16.
- A. van Garrel, "Development of a Wind Turbine Aerodynamics Simulation Module", ECN-C--03-079, Energy research Centre of the Netherlands, 2003, section 2.1.5.
- T. A. Toll and M. J. Queijo, "Approximate Relations and Charts for Low-Speed Stability Derivatives of Swept Wings", NACA TN 1581, 1948.
- A. Goodman and J. D. Brewer, "Investigation at low speeds of the effect of aspect ratio and sweep on static and yawing stability derivatives of untapered wings", NACA TN 1669, 1948.
- F. N. Fritsch and R. E. Carlson, "Monotone piecewise cubic interpolation", *SIAM Journal on Numerical Analysis* 17(2), 1980, pp. 238-246.
- F. N. Fritsch and J. Butland, "A method for constructing local monotone piecewise cubic interpolants", *SIAM Journal on Scientific and Statistical Computing* 5(2), 1984, pp. 300-304.
- M. Drela, "XFOIL: an analysis and design system for low Reynolds number airfoils", in T. J. Mueller (ed.), *Low Reynolds Number Aerodynamics*, Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12.
- J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006, chapter 3.
- J. M. Ortega and W. C. Rheinboldt, "Monotone iterations for nonlinear equations with application to Gauss-Seidel methods", Technical Report TR-66-32, Computer Science Center, University of Maryland, 1966, section 7.
- W. W. Hager, "Condition estimates", SIAM Journal on Scientific and Statistical Computing 5(2), 1984, pp. 311-316.
- N. J. Higham, "FORTRAN codes for estimating the one-norm of a real or complex matrix, with applications to condition estimation", ACM Transactions on Mathematical Software 14(4), 1988, pp. 381-396.
- M. Sereez, N. Abramov and M. Goman, "CFD simulations and phenomenological modelling of aerodynamic stall hysteresis of NACA 0018 wing", *Aerospace* 11(5), 2024, article 354, https://doi.org/10.3390/aerospace11050354.
- L. Avoni, M. Bronz, J.-M. Moschetta and J.-P. Condomines, "A stall extension to lifting-line theory: implementation and validation in ASWING", International Congress of the Aeronautical Sciences (ICAS) 2026, paper 0720, DOI 10.71945/icas2026_0720, https://www.icas.org/icas_archive/icas2026/data/papers/icas2026_0720_paper.pdf.
