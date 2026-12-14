# Numerical lifting line

## Model

The numerical lifting line (`solver_type="linear"` and `"nonlinear"`) is the method of W. F. Phillips and D. O. Snyder (2000). Each surface is cut into spanwise strips, and each strip carries one bent horseshoe vortex with its bound vortex on the quarter-chord line (see [Vortex filaments](vortex_kernels.md)). At one point on each bound vortex, the three-dimensional Kutta-Joukowski force is set equal to the lift of the section at its local angle of attack. The local velocity includes the velocity that all horseshoes induce. The method applies the Lanchester–Prandtl lifting-line theory to arbitrary planforms, dihedral, twist and several surfaces. The linear solver uses a linear section lift curve. The nonlinear solver takes the section lift from the section polar and solves the equations with Newton's method.

## Equations

Strip $i$ has the bound-vortex vector $\mathbf{dl}_i$ [m], the area $dA_i$ [m^2], the unit normal $\hat{\mathbf n}_i$ and the unit chord direction $\hat{\mathbf a}_i$. Let $\mathbf v_{ij}$ [1/m] be the velocity at the control point of strip $i$ from the horseshoe of strip $j$ with unit circulation. The local velocity [m/s] is

```{math}
\mathbf W_i = V_\infty \hat{\mathbf u} + \sum_j \mathbf v_{ij}\, \Gamma_j ,
```

and the local angle of attack is $\alpha_i = \operatorname{atan2}(\mathbf W_i\cdot\hat{\mathbf n}_i,\ \mathbf W_i\cdot\hat{\mathbf a}_i)$. The Kutta-Joukowski force on the bound vortex, $\rho\,\Gamma_i\,|\mathbf W_i \times \mathbf{dl}_i|$, must equal the section lift $\tfrac12 \rho V_\infty^2\, dA_i\, C_l(\alpha_i)$. The residual of strip $i$ is (Phillips and Snyder 2000, in dimensional form)

```{math}
:label: eq-llt-nonlinear
R_i = 2\,|\mathbf W_i \times \mathbf{dl}_i|\,\Gamma_i - V_\infty^2\, dA_i\, C_l(\alpha_i) = 0 .
```

### Linear system

For a linear section, $C_l = a_0(\alpha - \alpha_{L0})$. Phillips and Snyder linearise equation {eq}`eq-llt-nonlinear` in two steps: the magnitude of the force uses the free stream only, $|\mathbf W_i \times \mathbf{dl}_i| \approx V_\infty |\hat{\mathbf u} \times \mathbf{dl}_i|$, and the angle uses small angles, $\alpha_i \approx \mathbf W_i \cdot \hat{\mathbf n}_i / V_\infty$. Divide by $V_\infty a_{0,i} dA_i$:

```{math}
:label: eq-llt-linear
\frac{2\,|\hat{\mathbf u} \times \mathbf{dl}_i|}{a_{0,i}\, dA_i}\,\Gamma_i - \sum_j (\mathbf v_{ij}\cdot\hat{\mathbf n}_i)\,\Gamma_j
= V_\infty \left( \hat{\mathbf u}\cdot\hat{\mathbf n}_i - \alpha_{L0,i} \right).
```

The linear solver solves equation {eq}`eq-llt-linear` with one dense LU factorisation.

With `SolverSettings.report_condition = True` (default False), the CPU solve uses the LU factorisation of `scipy.linalg.lu_factor` and estimates the 1-norm condition number $\kappa_1(A) = \|A\|_1 \|A^{-1}\|_1$ with the LAPACK routine `xGECON` (`ventorum.solvers.core.lu_solve_with_condition`). The routine uses the estimate of W. W. Hager (1984) as refined by N. J. Higham (1988): a lower bound of $\kappa_1$, normally within a factor of 3 of it. It costs a few solves with the LU factors, $O(n^2)$ against $O(n^3)$ for the factorisation. The estimate is in `SolveInfo.condition_number` and `result.details["condition_number"]`. The GPU pipelines do not give it. Thus the automatic device keeps a solve that asks for the estimate on the CPU; with the device "gpu" the value is None and a note says so. With the default the solve is `numpy.linalg.solve` and the results do not change. With the estimate, a value above $10^{10}$ (`ventorum.core.trust.CONDITION_NUMBER_WARNING`), or a value that is not finite, gives a trust warning (no penalty). The reason: the relative error of the solution of a backward-stable solve is bounded by about $\kappa u$, with $u = 1.1 \times 10^{-16}$ the unit round-off of float64 (N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, chapter 7). At $\kappa = 10^{10}$ the bound is $10^{-6}$: about 10 of the 16 significant float64 digits of the circulation can be lost, and about 6 remain.

### Newton's method

The nonlinear solver starts from the linear solution (or from a given start value, for example the previous angle of a sweep) and solves equation {eq}`eq-llt-nonlinear` with Newton's method. The Jacobian is exact:

```{math}
\frac{\partial R_i}{\partial \Gamma_j} = 2\,\delta_{ij}\,|\mathbf W_i \times \mathbf{dl}_i|
+ 2\,\Gamma_i\, \mathbf v_{ij}\cdot(\mathbf{dl}_i \times \hat{\mathbf w}_i)
- V_\infty^2\, dA_i\, \frac{dC_l}{d\alpha}\bigg|_{\alpha_i}
\frac{(\mathbf W_i\cdot\hat{\mathbf a}_i)(\mathbf v_{ij}\cdot\hat{\mathbf n}_i) - (\mathbf W_i\cdot\hat{\mathbf n}_i)(\mathbf v_{ij}\cdot\hat{\mathbf a}_i)}{(\mathbf W_i\cdot\hat{\mathbf a}_i)^2 + (\mathbf W_i\cdot\hat{\mathbf n}_i)^2},
```

with $\hat{\mathbf w}_i = (\mathbf W_i \times \mathbf{dl}_i)/|\mathbf W_i \times \mathbf{dl}_i|$. The second term comes from $\partial|\mathbf W_i \times \mathbf{dl}_i|/\partial\Gamma_j = \hat{\mathbf w}_i\cdot(\mathbf v_{ij}\times\mathbf{dl}_i)$ and the scalar triple product; the third term is the derivative of the atan2 function.

The step is globalised as follows:

1. A backtracking line search on the merit function $f = \tfrac12 \sum_i (R_i / (V_\infty^2 dA_i))^2$ halves the step until $f$ falls by a sufficient amount (a sufficient-decrease test of Armijo type; J. Nocedal and S. J. Wright 2006, chapter 3).
2. If no Newton step is accepted (past the maximum lift the section slope is negative and the Newton direction can fail), a damped fixed-point step towards $\Gamma_i = V_\infty^2 dA_i C_l(\alpha_i) / (2|\mathbf W_i \times \mathbf{dl}_i|)$ is tried, with the largest step fraction (from one half down) that lowers $f$.
3. If the solve does not converge, the solver starts again from scaled linear solutions and keeps the result with the smallest residual.

The solve converges when $\max_i |R_i| / (V_\infty^2 dA_i)$, the largest error in the section lift coefficient, is below `SolverSettings.tolerance`. A solve that does not converge gives a warning, `converged=False`, and a trust penalty.

### Control point on the bound vortex

The control point is on the bound vortex (the quarter chord), at the mid parameter of the spanwise spacing (see [Vortex-lattice method](vortex_lattice.md)). It is not at the three-quarter chord. The section polar already contains the two-dimensional effect of the bound vortex of its own section. A three-quarter-chord point would add that effect a second time. On its own bound vortex, the self-induced velocity of the straight bound segment is zero, so only the trailing legs and the other strips contribute.

### Why the strip count matters on a swept wing

Each row of the equations above uses the same set of horseshoes. On a swept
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

[J. Weissinger (1947, NACA TM 1120)](https://ntrs.nasa.gov/citations/20030064148)
imposes flow tangency at the three-quarter chord. To use a section polar
there, O. Cayon, M. Gaunaa and R. Schmehl
([2023, equation 3](https://doi.org/10.3390/en16073061)) subtract the
two-dimensional velocity of the section. The relative velocity [m/s] is

```{math}
\mathbf U_{\rm rel}=\mathbf U_\infty
  +\mathbf u_{\rm ind,3D}(3c/4)-\mathbf u_{\rm ind,2D}(3c/4).
```

Moving the control point alone would count the section effect twice.
Ventorum's numerical lifting lines use the quarter-chord equations above.
Neither correction is active. For swept wings use the
[vortex lattice](vortex_lattice.md).

The nominal planform of
[D. Küchemann, J. Weber and G. G. Brebner, ARC R&M 2882, Part II](https://reports.aerade.cranfield.ac.uk/handle/1826.2/3441)
shows the effect. It is a public case: a flat wing of aspect ratio 3 with
45 deg of sweep and constant chord. With more strips, the lift of the
numerical lifting line falls and its induced drag factor $C_{D_i}/C_L^2$
increases. Both move away from the vortex lattice. The vortex lattice
stays almost constant on the same meshes. The equation solve converges on
each mesh. `tests/test_swept_llt.py` checks this trend for this planform
and for tapered and cranked wings.

## Section polars

A linear airfoil has the constants $a_0$, $\alpha_{L0}$, $C_{d0}$ and $C_{m0}$. A tabulated airfoil gives $C_l$, $C_d$ and (optionally) $C_m$ as functions of the angle of attack:

- The tables are interpolated with a shape-preserving piecewise cubic Hermite interpolant (`scipy.interpolate.PchipInterpolator`; F. N. Fritsch and R. E. Carlson 1980; F. N. Fritsch and J. Butland 1984), so that $dC_l/d\alpha$ is continuous for Newton's method.
- A lookup outside the table uses the end values ($dC_l/d\alpha = 0$). A linear lift fit continues outside the table. The trust score checks the effective angle against the table limits (see [Trust score](trust_score.md)).
- For the linear solvers (the linear lifting line, the vortex lattice and the classical lifting line), $a_0$ and $\alpha_{L0}$ come from a least-squares line through the table points near the zero-lift angle (`TabulatedAirfoil._compute_linear_fit`).
- A polar can come from a file (`ventorum.aero.polars.load_xfoil_polar`, `load_csv_polar`) or from a run of XFOIL as a separate program (`ventorum.aero.xfoil_runner.run_xfoil`; M. Drela 1989). Ventorum takes the polar as given; its accuracy is that of its source.
- Between two linear sections, the solver interpolates each coefficient linearly along the span. For two tables, it blends the values at all angles in the common range. It gives a warning if the ranges differ (`ventorum.aero.polars.blend_tabulated`). For a linear section next to a table, the solver first samples the linear model at the table angles. It then blends the two tables. The linear model gives the same values for the pressure lift and the circulation lift, so a blend keeps the circulation lift when both ends have it. The nonlinear lifting line uses the circulation lift and its slope when the polar has them, on the CPU and the GPU.

## Assumptions

- One horseshoe per strip: no chordwise extent. Forces act on the bound vortex only. So the lifting line gives almost no rolling moment due to sideslip on a flat (planar, unswept) wing, where measurements show a stable rolling moment (Goodman and Brewer 1948); use the vortex lattice for lateral derivatives of planar wings.
- The section behaves as in two-dimensional flow at the local angle of attack and the local velocity (strip theory).
- Rigid, straight wake (see [Vortex filaments](vortex_kernels.md)); inviscid, incompressible flow.

## Envelope

- **Sweep.** Lift can fall as the number of strips increases ([V4 and V5](../verification_report.md)). A tapered wing with a straight leading edge has a swept quarter-chord line. If one quarter-chord segment of the main surface has more sweep than `ventorum.core.trust.LLT_MESH_SWEEP_DEG` (1 deg), the [trust rating](trust_score.md) is LOW or worse. The rule uses the largest segment sweep, so a crank with one swept segment counts also when the mean sweep is small. Reason for the threshold: the drift grows with the sweep angle. At the threshold, the drift of $C_{D_i}/C_L^2$ over an eightfold strip refinement is small compared with the difference between the lifting line and the vortex lattice on a straight wing (`tests/test_swept_llt.py` checks this). The separate run-time warning starts above `ventorum.solvers.lattice_base.LLT_SWEEP_WARNING_DEG` of mean sweep.
- **Kinks.** The lifting line is not verified at a winglet kink. A fold above `ventorum.core.trust.WINGLET_KINK_NOTE_DEG` inside a surface or at a joined edge (a winglet) gives a run-time warning without a penalty. In a winglet study the induced drag changed with the spanwise spacing and did not converge. Use the vortex lattice for winglets. Dihedral, a gull break and the folds of a tail do not limit the rating.
- **Root dihedral.** As for the vortex lattice (see [Vortex lattice](vortex_lattice.md), Envelope), the near-field CL of a flat wing with root dihedral increases by about the same step at each doubling of the spanwise panel count. The result gets a trust note without a penalty.
- **Ground effect.** One horseshoe per strip cannot follow the chordwise variation of the image flow. The lifting line is refused below `LLT_GE_MIN_H_OVER_C` (the smallest clearance divided by the largest physical chord) and gives a note below `LLT_GE_WARN_H_OVER_C` ([V7](../verification_report.md)).
- **Stall.** Past the maximum lift the solution of equation {eq}`eq-llt-nonlinear` need not be unique. The nonlinear solver reports `converged=False` when Newton's method does not reach the tolerance. Results past the stall of a polar get a trust penalty.
- **Low aspect ratio.** Chordwise effects are not modelled; the trust score lowers the rating at low aspect ratio.
- **Tips with a finite chord.** Near a tip with a finite chord the load falls to zero over a region of about one chord, where strip theory does not hold. For a rectangular wing at equal $C_L$, the Fourier and linear lifting-line solvers gave more induced drag than the vortex lattice. The excess was 0.94 % at $A = 2$, 5.10 % at $A = 20$ and 5.30 % at $A = 30$. We computed $e$ at an angle of attack of 0.5 deg. We used 60 Fourier terms, 80 strips per semi-span for the linear lifting line and 80 by 16 panels per semi-span for the vortex lattice. At equal lift the ratio of the induced drags is $e_{\mathrm{VLM}}/e_{\mathrm{LL}}$. The elliptic wing has no tip chord and shows no such difference. A main surface with a tip chord above `ventorum.core.trust.FINITE_TIP_CHORD_RATIO` (0.1) times its largest chord gets a trust note (no penalty). Use the vortex lattice for the induced drag of wings with blunt tips.

## Implementation

- `ventorum.solvers.linear.LinearLLTSolver` and `ventorum.solvers.nonlinear.NonlinearLLTSolver` (both on `ventorum.solvers.lattice_base.LatticeSolver`).
- `ventorum.solvers.core`: `assemble_llt_linear`, `solve_llt_linear`, `solve_llt_linear_batch` (all angles of a sweep in one kernel call and one call of the dense solver), `solve_llt_nonlinear`.
- The lattice is built with `collocation="llt"` (`ventorum.geometry.lattice.build_lattice`): one chordwise panel per strip and the control point on the bound vortex.
- The GPU pipelines (`ventorum.gpu`) solve the same equations in float32 or float64.

## Verification

- [V1](../verification_report.md): elliptic wing, both solvers.
- [V2](../verification_report.md): rectangular and tapered wings against Glauert's solution.
- [V4](../verification_report.md), [V5](../verification_report.md): the sweep limit.
- `tests/test_swept_llt.py` compares $C_L$ and $C_{D_i}/C_L^2$ under spanwise refinement with the vortex lattice. The cases include the nominal swept planform of [D. Küchemann, J. Weber and G. G. Brebner, ARC R&M 2882, Part II](https://reports.aerade.cranfield.ac.uk/handle/1826.2/3441), a tapered wing in free air and ground effect, and a cranked wing. A separate test checks the straight elliptic wing.
- [V7](../verification_report.md): lift increment in ground effect against the vortex lattice.

## References

- W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic lifting-line theory", *Journal of Aircraft* 37(4), 2000, pp. 662-670.
- W. F. Phillips, *Mechanics of Flight*, Wiley, 2004, section 1.9.
- A. Goodman and J. D. Brewer, "Investigation at low speeds of the effect of aspect ratio and sweep on static and yawing stability derivatives of untapered wings", NACA TN 1669, 1948.
- F. N. Fritsch and R. E. Carlson, "Monotone piecewise cubic interpolation", *SIAM Journal on Numerical Analysis* 17(2), 1980, pp. 238-246.
- F. N. Fritsch and J. Butland, "A method for constructing local monotone piecewise cubic interpolants", *SIAM Journal on Scientific and Statistical Computing* 5(2), 1984, pp. 300-304.
- M. Drela, "XFOIL: an analysis and design system for low Reynolds number airfoils", in T. J. Mueller (ed.), *Low Reynolds Number Aerodynamics*, Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12.
- J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006, chapter 3.
- W. W. Hager, "Condition estimates", SIAM Journal on Scientific and Statistical Computing 5(2), 1984, pp. 311-316.
- N. J. Higham, "FORTRAN codes for estimating the one-norm of a real or complex matrix, with applications to condition estimation", ACM Transactions on Mathematical Software 14(4), 1988, pp. 381-396.
