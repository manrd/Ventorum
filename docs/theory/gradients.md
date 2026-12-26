# Adjoint gradients

This chapter gives the discrete adjoint method of `ventorum.gradients`: exact gradients
of the solver outputs with respect to the lattice nodes, the flow variables, the section
properties, the reference values, the control deflections and the body rates, for the
vortex-lattice method and the linear and nonlinear numerical lifting lines, with linear
or tabulated airfoils. For the 3D panel solver it gives the gradients with respect to the
flight-condition inputs (`alpha`, `beta`, `V_inf`, `rho`, `p`, `q`, `r` and the ground
height `h`), with the Morino Kutta condition and a fixed geometry (see "3D panel solver"
below).

## Model in one paragraph

The residual of the linear solve is `R(G, x) = A(x) G - b(x)`, with the circulation `G`
and the inputs `x`. The circulation comes from the normal production solve. A separate
solve of the reference matrix gives all adjoint vectors `lambda_j` from `A^T lambda_j =
df_j/dG`. All adjoint right-hand sides share one factorization. The total derivative
of the output `f_j` is the gradient of the Lagrangian
`f_j(G*, x) - lambda_j . (A(x) G* - b(x))` at the fixed converged `G*`. No automatic
differentiation runs through the linear solve. The nonlinear lifting line has a residual
`R(G, x)` that is nonlinear in `G`; the same Lagrangian applies with the Newton Jacobian
`J = dR/dG` at the converged state in place of `A` (see "Nonlinear lifting line" below).

## Equations

Surface names must be unique. The node and planform inputs and their result
dictionaries use these names as keys. Repeated names raise `GradientScopeError`
before the production solve. In ground effect, `wake_alignment="body"` uses
the free-stream wake in both production and reference systems.

With the partial derivatives at the fixed `G*`:

```text
df_j/dx = partial f_j/partial x - lambda_j^T (partial A/partial x G* - partial b/partial x)
A^T lambda_j = df_j/dG
```

The partial derivatives come from a differentiable reference copy, in PyTorch, of the
lattice built from the edge nodes, the residual (system rows) and the outputs. The parts
with O(n^2) work (system rows, near-field load points, Trefftz points) run in one of two
paths, selected by the keyword `method` (see "Vector-Jacobian products of the kernel"
below):

* The compiled kernels (`method="kernels"`, and the default `"auto"` unless the
  backend selection below gives the reference copy): one forward kernel and one
  hand-derived vector-Jacobian-product (VJP) kernel per part, in Numba, Cython or numpy
  on the CPU and NVIDIA Warp on the GPU. The Numba, Cython and Warp kernels store no
  tensor of point-source pairs; the numpy backend holds the pairs in row chunks of about
  4e5 values.
* The PyTorch reference copy (`method="reference"`): row chunks with automatic
  differentiation. The chunk size comes from a memory budget (`VENTORUM_GRAD_CHUNK`,
  default the budget of `vortex_torch`, in values). The budget counts all values that
  one chunk holds in its forward and in its backward pass. The forward pass keeps only
  the inputs of each chunk; the backward pass evaluates each chunk again, takes its
  vector-Jacobian product and frees it before the next chunk. So the memory of the
  gradient stays bounded by one chunk, also for one backward pass per output.

The O(n) parts (lattice from the nodes, forces, coefficients) stay in PyTorch on both
paths. Both paths give the same gradients to round-off.

### Lifting-line section velocity

Both adjoints use the [lifting-line receiver rule](numerical_lifting_line.md)
of the production mesh. The choice stays fixed on each surface. For a
Weissinger receiver the induced velocity per unit circulation [1/m] is

```text
P_i = Q_i + c_i a_i / 2
v_ij = v_horseshoe,j(P_i) + delta_ij n_i / (pi c_i)
```

Here `Q_i` is the point [m] on the quarter chord, `c_i` is the chord [m],
`a_i` is the chord direction and `n_i` is the section normal. The diagonal
term removes the two-dimensional downwash (Cayon, Gaunaa and Schmehl,
2023, equation 3). It occurs once, including in a folded or ground-effect
system. A change of the nodes moves the receiver and changes the chord
and normal in this term. The linear system uses the component of `v_ij`
along the zero-lift direction. The nonlinear residual and its Newton
Jacobian use the vector. The force calculation uses the velocity at `Q_i`
without the correction.

### Linear lifting line

The row of strip `i` is that of the
[linear system](numerical_lifting_line.md#linear-system):

```text
2 G_i / (a0_i c_i) - sum_j v_ij . z_i G_j = U_i . z_i
z_i = n_i - alpha_L0_i a_s,i,   a_s,i = a_i - e_i (dl_i . a_i) / (dl_i . e_i),   e_i = n_i x a_i
```

with `U_i` the free stream, or the local onset with body rates (below), `a0_i` the lift
slope and `alpha_L0_i` the zero-lift angle of the section, and `dl_i` the bound vortex of
the strip. The direction `z_i` has its graph in the edge nodes and in `alpha_L0_i`. Thus
the gradients with the nodes, the planform and the section data include its change. The
diagonal does not depend on the flight condition.

### Nonlinear lifting line

The residual of strip `i` is that of the
[section relation](numerical_lifting_line.md#section-relation):

```text
R_i = 2 G_i - c_i q_i Cl_i(alpha_i)
W_i = U_i + sum_j v_ij G_j,   q_i^2 = wn_i^2 + wa_i^2,   alpha_i = atan2(wn_i, wa_i)
wn_i = W_i . n_i,   wa_i = W_i . a_s,i,   a_s,i = a_i - e_i (dl_i . a_i) / (dl_i . e_i)
```

with `U_i` the free stream (or the local onset with body rates, below), `c_i` the
chord, `n_i` the normal, `a_i` the chord direction, `e_i = n_i x a_i` the span axis and
`dl_i` the bound vortex of the strip, and `v_ij` the velocity per unit circulation of
unknown `j` at the control point of strip `i`. The Newton Jacobian is

```text
J_ij = 2 delta_ij - v_ij . t_i
t_i = c_i / q_i [(Cl_i wn_i + Cl_i' wa_i) n_i + (Cl_i wa_i - Cl_i' wn_i) a_s,i]
```

This is the Jacobian of the Newton iteration of the
production solve. The adjoint solves `J^T lambda_j = df_j/dG` at the converged `G*`, and
the total derivative is the gradient of `f_j(G*, x) - lambda_j . R(G*, x)`. The reference
copy gives `R` with its graph in the inputs and `J` without a graph. The induced velocity
`W_i - U_i` comes from the kernel products, so both paths of the partials apply. The axis
`a_s,i` has its graph in the edge nodes, thus the gradients with the nodes and with the
planform include its change. In ground effect, `v_ii` leaves out the image velocity of a
section polar of a ground height (see
[Section polars of a ground height](numerical_lifting_line.md#section-polars-of-a-ground-height)).
The polar and its height are data, so a derivative with respect to `h` moves the wing and
keeps the polar. The linear lifting line has the line of such a polar without its image. This
line is data too, and a deflected control moves its points. Both solves call the functions of
`ventorum.aero.section_speed`. A test
compares `J` with the automatic derivative of `R` (1e-12). The converged state has a
residual of the order of the solver tolerance, and the gradient has an error of the same
order. For a nonlinear lifting line, `check_gradients` limits the Newton
tolerance to 1e-12 for the adjoint state and all finite differences.
The gradient comparison tolerance stays the same.
A solve that did not converge is refused. When some strips have the chordwise speed of the
free stream (see [Round wing tips](numerical_lifting_line.md#round-wing-tips)), `wa_i` is
`U_i . a_i` on these strips, and `t_i` has no part along `a_s,i`. The gradient keeps this
set of strips, and a note names them. Where a section lift slope `Cl_i'` is
zero or negative inside the table (past the maximum lift) the gradient is local and the
solution may not be unique; the result warns. An angle outside the table also has a zero
slope (the polar keeps its end value); the note on the angles outside the table covers
it, and it gives no warning. With the folded symmetric system, the notes name the strips
of both halves. On the edge-mean branch of a planform break the state is
the solution of Newton iterations from the production state.

### Control deflections

The input `"controls"` holds per control name the change of the deflection of every
control with that name [rad]. The local deflection is `delta` on a right strip and for a
symmetric control, and `-delta` on the left half of an antisymmetric control. The strips
of a control follow the rule of the mesh builder.

* Section mode (lifting lines, and the vortex lattice with one chordwise panel): the
  thin-airfoil deflected section (Glauert 1926), `alpha_L0 - tau delta` and
  `Cm0 + dCm/ddelta delta`, with the flap effectiveness `tau` and the moment derivative of
  `ventorum.geometry.controls`. A tabulated polar is taken at `alpha + tau delta`, with
  `Cm + dCm/ddelta delta`. The mesh builder fits the linear part of the shifted table;
  the fit moves with the table, so `alpha_L0` changes by `-tau delta`.
* Chordwise mode (vortex lattice with two or more chordwise panels): the normals of the
  panels aft of the effective hinge turn by the local deflection about the hinge line
  (Rodrigues rotation), with the hinge line from the strip nodes. The control point
  and normal turn together if the point is aft of the interpolated hinge. On
  a transition strip the two legs follow their own edge hinges, also for the
  derivatives of the leg forces. The reference copy takes the chordwise fractions from the panel lengths
  of the lattice (`panel_length / chord`, summed from the leading edge) and then uses the
  exact fractions of the mesh builder (uniform or cosine, with the moved hinge node) when
  they agree within 1e-6 of the smallest panel fraction. The hinge node is the node
  nearest to the effective hinge; its fraction must agree with the effective hinge
  within the same tolerance, else the call raises `RuntimeError`. Derivatives with
  node inputs are taken at a fixed shared-hinge topology.

The derivative at zero deflection is included. The fold applies only when every control
is symmetric.

### Body rates

The inputs `"p"`, `"q"`, `"r"` [rad/s] are the body rates in the flight-dynamics axes.
The angular velocity in the geometry axes is `Omega = (-p, q, -r)` and the onset at a
point `x` is `U(x) = V_inf d - Omega x (x - x_ref)` (quasi-steady rotation about the
moment reference point). As in the production solve: the vortex lattice uses `U` at the
control points in the boundary condition; the lifting lines use `U` at the three-quarter
chord of each strip (span fraction of the control point) in the diagonal, the right-hand
side and the residual; the loads use `U` at the force points, at the leg mid-points,
at the quarter chord for the section moment and the direction of the profile drag, and
at the section points for its speed ([Speed of the profile
drag](forces_and_moments.md#speed-of-the-profile-drag)); with one chordwise
panel the section moment has the thin-airfoil term `-(pi/8) k c / |U|` of the chordwise
change `k` of the rotation velocity. For a one-row vortex lattice the adjoint also
differentiates the pressure factor `1/sqrt(1 - M^2)` that multiplies this term
(Glauert 1928). The wake stays along the free stream. The reference
point is an input (`"reference"`), so its gradient includes the move of the centre of
rotation. The rates p and r are antisymmetric and use the full system; q keeps the fold.
The notes give the nondimensional derivatives per unit `p b/(2V)`, `q c/(2V)`,
`r b/(2V)` (rates in body axes).

### Compressibility correction (Mach number)

The vortex lattice in free air supports the Prandtl-Glauert correction
(`mach > 0`, see [Compressibility](compressibility.md)). The stretch runs
inside the differentiable reference: the lattice points and the normals are
mapped to the stretched wing (rotation `R(alpha, beta)` to free-stream axes,
`x` by `1/beta` with `beta = sqrt(1 - M^2)` about the moment reference
point), and the existing kernel products run on the stretched points. The
chain rule then includes the move of the stretched geometry with `alpha`,
`beta` and `mach`, not only the move of the right-hand side. The physical
right-hand side, the physical circulation and the Trefftz plane are
unchanged. The near-field velocity maps back with `v_x / beta` in
free-stream axes, and the force-point positions stay physical, so their move
enters the outputs. The new input `"mach"` is the derivative per unit Mach
number. At `mach = 0` the derivative is 0 and the other gradients equal the
incompressible gradients bit for bit; at `mach = None` the input is refused.

### Tabulated airfoils

The production polars are shape-preserving piecewise cubics (Fritsch and Carlson 1980)
with a continuous first derivative, and the end values outside the table. The reference
copy evaluates the same cubic pieces in PyTorch, so the derivative is the derivative of
the production interpolant. A point on a table point takes the interval to its right (a
one-sided derivative; both sides agree to round-off); a note names the strips there.
Outside the table the derivative is zero; a note names those strips. The linear solvers
take the profile drag and the section moment of a tabulated strip from the table at the
effective angle `alpha_L0 + Cl / a0`. In this angle the linear lifting line has `Cl` on
the onset speed in the section plane
([Section angle](numerical_lifting_line.md#section-angle)). The nonlinear lifting line takes the section
lift from the table at the section angle of the solve. When the polar gives
`Cl_circulation_data`, the residual uses the cubic for circulation lift and the
Newton Jacobian uses its derivative. Otherwise both use the cubic for `Cl_data`.

### Viscous coupling (V1)

The V1 coupling ([Viscous alpha correction](viscous_alpha_correction.md)) adds the
decambering correction `delta` to the lattice. The strip residual is

```text
r_i = cl_inv_i - Cl_v_i(alpha_v_i) + cl_offset_i
cl_inv = S A^-1 (rhs + B delta) scale,   alpha_v = alpha0 + cl_inv / a_sec + delta
```

with `S` the strip sums, `B` the right-hand-side change per unit correction, `scale`
the strip factor `2 / (V c)`, `Cl_v` the section polar and `a_sec`, `alpha0`,
`cl_offset` the section relation of the coupling. On the lifting line, `V` in this
factor is the onset speed in the section plane of the strip
([Section angle](numerical_lifting_line.md#section-angle)). Write `J = dr/ddelta` for the
Jacobian of the coupling Newton step, `J2 = dR2/ddelta = -diag(m)` for its section
part (the polar slope `m`) and `r_g = dr/dg`. At the converged `delta*` the
implicit-function theorem gives

```text
d f / d x = df/dx|delta - lambda . dr/dx,   J^T lambda = (df/ddelta)^T.
```

The derivative at fixed correction is the adjoint of the coupled system
`R1 = A g - rhs - B delta` and `r(delta, g, x) = 0`. Its block adjoint solves

```text
(J2 + r_g A^-1 B)^T lambda_2 = (df/ddelta)^T + (A^-1 B)^T (df/dg)^T
A^T lambda_1 = (df/dg)^T - r_g^T lambda_2
```

with one transposed lattice solve and one dense solve of the small `J` (the
number of independent strips, or twice it with two variables). The matrix
`J = J2 + r_g A^-1 B` is the Jacobian of the production Newton step, so a converged
state gives it directly. The lattice part of the derivative is the differentiable reference copy
of the lattice; the section relation and the correction column `B` are
differentiated by central differences of the production functions on the
perturbed lattice (a few lattice builds, no extra coupling solve). With a polar of
one ground height, the section relation has its images in the ground line of the
polar, which is parallel to the onset of the strip. `alpha` and `beta` then have a
term of the section relation too, and with body rates also `V_inf` and the
reference point. The height has no such term: the lift changes with the height
through the images of the lattice. With body
rates the correction column uses the local onset of each strip,
`U(x_qc) = V_inf d(alpha, beta) - Omega x (x_qc - x_ref)` at its quarter-chord
point `x_qc` (`Omega = (-p, q, -r)` and `x_ref` as in "Body rates" above), so its
central differences also cover the rotation centre `x_ref` (the `"reference"`
input).

The adjoint supports the inputs `"alpha"`, `"beta"`, `"V_inf"`, `"rho"`, `"h"`,
`"reference"` of the vortex lattice and the lifting line. Decambering is
`"one_variable"` only in this stage: `"two_variable"`, `"moment_only"` and
`"fixed_lift"` are refused with `GradientScopeError`. The solver types map as in
`solve_viscous`: `"vlm"` uses the vortex
lattice; `"linear"`, `"nonlinear"` and `"fourier"` use the linear lifting line (the
coupling does not use the nonlinear section law). The 3D panel solver (`"panel3d"`)
is refused with `GradientScopeError`: its coupling has no adjoint in this stage.
The reference copy of the lattice is built from the production lattice of the
coupling, so it has the same control points. With `fixed_control_points=True` the
vortex-lattice coupling keeps the control points at three quarters of each panel
and assembles the raw influence matrix, without the section slope rows of the
inviscid fixed-point solve (the modified alpha method, see
[Viscous alpha correction](viscous_alpha_correction.md)). The reference copy then
has no section slope rows either, on the CPU and on the GPU, and the gradient is
available for every section lift slope. A copy with the control-point shift
`a0 / (2 pi)` or with the section slope rows would differentiate another matrix;
the backward-error check of the V1 state (below) refuses such a copy for a float64 and
for a float32 production solve.
`tests/test_viscous_gradients.py`
checks the gradients against central differences of `solve_viscous` at 1e-8 for
the section slopes 2 pi, 5.5 and 4 (rectangular, tapered, swept, cambered and
flapped wings, in free air and in ground effect).
The inputs `"nodes"`, `"planform"`, `"sections"`, `"controls"`, `"mach"`, `"phi"` and
the body rates are refused with a reason in this stage (the message names `"phi"`
without a specific reason). A polar table that varies with a
requested input is refused with `GradientScopeError`: a table with more than one
Reynolds number refuses `"V_inf"` and `"rho"` (without body rates the strip
Reynolds number is `rho V c / mu`), and a table with a height axis of more than
one entry refuses `"h"`. A live polar source (a `SectionPolarSource` with a
callable `polar`) runs at the strip Reynolds number, and at the strip height
when it supports ground effect, so its polar also changes with those inputs:
live polar sources are refused for `"V_inf"` and `"rho"`, and for `"h"` when the
source supports ground effect. With body rates (`p`, `q` or `r` not zero) the
strip Reynolds number uses the local onset speed
`|U(x_qc)| = |V_inf d(alpha, beta) - Omega x (x_qc - x_ref)|`, which depends on
`alpha`, `beta` and the moment reference point `x_ref`. A polar table or live polar source that varies
with the Reynolds number therefore also refuses `"alpha"`, `"beta"` and
`"reference"` with `GradientScopeError` in that case; without body rates those
three inputs stay available in free air. The read along those axes is not in
the differentiated chain in this stage, so the gradient would miss it. In ground
effect a height-reading polar
(a polar table with a height axis, or a ground-capable live polar source) also
refuses `"alpha"` and `"reference"` with `GradientScopeError` for the vortex
lattice and the lifting line: the ground-plane normal rotates with `alpha` and
its offset moves with the reference point, so the strip section images and
the polar read height of both models change with those inputs, and the adjoint
freezes that dependence in this stage. `"beta"` stays available at zero bank
only: with a nonzero bank the ground normal rotates with `beta` and `"beta"` is
refused too. A
non-converged state is refused. Each gradient carries a validity record in its
notes: post-stall strips (the branch may not be unique), the table ends
(one-sided), bridged polar gaps, extended live polars, more than one converged
branch, two-solution flagged polar intervals (a strip at the UNRELIABLE level is
refused: its derivative is not defined), an ill-conditioned `J`, and the frozen
polar selection. The adjoint differentiates the unseeded converged state: a
nonzero `asymmetric_seed` is refused with `GradientScopeError` for the inviscid
and V1 gradients. Hysteresis is not an option of the gradient functions, and the
coupling state hook of `solve_viscous` refuses hysteresis and a nonzero seed with
`ValueError`.

### GPU and precision behaviour of the V1 adjoint

The production coupling solve can run in float32 on the GPU pipelines (the device
and precision selection of `ventorum.gpu`). The V1 adjoint runs in float64 on the
device of the production solve. The forward-match limit follows the precision of
the production solve: 1e-8 when the production solve is float64 and 1e-4 when it
is float32. A float32 production solve differs from the float64 reference copy
by the float32 round-off, so the float64 limit would raise a false `RuntimeError`.
The result note gives the precision and the device of the production solve. The
float32 GPU gradient agrees with the CPU float64 gradient at the float32 level.

The production coupling solve keeps its precision, and the gradient step runs in
float64 for two reasons:

* An optimizer needs derivatives that agree with the function that it computes. A
  float32 step would add the float32 round-off of its solves, amplified by the
  condition of the lattice and coupling matrices.
* In float64 a check against central differences of the coupling solve reaches 1e-8
  relative (the tests of the V1 gradients use this limit), so it finds small defects
  of the adjoint.

The central differences of the section relation and of the correction column `B`
always run in NumPy float64 on the host, also when the production solve runs in
float32 on the GPU.

`validation/v1_gradient_cost.py` measures the time of the float64 gradient step
against the time of the production solve.

`check_gradients` solves its finite differences in the production precision. For
the V1 coupling the default tolerance follows that precision: 1e-6 for a float64
production solve and 1e-2 for a float32 one (`RTOL_V1_FLOAT32`). The Richardson
error bound of a float32 coupling solve reached 2.2e-3 on CL 4.56 for a 160 x 2
vortex lattice (about 5e-4 relative), above the 0.1 * rtol = 1e-4 relative
comparison threshold of the 1e-3 float32 gradient tolerance, so 1e-3 would skip
every component. The 1e-2 tolerance
compares the gradients at the float32 level.

### Backward-error check of the V1 state

The forward check of the V1 path compares the loads of the reference copy with the
production result. These loads come from the production circulation, so the
comparison cannot see a wrong matrix of the reference copy. The V1 path therefore
also checks that the production state solves the lattice part `R1 = 0` of the
coupled system of the reference copy. With the production circulation `g`, the
converged corrections `delta` and the correction column `B`, it computes the
componentwise backward error (Oettli and Prager 1964; Higham 2002, theorem 7.3)

```text
omega = max_i |A g - rhs - B delta|_i / (s_i + 1e-4 max_k s_k),    s = E |g| + f
f_i   = max(|rhs + B delta|_i, sum_k |t_ik| + sum_j |B_ij| |delta_j|)
```

with the magnitude of the onset terms `t_ik` of each row before they cancel (as in the
backward-error check of the inviscid gradients below) and of the correction terms. In
ground effect `E` is the magnitude of the wing part plus that of the image part of each
matrix entry; in free air it is `|A|`. The scale of a row has a floor relative to the
largest scale (see "Limits of the backward-error checks" below for both).
An error of column `j` of `A` has the factor `g_j` in this value. So the state does not
show a wrong column whose circulation is zero (a wing at zero lift, or a fin at zero
sideslip), but the gradient uses that column. The check therefore takes the same
measure for the response of the production solve to one equal correction of all strips.
This correction loads all strips. With the production response `Y` (the change of `g`
per unit correction of each strip, thus `A Y = B`) and a vector `e` of ones:

```text
omega_e = max_i |A Y e - B e|_i / (r_i + 1e-4 max_k r_k),    r = E |Y e| + |B e|
```

The larger of the two values must be below the limit.

The check runs in float64, the precision of the V1 adjoint. Above its limit the call
raises `GradientScopeError`: the gradient would not be the derivative of the reported
result. The limit follows the precision of the production solve:

* A float64 solve (CPU or GPU) has the limit 1e-9. A correct state is at the float64
  round-off, far below this limit.
* A float32 solve (GPU) has the limit 1e-5. This solve refines its solution with float64
  residuals. So a correct state is at the float32 error of the rows of the matrix, with
  the round-off floor 32 `u` = 1.9e-6 (`u = 2^-24`). Above this floor the result has a note
  that gives the value and recommends to repeat the call in float64.

These are also the limits of the inviscid gradients ("Limits of the backward-error
checks" below). The result notes always give the two values and the limit.

The two values show an error of the matrix or of the right-hand side only. They do not
show an error in the section part of the adjoint. The equation `A g = rhs + B delta`
holds for each correction `delta`, because the lattice solve contains the correction. So
these errors leave both values at the round-off:

* a wrong polar slope, or a wrong lift response in the coupling Jacobian;
* a wrong derivative of `B`;
* a state that does not satisfy the strip relation `r = 0`. A coupling that did not
  converge is refused before the check. A large tolerance `tol` of the coupling is not
  refused, and then the gradient is less accurate.

The tests against central differences of `solve_viscous` cover these parts. For another
case, use `check_gradients`.

`validation/v1_backward_error.py` measures the two values on correct reference copies
and on copies with a defect that the script makes on purpose. The two defects are the
control-point shift `a0 / (2 pi)` on a lattice with fixed control points, and the section
slope rows. The last column gives the largest relative difference of the gradient. For a
correct copy it is the difference from the gradient of the CPU in float64. For a defect it
is the difference from the gradient of the correct copy.

:::{include} ../_v1_backward_error.inc
:start-after: <!-- v1-backward-error-table:start -->
:end-before: <!-- v1-backward-error-table:end -->
:::

A correct state is at the round-off of its production solve, also past the stall and very
near the ground. The two limits are between the values of the correct states and those of
the defects of the table:

:::{include} ../_v1_backward_error.inc
:start-after: <!-- v1-backward-error-limits:start -->
:end-before: <!-- v1-backward-error-limits:end -->
:::

"Limits of the backward-error checks" below has the results for random wings and for
defects of other types and sizes.

The check compares each row with its own terms, because the float32 round-off has a bound
for each row. The norm-wise ratio `|R1| / |rhs + B delta|` has no such bound.

### Lifting-line node gradients

The quarter-chord points of a lifting line can lie on the extended lines of
other bound segments, outside those segments. A core that acts on the
distance to the extended line of a filament gave these pairs a velocity factor
`h^2 / (h^2 + rc^2)`, with a length scale of the core size, and node gradients with errors
of order one against the exact law. The core acts on the distance to the finite filament
(see [Vortex filaments](vortex_kernels.md)), so these pairs follow the exact law times
`D^2 / (D^2 + rc^2)`, with `D` the distance to the nearest end point. The node gradients
of the linear lifting line agree with an exact-law reference within 2 %, and the finite
differences do not depend on the step from 1e-8 m to 1e-3 m
(`tests/test_core_node_gradients.py`).

### Target points on a vortex segment

Some target points lie on a vortex segment by the construction of the mesh: the load
point of a panel on its own bound segment, a quarter-chord receiver on
its own bound segment, and the leg mid-point of a panel on the legs of all panels that
use the same edge line. These points stay on their segment for every node motion, so the
induced velocity of such a pair is identically zero. The cored kernel gives zero there,
but its partial derivatives are terms of order 1/rc^2 that cancel only in exact
arithmetic. The reference copy sets these pairs to zero by the mesh topology (index
masks of the own panel and of the edge line), not by a distance threshold.

On a flap strip of the chordwise control mode the forward leg segments (bound point to
hinge node) stay on the edge line. The aft legs and the aft leg segments of an edge turn
about the line of the edge node, so they keep a common line; two flap strips with the
same hinge fraction share it. A node that never turns (the outer end of a control join)
keeps the edge line. These line ids are the masks of the aft segments.

The two edges at a flat joint of two surfaces have one line id. Their legs act on each
other as one vortex ([Legs at a joint of two
surfaces](forces_and_moments.md#legs-at-a-joint-of-two-surfaces)), so the mask is a part
of the rule for the loads. The inputs of the copy are the nodes as the surfaces define
them. The copy puts the edges of each joint [on one
line](vortex_lattice.md#edges-of-a-joint-on-one-line), as the lattice does. So a node of
one surface also moves the edge of the other surface, also where the edges are on one line
at the base point. The reference copy adds the other terms of the rule: the wake legs, the bound vortices and the
leg segments that the masks do not cover.

Over the segment (the foot of the perpendicular on the segment), the segment kernel uses
the projection `r0 . (t1 - t2)` where `r1 . r2 <= 0`, and the equal value `|r1 x r2|^2
(n1 + n2) / (n1 n2 (n1 n2 + r1 . r2))` elsewhere (Katz and Plotkin 2001, the two forms of
the Biot-Savart law of a straight segment). The second form has no cancellation when `t1`
and `t2` are almost equal. Outside the segment (before `A` or after `B`) the kernel is the
exact law in the second form times the core factor `F = D2 / (D2 + rc2)`, with `D2` the
squared distance to the nearest end point. The semi-infinite kernel uses `1 + cos(t)` in
front of its start point and the exact law `1 / (|r| (|r| - d . r))` times `F` (with
`D2 = |r|^2`) behind it. All forms give the same values as the production kernel to
round-off.

### Vector-Jacobian products of the kernel

For given adjoint weights on the induced velocity, the VJP gives the derivatives of the
kernel with respect to the target points, the source corners, the wake directions, the
core radii and the source weights (sign times circulation). The derivation applies the
reverse mode (Griewank and Walther 2008, chapter 3) to each elementary operation of the
kernel formula, in reverse order. Below, `u` is the adjoint (the weight) of the velocity
`v` of one filament at one target, and `g_x` is the derivative of `u . v` with respect to
`x`.

Finite segment `A -> B` at the point `P` (Katz and Plotkin 2001, section 10.4, with the
core as in `vortex.py`):

```text
r1 = P - A,  r2 = P - B,  r0 = B - A,  c = r1 x r2
n1 = sqrt(|r1|^2 + f),  n2 = sqrt(|r2|^2 + f),  t1 = r1 / n1,  t2 = r2 / n2
before = r0 . r1 < 0,  after = r0 . r2 > 0,  outside = before or after
over the segment:
proj = |c|^2 (n1 + n2) / D,  D = n1 n2 (n1 n2 + r1 . r2)     if r1 . r2 > 0
proj = r0 . (t1 - t2)                                         else
den = |c|^2 + rc2 |r0|^2,  k = proj / (4 pi den),  v = k c
outside:
D2 = n1^2 if before, else n2^2,  F = D2 / (D2 + rc2)
k = (n1 + n2) F / (4 pi D),  v = k c
```

The floor `f` is one value per precision, shared by all backends and the PyTorch
reference copy (`FLOORS` in `ventorum/aero/vortex_vjp.py`): 1e-300 in float64 arithmetic
(all CPU kernels, which compute in float64, also for float32 requests) and 1e-30 in
float32 (the float32 Warp kernels and the float32 reference copy), where 1e-300 rounds
to zero. A pair with `den` at or below
the floor has `v = 0` and zero derivatives. The reverse sweep:

```text
g_c = k u,  g_k = u . c,  g_proj = g_k / (4 pi den),  g_den = -g_k k / den
g_cr2 = g_den,  g_rc2 = g_den |r0|^2,  g_r0sq = g_den rc2
stable form:  g_cr2 += g_proj (n1 + n2) / D,  g_n1 = g_n2 = g_proj |c|^2 / D
              g_D = -g_proj proj / D,  g_n12 = g_D (2 n1 n2 + r1 . r2),  g_dot = g_D n1 n2
              g_n1 += g_n12 n2,  g_n2 += g_n12 n1,  g_r1 = g_dot r2,  g_r2 = g_dot r1
direct form:  g_r0 = g_proj (t1 - t2),  g_t1 = g_proj r0
              g_r1 = g_t1 / n1,  g_r2 = -g_t1 / n2
              g_n1 = -(g_t1 . t1) / n1,  g_n2 = (g_t1 . t2) / n2
outside:      g_n1 = g_n2 = g_k F / (4 pi D),  g_D = -g_k k / D  (as in the stable form)
              g_F = g_k (n1 + n2) / (4 pi D),  g_D2 = g_F rc2 / (D2 + rc2)^2
              g_rc2 = -g_F D2 / (D2 + rc2)^2,  g_r1 += 2 g_D2 r1 (before) or g_r2 += 2 g_D2 r2 (after)
norms:        g_r1 += (g_n1 / n1) r1,  g_r2 += (g_n2 / n2) r2
cross:        g_c += 2 g_cr2 c,  g_r1 += r2 x g_c,  g_r2 += g_c x r1,  g_r0 += 2 g_r0sq r0
end points:   g_P = g_r1 + g_r2,  g_A = -g_r1 - g_r0,  g_B = g_r0 - g_r2
```

Semi-infinite line from `A` along the unit vector `d`:

```text
r = P - A,  c = d x r,  rn = sqrt(|r|^2 + f),  dr = d . r
in front (dr >= 0):  den = |c|^2 + rc2,  k = (1 + dr / rn) / (4 pi den),  v = k c
behind (dr < 0):     E = rn (rn - dr),  F = D2 / (D2 + rc2),  D2 = rn^2,  k = F / (4 pi E),  v = k c
```

```text
g_c = k u,  g_k = u . c,  g_oc = g_k / (4 pi den),  g_den = -g_k k / den
g_cr2 = g_den,  g_rc2 = g_den
behind:  g_E = -g_k k / E,  g_rn = g_E (2 rn - dr),  g_dr = -g_E rn
         g_F = g_k / (4 pi E),  g_D2 = g_F rc2 / (D2 + rc2)^2,  g_rc2 = -g_F D2 / (D2 + rc2)^2
ahead:   g_dr = g_oc / rn,  g_rn = -g_oc dr / rn^2
g_r = (g_rn / rn + 2 g_D2) r + g_dr d,  g_d = g_dr r
g_c += 2 g_cr2 c,  g_d += r x g_c,  g_r += g_c x d
g_P = g_r,  g_A = -g_r
```

The horseshoe is the bound segment `a -> b`, the legs `a_te -> a` and `b -> b_te`, plus
the ray from `b_te` minus the ray from `a_te` (adjoint `-u`). A source with leg nodes
(`a_k`, `b_k`, the hinge nodes of a flap strip) has the legs `a_te -> a_k -> a` and
`b -> b_k -> b_te`: one more finite segment per leg, with the same formulas; the node
derivatives are two more source outputs. On a leg chain (`leg_next`, the legs of a
cambered strip that follow the mean surface) the own segments of source `j` end at `a_e`,
`b_e` (the bound points of source `j + 1`) instead of the trailing edge, and source `j`
adds the own segments of the sources after it on its chain (a suffix sum along the chain).
The adjoint of a suffix sum is a prefix sum: the own segments of source `j` take the sum
of the pair adjoints `u_ij` of `j` and of the sources before it on its chain. The
derivatives with respect to `a_e`, `b_e` are two more source outputs; the reference copy
builds `a_e`, `b_e` from the bound points of the next panel and the first nodes (the
mean-surface nodes between two bound points) from the strip edges and the mean-line
offsets, so the chain rule gives them to those points. A target that lies on a chain segment by the mesh
topology (a leg mid-point) has the id of that segment, so the mask removes that segment
for every source of the chain. The derivatives of the
corners add the end-point derivatives of the filaments that share them. The pair core is
`rc2 = rc_src^2 + rc_tg^2` for a target and a source of different core groups, else
`rc_src^2`; `g_rc2` goes to the source core and, for the pairs of different groups, to
the target core. A wide strip at a joint of two surfaces has the core of the narrowest
strip there ([Vortex core at a joint](vortex_lattice.md#vortex-core-at-a-joint)), so its
core derivative goes to that strip. When two surfaces have the narrowest strip, each one
gets one half, as a central difference gives. The two strips at the root of a symmetric
surface move together and count as one surface. The smallest width has a kink there. With
three or more such surfaces and a wider strip, the equal shares are not the value of a
central difference.
The pairs that the mesh topology puts on a segment (see above) have zero
velocity and zero derivatives on both paths.

The products use the kernel with the source weights `s_j` (sign, or sign times
circulation) and the unknown `col_j` of each source:

```text
system rows:      A[i, col_j] += s_j N_i . v_ij,  adjoint W[i, n]:  u_ij = s_j W[i, col_j] N_i
induced velocity: V_i = sum_j s_j v_ij,           adjoint X_i:      u_ij = s_j X_i
g_N_i = sum_j s_j W[i, col_j] v_ij
g_s_j = sum_i W[i, col_j] N_i . v_ij  (system rows),  g_s_j = sum_i X_i . v_ij  (V)
```

The Trefftz normal wash `w_i = sum_j gamma_j / (2 pi) ((d x r_ij) . n_i) / (|r_ij|^2 +
c2_ij)` with `r_ij = q_i - p_j` has the VJP below, for the adjoint `g_w_i`, with
`e = (d x r) . n_i`, `D = |r|^2 + c2` and `k = gamma_j / (2 pi D)`:

```text
g_e = g_w k,  g_k = g_w e,  g_gamma_j += g_k / (2 pi D),  g_D = -g_k k / D,  g_c2 = g_D
g_n_i += g_e (d x r),  g_v = g_e n_i,  g_d += r x g_v,  g_r = 2 g_D r + g_v x d
g_q_i += g_r,  g_p_j -= g_r
```

The compiled kernels compute each pair once in the forward kernel. The CPU VJP kernels
compute each pair once more (forward and reverse sweep together); the Warp VJP computes
each pair twice (one row launch and one column launch). With Numba and Cython the rows
run in parallel in blocks;
each block adds its source derivatives into its own buffer, and the buffers are added in
block order. The block partition depends only on the row count (blocks of 32 rows, at
most 128 blocks), not on the thread count, so the result is bitwise the same for every
thread count and thread timing. The numpy backend runs the rows in sequence, in chunks.
Each pair is computed in float64 on the CPU (scalar CPU
code has the same speed in float32 and float64), also for a float32 request: the O(n^2)
partials of the CPU kernels are then float64 values cast to float32, while the O(n)
parts and the adjoint solve use float32. A float32 `GradientResult` of a CPU kernel
path says this in its `notes`. On the
GPU one launch adds the target derivatives per block of sources and a second launch adds
the source derivatives per block of targets; the block sums are added in float64, and no
atomic additions are used. The float32 GPU kernels compute each pair in float32. On the
kernel path the system rows of the lifting line take the normal component per source
(the reference copy contracts the velocity tensor of each unknown with the normals); the
results are equal to round-off.

### 3D panel solver (flight-condition inputs)

The 3D panel solve is a dense linear system `A mu = b` for the body doublets `mu`
[m^2/s] ([3D panel method](panel3d.md); Hess and Smith 1967, Morino and Kuo 1974). The
matrix `A` holds the body influence, the mirror influence on a half mesh, the ground
image influence and the wake strips folded on the trailing-edge columns. The
right-hand side is `b = -B sigma`, with the source strengths `sigma = -n . V_onset`
[- or m] of the six unit onsets (u, v, w, p, q, r). One factorization per configuration
and parity serves all conditions (unit-onset superposition), so the adjoint reuses the
same LU factors:

```text
A^T lambda_j = (df_j/dmu)^T
df_j/dx = partial f_j/partial x|mu + lambda_j^T (db/dx - dA/dx mu)
```

The outputs are the near-field coefficients CL, CY, Cl, Cm and Cn (pressure
integration over the panels, `ventorum.panel3d.post.integrate_forces_and_moments`) and
the Trefftz induced drag CDi. Their doublet gradients are analytic. For the near-field
outputs, `dCp/dmu = 2 (V_surf . G) / V_inf^2` with `G` the sparse surface gradient
operator (`V_surf = V_onset,tangential - G mu`), and the force and moment integration is
linear in `Cp`. For CDi, the strip terms are `D'_s = -0.5 rho Gamma_s w_n,s l_s`, with
the circulation `Gamma_s = mu_up - mu_lo`, so the derivative needs both `K Gamma` and
`K^T Gamma` (`K` the wash matrix: it is not symmetric because each strip has its own
length and evaluation point; `tests/test_panel3d_adjoint.py` checks the transpose
product against an explicit matrix).

The panel coefficients do not depend on the density `rho`: the force integration
scales with `rho V_inf^2` and the coefficient divides by the same dynamic pressure
(only `Cp` enters). Every `d/drho` is therefore zero to round-off, and the result note
says so.

In free air the geometry does not move with the condition: `dA/dx = 0` and
`db/dx = -B sigma_unit dcoeffs/dx`, with the analytic derivative of the onset for
alpha, beta, V_inf and the rates. In ground effect the ground plane is normal to the
lift direction turned by the bank angle and the wake direction is the free stream
projected on it, so `A`, `B sigma` and the Trefftz factors change with alpha, beta and
h. Their derivatives are central differences of the assembly in float64 (the panel
kernels and the mesh do not change with the condition), assembled on the host for
every backend so that the precision of the production solve does not enter the
differences. The relative step is 1e-5: the truncation error falls as the square of
the step, while the round-off of a difference of float64 entries grows as eps / step
(and the LU solve of the adjoint amplifies it), so a smaller step is less accurate,
not more. The far-field switch is a non-smooth choice between the exact and the
far formula: a pair that crosses it inside the step would difference two formulas.
The near/far choice of every pair (body, mirror, ground images, wake strip panels and
their images) is therefore frozen at the base geometry on both sides of the
difference, and the derivative is the one of the selected smooth branch. The result
notes report the smallest relative distance of a pair from its switch, and warn when
it is below ten assembly steps: there a central difference of the production solve
can cross the switch and disagree with the gradient.

On a half mesh the symmetric (u, w, q) and antisymmetric (v, p, r) systems solve the
two parity parts of the doublets. The full-mesh vector is `[sym + asym, sym - asym]`,
so the two adjoint right-hand sides are the sum and the difference of the body and
mirror parts of `df/dmu`. A lateral input or output needs the antisymmetric system,
also when the base condition is symmetric (the production solve does not need it then,
and the gradient call assembles it). When the production solve of a lateral condition
uses the full-mesh sub-solver, the adjoint uses that sub-solver. At a symmetric base
condition some lateral inputs need the full mesh only in their perturbed solves, so
their residual derivative comes from the full-mesh assembly: `p` and `r` with a
reference point off the symmetry plane, in free air and in ground effect (about such
a point the roll and yaw unit onsets also hold a uniform heave `-p y_ref` and a surge
`r y_ref` [m/s], so they mix the two parities), and `beta` in ground effect (a beta
step turns both wake sheets to the same side, not as a mirror pair). The half-mesh
factors and adjoint vectors give the two parity parts, and the full-mesh residual
derivative `X` maps to them as `(X_right + X_left) / 2` and `(X_right - X_left) / 2`.
This is exact: with `T = [[I, I], [I, -I]]` the full matrix of a symmetric
configuration is `A_full = T diag(A_sym, A_asym) T / 2`, so no other factorization is
necessary. In free air the matrix does not depend on the condition and
`X = -R_full dc`, with the float64 host source sums `R_full` of the full body. In
ground effect `X` also holds the differences of the full-mesh matrix and source sums.
The other inputs keep the half-mesh path. The transposed solve
`A^T x = b` reuses the factors: `lu_solve(trans=1)` for the SciPy factors; for the torch
factors, two triangular solves with the LU data and the inverse row permutation
(`A = P L U`, so `A^T = U^T L^T P^T`), on the CPU and on the device.

The gradient call uses the direct LU in ground effect (no Krylov: the adjoint of GMRES
is not GMRES) and keeps the factors of the solve. A solve without gradients is
unchanged.

## Assumptions

* The mesh topology is fixed: spanwise stations, chordwise count and chordwise
  fractions do not change with the inputs.
* The planform input (`"planform"`, see `ventorum/sensitivity/planform.py`) refines
  this rule: the panel count, the spacing choice and the snap assignment of each
  spanwise station stay fixed, but the stations move with the parameters. A station
  snapped to a section break tracks the span fraction of its section; the control
  stations next to a moved snap are the means of their edges, as in the mesh
  builder. Where the ends of surfaces meet, the automatic spacing gives the
  strips [one width](vortex_lattice.md#strip-widths-at-a-joint), so a change of one
  span also moves the stations of the other surfaces. The derivative of the
  spacing angles comes from the width conditions (implicit function theorem).
  The end that sets the width stays the same. When two ends set the width
  together, the production result has a kink there, and the gradient keeps
  both ends. The chain rule runs through a differentiable port of the geometry
  builder: edge geometry, station rule, strip interpolation of the section
  properties, control-point fractions and automatic reference values. The port
  reproduces the numpy builder to 1e-14.
  For a symmetric surface or a mirror pair with its root on the symmetry
  plane, the port differentiates the [twist axis](vortex_lattice.md#twist-axis-at-the-symmetry-plane)
  through the distance along the span, root chord, twist, incidence and
  dihedral. The choice of a root on the plane stays fixed. A change
  that separates a joined pair changes the geometry rule.
  Each section has a fixed mean-line spline. Its spanwise interpolation weights
  depend on the section span fractions and the edge or control stations. The
  planform chain includes the averaged offsets at shared edges and the
  mean-line hinges. A change in the strip lift slope `a0` [1/rad] can also
  move the control point along the chord. For a panel of chord fraction
  `dx`, the change in control point fraction is `dxc = 0.5 dx dCLAF`.
  The derivative of `CLAF = a0 / (2 pi)` is zero outside the clamp limits.
  The mean-line height and slope thus change by `z'(xc) dxc` and
  `z''(xc) dxc` at each section before spanwise interpolation. With fixed
  control points, `dxc = 0`. The derivative of `a0` then enters the strip
  correction rows of the [vortex lattice](vortex_lattice.md).
* The station rule of the port is the rule of the mesh builder, also the limits:
  section breaks snap only when there are at most four interior sections and at
  most a third as many breaks as panels, and the automatic spacing follows the
  solver (the lifting-line rule for the linear lifting line).
* An edge on its break (a station that coincides with a section break at the base
  point) keeps the spacing rule for its control stations at the base point. Any
  nonzero change of the span fraction of that section moves the edge with the
  break, and the control stations of the two neighbour strips become the edge
  means, on both sides of the base point. The production output therefore jumps
  at the base point, and the two one-sided differences diverge as the step
  goes to zero; the central differences converge to the derivative of the
  edge-mean branch. The span-fraction gradient of that section is the
  derivative of that branch: one more adjoint pass runs on the edge-mean branch
  with its own solved state. The other gradients are the derivatives at the base
  point (their changes keep the edge on the break). A result note names the
  section, and `check_gradients` compares the component.
* A mirror pair (a surface and its `mirrored()` copy) that gives the automatic
  reference values: the gradient is per copy with the pair kept, and a joint
  change of both copies is the sum of the two gradients. A change of one copy
  alone breaks the pair detection, so the production reference values change
  and the production output jumps. A result note says so, and `check_gradients`
  skips those components with a reason. With explicit reference values there is
  no jump and every component verifies.
* A parameter change that adds, removes or moves a snap to another edge (or flips
  the automatic spacing) is skipped by `check_gradients` with a reason: the
  fixed-topology gradient has no finite-difference reference there. Wings whose
  interior sections are all kinked keep every break and verify fully.
* The sections of a surface must be ordered by span fraction (the solvers refuse
  other input); the port raises ValueError otherwise.
* The planform parameters per surface are the semi-span [m], the leading-edge
  sweep [rad], the dihedral [rad], the incidence [rad] and the position [m], and
  per section the chord [m], the twist [rad], `x_le` [m] (None when unset), `z_le`
  [m] (None when unset), the span fraction (dimensionless) and the airfoil
  incidence `alpha_L0` [rad]. The root and tip span fractions are pinned (0 and
  1). The position y of a symmetric surface must stay 0. A uniform position shift
  of a surface equals the summed node gradients of that surface, and all position
  gradients plus the reference-point gradient sum to zero (the translation rule).
* The vortex lattice and the linear lifting line are linear in the circulation; the
  nonlinear lifting line uses the Newton Jacobian at the converged state. Control
  deflections, body rates and tabulated airfoils enter as given above.
* The folded symmetric system applies only when the case is symmetric and every
  requested input and output is symmetric (no beta, phi, section or reference change,
  no lateral output). Node inputs are symmetric when every surface is symmetric: the
  inputs are the nodes of the defining half, and the other half is their mirror image.
  Else the full system is used. The y-change of the root node of a symmetric surface is
  the only node change that the fold does not cover. Its exact derivative is zero: the
  geometry with the root at y = +e is the mirror image of the geometry with the root at
  y = -e, so a symmetric output is an even function of e. The fold sets this derivative
  to zero; the full system gives zero to round-off.

## Envelope

The functions raise `GradientScopeError` (a `ValueError`) for the Fourier solver (a
closed form: central differences are the method there), for the 3D panel solver with
an input or output outside its stage (the geometry inputs, the reference values, phi,
mach, the profile drag and the vector outputs; the refusal comes before the solve),
for the input `"h"` when the condition has no height, for a nonlinear lifting-line
solve that did not converge, for the planform input with tabulated airfoils, and for the
section input (`"sections"`) when a surface has a tabulated airfoil (some of `a0`,
`alpha_L0`, `Cd0` and `Cm0` do not enter the result on a tabulated strip, so their
derivatives would be zeros without a meaning) or when all sections of a surface have a
  shape given in the chordwise vortex lattice. The lifting lines keep
  `alpha_L0` as an independent section input, also with shaped sections.
  Mean-line camber offsets carry
through the adjoint gradient chains (`nodes`, `planform`, `controls`) just like geometric
flaps. The section pitching moment $C_{m0}$ is dropped on cambered strips because the
camber line carries it. The compressibility correction
(`mach > 0`) is supported for the vortex lattice in free air; ground effect and the
lifting lines refuse it, and the `"mach"` input needs a Mach number in the condition. In
ground effect `h` is the height of the moment reference point, and the ground plane and
its images follow the inputs; a ground strike raises as in `analyze`. The derivative
of `"Cm"` with respect to `"h"` of a lifting line has the rating UNRELIABLE (see
[Height stability of the lifting lines](trust_score.md#height-stability-of-the-lifting-lines)).

The forward check and the backward-error check below describe the inviscid gradients.
The V1 viscous coupling path has its own checks: the forward output difference (limits
1e-8 in float64 and 1e-4 in float32; see "GPU and precision behaviour of the V1
adjoint" above), the conditioning of the coupling Jacobian (a reciprocal condition
number below 1e-12 is refused and below 1e-8 gives a note) and the componentwise
backward error of its production state in the lattice system of the reference copy
(see "Backward-error check of the V1 state" above).

The forward check runs at every call: the differentiated reference copy also gives the
output values. Above 1e-10 relative difference (when the gradients and the production
solve are both float64; else above 1e-4) the call raises `RuntimeError` with the names
of the outputs. CDi, CDp and CD are compared relative to their production values; a
production value of exactly zero (for example CDp with Cd0 = 0) uses the scale of the
force vector. CL and CY are components of one force vector, and
Cl, Cm and Cn of one moment vector: they are compared relative to the largest production
magnitude among the components of the same vector, because the round-off of a component
is relative to its vector (CY, Cl and Cn of a symmetric state are zero by symmetry). The
scale of the moment vector is not smaller than the scale of the force vector: the moments
of a straight wing about a point on its quarter-chord line are all at the round-off, and
without this floor their round-off gave a false mismatch. The scale of the force vector
has a floor too: the thin-airfoil lift coefficient of a 1 deg angle, 2 pi times pi/180.
The round-off of a force coefficient comes from the onset terms of the boundary
condition, so it has the scale of the lift of an angle change, also at zero lift (a
symmetric wing at alpha 0, where all force components are zero and the old scale was
zero). At the floor, the limit of the check is the lift change of an angle-of-attack
change of 1e-10 deg (float64). A case with a larger |CL| or |CY| keeps its relative
check. Very near the ground, CDi is the small difference between the part of the wake and
the part of its ground image. There the comparison of CDi can refuse a correct float32
state. Repeat such a call in float64. The
requested vector outputs (`strip_force`, `section_cl`) are compared relative to the
largest production magnitude of the array.

The forward check also checks the boundary conditions. An output can depend weakly on
one term of the boundary condition (a normal, a section `alpha_L0`, the onset of a body
rate), so the output comparison alone can miss a wrong term. The check computes the
componentwise backward error (Oettli and Prager 1964) of the production circulation
`G*` in the system of the reference copy:

```text
omega = max_i |A G* - b|_i / (s_i + 1e-4 max_k s_k),    s = E |G*| + f,    f_i = max(|b_i|, sum_k |t_ik|)
```

Here `b_i = sum_k t_ik` is the sum of the terms of row `i` (the onset terms, for example
`-V (n_x d_x + n_y d_y + n_z d_z)` of the vortex lattice, and `V alpha_L0` of the lifting
line), and `f` is the magnitude of these terms before they cancel. In free air `E` is
`|A|`. In ground effect it is the magnitude of the terms of each entry. The scale `s_i` of
a row has a floor of 1e-4 of the largest scale (see "Limits of the backward-error checks"
below). By the theorem of
Oettli and Prager (Higham 2002, theorem 7.3), the value without this floor is the smallest
`eps` for which `G*` solves a system with `|dA| <= eps E` and `|db| <= eps f`, for any non-negative
tolerance matrix `E` and vector `f` (Higham 2002, section 7.1). The rounding error of a computed sum
of terms is bounded by `gamma_m sum_k |t_ik|` (Higham 2002, lemma 3.1), not by `|b_i|`,
so the production solve and the reference copy can agree on `b_i` only to about
`u sum_k |t_ik|`. With `f = |b|`, an untwisted cambered wing at exactly
`alpha = alpha_L0` gave a backward error of order 1 for a correct state (for example
0.29 on the vortex lattice in float64), because its terms cancel and `|b|` is at the round-off; this occurs only within about 1e-10 rad of that
angle in float64. With `f = sum_k |t_ik|` the same states give 3e-16 or less. When the terms
do not cancel, `sum_k |t_ik|` is of the order of `|b_i|` and the check is as strict as
with `|b|`. For the nonlinear lifting line, the terms of a row are `|A| |G*|`, `2 |G*|`
and `c q` times the section lift. The last one includes the terms of the speed `q`, and
the terms of the section angle and of `alpha_L0` multiplied by the slope. The terms of
`wn` are `sum_k |W_k n_k|`, and those of `wa` are the same with the axis `a_s`.

For the nonlinear lifting line, `A` is the Newton Jacobian and `A G* - b` is the
residual of the section lift. Above 1e-9 (the gradients and the production solve both
float64) or 3e-2 (one of them float32) the call raises `RuntimeError`. For the
nonlinear lifting line the limit is at least 100 times the solver `tolerance`, because
the solve stops at that tolerance. The plain ratio `|A G* - b| / |b|` is not used: the
vortex-core terms of the lifting line make the entries of `A` large, and that ratio then
grows with the round-off far above the size of a real defect.

An error of column `j` of `A` has the factor `G*_j` in `omega`. So the check does not show
a wrong column whose circulation is zero (a wing at zero lift, or a fin at zero
sideslip), but the gradient uses that column. `check_gradients` compares such a gradient
with differences of the production solve. The rows of a surface almost without load
have a very small scale, and there the floor of the scale also makes the check less
strict.

In float32 the check above is coarse. The float32 data of `A` and `b` of the reference
copy have the round-off of the coordinates. On the narrow strips of a lifting line with
many strips, the backward error of a correct state is then larger than that of a small
defect. So when the gradients or the production solve are in float32, a
second check assembles `A` and `b` once in float64 from the geometry (on the device of
the gradients), only for the check, and computes `omega` of the production circulation
in this float64 system. Nothing is solved in float64: the gradients and the adjoint
solves keep their precision. The result notes give both backward errors.

This assembly stops after the system matrix and right-hand side. It skips
the load points and the Trefftz plane. It uses the compiled row backend of
the gradient call. A reference call uses the default compiled backend of
its device for this check when one is available. It keeps the PyTorch
fallback otherwise. The full PyTorch forward pass stays available
as the parity reference.

### Limits of the backward-error checks

The inviscid gradients and the V1 gradients use the same scale and the same limits in a
float64 system.

**Scale in ground effect.** An entry of `A` is the sum of two parts: the influence of the
lattice (the wing part `A_w`) and the influence of its ground image (the image part
`A_g`). Very near the ground the two parts have almost equal magnitudes and opposite
signs. The rounding error of a computed sum has a bound relative to the magnitudes of its
terms (Higham 2002, lemma 3.1), not relative to the sum. So a row of a correct float32
matrix has an error of the size `u (|A_w| + |A_g|) |G*|`, which can be much larger than
`u |A| |G*|`. The checks therefore take

```text
E = |A_w| + |A_g|
```

With the scale `|A|`, a correct float32 state very near the ground looks like the state
of a wrong matrix. The two parts come from one more assembly of the same reference copy
without the ground plane. `|A|` is never larger than `E`, so the value with `|A|` is an
upper limit of `omega`. When this value is not above the round-off floor (float32) or the
limit (float64), the call keeps it and does not assemble the parts. In free air there is
one part only.

**Floor of the row scale.** The production solve is an LU factorisation with partial
pivoting. It is stable for the system, not for each row. The computed state solves
`(A + dA) G* = b` with `|dA| <= 2 u |L| |U|` (without the factor of the dimension;
Bornemann 2005, equation 5.1). The elimination adds pivot rows to the other rows with
factors `|l_ik| <= 1`, so the round-off of a row with a large scale goes into the rows
with a small scale. The residual of a row is then bounded by the largest scale:

```text
r_i = |A G* - b|_i <= c u max_k s_k
```

The factor `c` contains the number of unknowns and the growth of the pivots in the
elimination. The growth can be large in theory and is small in practice.

In the bound of the plain backward error (with the scale `s_i` of each row), this gives
the factor `max_k s_k / min_k s_k` (Skeel 1979, theorem 4.4; Bornemann 2005, equations 6.1
and 6.2). For a wing at zero lift beside a small fin with load, this factor can be 1e7 and
more, because the wing has only the circulation that the fin induces. A correct float64
state can then be above a strict limit of the plain value. The checks therefore take

```text
s_i + phi max_k s_k,    phi = 1e-4
```

as the scale of a row. This is the backward error for the tolerance matrix
`E + phi (max_k s_k / sum_j |G*_j|)`, in which each entry can also have an equal absolute
error. The `omega` of a correct state is at most the sum of the relative error of its data
and `c u / phi`.

A float32 solve also solves its float32 matrix to about the float64 round-off. Without
section polars it uses a float64 factorisation for a small system. For a large system, and
in the viscous coupling for each size, it refines the solution of
a float32 factorisation with float64 residuals, and each refinement makes the residual of
a row smaller, also relative to its own scale (Bornemann 2005, section 7). So the solve
itself needs no higher floor. But the float32 matrix needs one in a row with a small scale.
The influence of a far vortex is the small difference between the velocities of its two
legs, and the float32 error of each leg is not relative to this difference. The error of
the row is small relative to the largest scale only.

A larger `phi` makes the check less strict in the rows with a small scale: there an error
of the reference copy is visible only above the limit times `phi max_k s_k`. Beside a very
small surface with load, the inviscid check does not see the wing at all. When a row has a
scale below `phi max_k s_k`, the gradient call gives a note. With a `phi`
ten times smaller, correct float32 states are above the limit (the values are at the
end of this section). The second value of the V1 check has no rows with a very small
scale, because its correction loads all strips.

**Limits.** By the theorem of Oettli and Prager, the `omega` of a correct state is not
larger than the relative difference between the terms of the production data and those of
the float64 data, plus the residual of the production solve. For the nonlinear lifting
line each limit is at least 100 times the solver `tolerance`, because the solve stops
there.

* A float64 production solve has the limit 1e-9. A correct state is at the float64
  round-off. The limit is much lower than the tolerance of the gradients, because very
  near the ground a small error of the image part has a large effect: there the matrix is
  the small difference of its two parts. The largest float64 round-off comes from very
  small panels far from the origin of the coordinates at a Mach number. The reference
  copy and the production solve then stretch the coordinates, and the round-off of the
  stretched coordinates is relative to the distance from the origin.
* A float32 production solve (GPU pipelines) solves its float32 matrix to far below its
  round-off with a float64 right-hand side. The error of a row of the matrix has about 16
  roundings for the induced velocity of one filament (from float64 point differences) and
  16 for the sums over the filaments, the images and the strips. With the bound `k u` for `k`
  operations (Higham 2002, lemma 3.1; `u = 2^-24`) this gives a round-off floor of 32 `u` =
  1.9e-6 for a row. A single entry can have a much larger relative error, but such an
  entry belongs to a far vortex and is small in its row. One error can be larger than this
  floor. The vector from the end of a chordwise leg to a control point is the float32
  difference of the vector from the start of the leg and the length of the leg. On a swept
  wing, the last control point of a strip can have the same `x` as the end of a leg of this
  strip. With `n_c` equal chordwise rows, its distance from this end is then
  `c / (4 n_c tan(sweep))`. So the relative error of the vector grows with
  `n_c tan(sweep)`. The limit is therefore 1e-5, above the worst case of the first table
  below. A state between the floor and the limit gets a note. The note and the refusal
  recommend to repeat the call in float64, where the state has no float32 round-off.

`validation/gradient_check_scale.py` measures both checks. No correct state of the script
is above a limit. Other correct float32 states can be: a wing at zero lift with a small fin
in sideslip can reach 1.5e-5. The call then refuses the gradient, and it passes in float64. The plain value in the table has the scale `|A| |G*| + f` of each row, without the
two parts and without the floor:

:::{include} ../_gradient_check_scale.inc
:start-after: <!-- gradient-check-correct:start -->
:end-before: <!-- gradient-check-correct:end -->
:::

For the defects, the script changes the reference copy on purpose. Some defects have one
size, for example a missing ground image. The others are a relative change of a part of the
copy. For these the script finds the largest change that passes the check: `omega` is then
just below the round-off floor (float32 without the note), or just below the limit. The
error of the gradient is the largest difference from the gradient of the correct copy,
relative to the largest derivative of each output (CL, CD and Cm):

:::{include} ../_gradient_check_scale.inc
:start-after: <!-- gradient-check-defects:start -->
:end-before: <!-- gradient-check-defects:end -->
:::

The errors hold for these states:

:::{include} ../_gradient_check_scale.inc
:start-after: <!-- gradient-check-states:start -->
:end-before: <!-- gradient-check-states:end -->
:::

They are not a bound for all states. The effect of a small defect on the gradient depends
on the state. It is largest very near the ground and for CD, because there CD is the small
difference between large parts. For the same reason a float32 gradient of CD very near the
ground is less accurate than the other float32 gradients, also with a correct copy: use
float64 there. An error in the columns of a surface without load is not in the table,
because the first check does not show it (see above).

The limits come from these values:

:::{include} ../_gradient_check_scale.inc
:start-after: <!-- gradient-check-limits:start -->
:end-before: <!-- gradient-check-limits:end -->
:::

## Implementation

* `ventorum/sensitivity/reference.py`: the differentiable copy (lattice from edge nodes,
  system rows, the nonlinear lifting-line residual and its Newton Jacobian,
  Kutta-Joukowski and leg forces with the leg rules of the loads, Trefftz drag, profile
  drag and section moment of linear and tabulated airfoils, control deflections, body
  rates, ground images, cross-surface core, axes transforms).
* `ventorum/sensitivity/adjoint.py`: `gradients`, `gradient_vjp`, `GradientResult`.
  `wrt="planform"` is refused together with `wrt="nodes"` (the same freedom); it
  always uses the full system.
* `ventorum/sensitivity/planform.py`: the differentiable port (edge geometry, station
  rule with frozen snap assignment, strip properties, fractions, automatic
  references) and the full-strip assembly maps.
* `ventorum/sensitivity/kernels.py`: the autograd functions of the kernel path, the
  backend adapters and the backend selection (`method`, the machine profile entry
  `grad_vjp`, `set_vjp_backend`).
* `ventorum/aero/vortex_vjp.py` (numpy reference of the VJP), `vortex_vjp_numba.py`,
  `vortex_vjp_cython.pyx` and `ventorum/gpu/vjp_kernels.py` (Warp, float32 and
  float64): the forward and VJP kernels.
* `ventorum/sensitivity/panel3d_adjoint.py`: the 3D panel adjoint of the flight-condition
  inputs (state partials of the near-field loads and of the Trefftz drag, the parity
  mapping, the onset derivatives, the ground assembly differences, the far-field margin
  of the validity record).
* `ventorum/panel3d/solver.py`: `transposed_lu_solve` (SciPy and torch factors, CPU and
  device) and the factor retention of a gradient call (`_keep_factors_adjoint`, which
  also forces the direct ground LU).
* `ventorum/sensitivity/check.py`: `check_gradients` with the Richardson reference
  (central differences with steps h and h/2, error estimate |FD(h) - FD(h/2)| / 3). The
  control inputs use the base step 1e-4 rad of the deflection change; the rates use
  1e-4 of the nondimensional rate (`2 V / b_ref` for p and r, `2 V / c_ref` for q).
  When a central step of a control goes past the deflection limit of 30 deg, the
  differences are one-sided, away from the limit: the second-order one-sided difference
  `(-3 f(0) + 4 f(s h) - f(2 s h)) / (2 s h)` with the same Richardson combination. When
  controls of one name are at both limits, the check raises `ValueError`. The input
  checks refuse a negative profile drag coefficient `Cd0`. When the largest central step
  of `Cd0` goes below 0 (`Cd0 - h < 0`, for example at `Cd0 = 0`), the differences of
  `Cd0` are one-sided and forward (`s = +1`), so no point is below `Cd0`. The forward
  difference has the error `-(h^2 / 3) f'''(x0) + O(h^3)`: it is of order `h^2`, as the
  central difference, so the Richardson combination and the error estimate stay the
  same. `"one_sided"` in the details gives the side.

Path of the partials: `method="auto"` (the default) takes the backend that
`set_vjp_backend` forces, else the `grad_vjp` entry of the machine profile for the
device and the size class, else the default backend of the device: Numba (then Cython,
then numpy) on the CPU, Warp on the GPU, and the PyTorch reference copy on a GPU without
Warp. `method="kernels"` takes the forced or the default compiled backend and raises
`ValueError` when the device has no compiled backend. `method="reference"` takes the
PyTorch reference copy. `GradientResult.partials` names the path and the backend that ran (for
example `"kernels:numba"` or `"reference:torch"`); `GradientResult.method` stays `"adjoint"`.
The optional Tenuon kernels of the GPU run in float64 only: float32 partials with a Tenuon
choice run on Warp or the PyTorch kernels, and a note gives the reason.

Device and precision: the gradients run on the device of the production solve (the
device selection of `ventorum.gpu`). The gradient partials and the adjoint solve use the
GPU precision setting: float32 by default (or the precision of the machine profile),
float64 when the setting selects it.
`precision_primal` is the precision of the production solve. The source terms are added
in sequence, with the coordinates in body axes: pairwise addition of the source terms,
coordinates relative to a local origin and compensated (Kahan) addition give the same
float32 accuracy within the round-off, and sequential addition is the fastest. Float32
results carry a note that names the 1e-3 gate.

`check_gradients` compares a component relatively when the error bound of its reference
(the larger of the Richardson estimate and the round-off of the differences) is at most
rtol/10 times the magnitude of the reference. The node step has two rules. For the
vortex lattice, the node step is 1e-3 of the smallest core radius of the lattice:
a larger step crosses the core-radius length scale, where the differences do not
converge. For the lifting lines, the base node step is 1e-2 of the smallest strip
width, and the check uses this step times 1, 0.3 and 0.1, as for the other inputs.
An explicit `node_step` replaces the base step of both rules. On the vortex lattice
the node directions have one step and no spread term, so their round-off
bound is also at least 6 sigma / h, where sigma is the noise level of the production
solve per output: the standard deviation of the residuals of a quadratic fit through 10
solves at a spacing of 1e-3 of the node step along the same direction. A node motion
changes the rounding of all lattice quantities, and this noise can be much larger than
the machine epsilon times the output (about 80 times on a wing and tail in ground effect
with one chordwise panel). The Richardson value has a noise of about 1.9 sigma / h.
The other inputs use a ladder of three steps (1, 0.3 and 0.1 times the base
step; the base step is 1e-4 rad for the angles, 1e-4 of the value for `V_inf`, `rho`,
`h`, `S_ref`, `b_ref` and `c_ref`, 1e-4 `c_ref` for `ref_point`, and max(1e-4 |x|, floor)
for the section properties, with a fixed floor per property); each component uses the
step with the smallest relative error bound, and the spread to the Richardson
value of the neighbour step joins the bound. Two cases have no relative scale of their
own and use the largest resolved reference of the outputs for the same input (else the
output magnitude per unit input): a component below rtol times that scale, and a zero
derivative (a reference that is zero within 10 times its error bound at every step,
for example dCL/drho). A zero derivative counts as compared only when 10 times its
error bound is below rtol times that scale; else it is skipped, with a reason. The
check fails when a component fails and when an input group has no compared component.

Before each finite-difference evaluation, `check_gradients` compares the shared-hinge
topology of the perturbed lattice with the base configuration. The adjoint gradients
with node inputs are defined at a fixed shared-hinge topology. At a joint of two surfaces
the two edges turn about one hinge axis because the lattice joins them. So a node move
does not change the topology there. At a joint of three or more surfaces only the place
of the edges links the hinges of a surface and its mirror copy. An independent node move
can separate them, and the
production lattice then loses the shared neighbor. If a perturbation changes the
shared-hinge topology, `check_gradients` raises `GradientScopeError` naming the surfaces,
the input and the step, and advises a smaller finite-difference step.

## Verification

* `tests/test_gradients_hinge_topology.py`: shared-hinge topology matching with the
  production lattice, node steps at a joint of two surfaces, `GradientScopeError` when a
  node perturbation breaks the shared hinge, passing check when topology is preserved, and
  bit-identical parity on existing fixtures.
* `tests/test_gradients.py`: forward parity to 1e-12 (float64), also with the fold in
  the production solve and in the adjoint, adjoint against Richardson references (1e-6
  float64, 1e-3 float32, node directions included), translation and rotation
  identities, agreement with `stability_derivatives`, the symmetric fold rule, the
  strip-force VJP, refusals, the on-segment pairs in float32, the chunk invariance, the
  strict forward check and the GPU device. The kernel path: gradients equal to the
  reference path to 1e-12 (float64) for all parity configurations and CPU backends, the
  float32 gate (1e-3) for each CPU backend, the Warp gradients on the GPU, the `method`
  keyword and the fold of the node inputs (equal to the full system to 1e-12).
* `tests/test_gradients_phase2.py`: controls (chordwise and section mode, also at zero
  deflection, wing and tail), body rates (vortex lattice with 1 and 4 chordwise panels,
  linear lifting line, ground effect, also at zero rates), tabulated airfoils and the
  nonlinear lifting line (linear and tabulated airfoils, with controls and rates):
  forward parity to 1e-12 (float64), Richardson checks of all requested inputs (1e-6),
  the kernel path equal to the reference path (1e-12), the float32 gate against float64
  (1e-3), the agreement with `control_derivatives` and `rate_derivatives` within their
  difference error, the Newton Jacobian against the automatic derivative of the
  residual, the PyTorch polar against scipy, the fold rule of q, p, r and the controls,
  the planform chain with deflected sections and a coincident break of the nonlinear
  lifting line, the refusals, the notes, and the GPU device (float64 to 1e-10, float32
  to 1e-3 of the CPU float64 gradients).
* `tests/test_gradient_planform.py`: port parity to 1e-14 (sections, sweep, dihedral,
  incidence, position, symmetric and mirror surfaces, section and control breaks,
  explicit `x_le`/`z_le`), Richardson checks of each planform parameter (1e-6
  float64) on the parity configurations and on wings with breaks, the translation
  identity of the position gradients, the nodes-planform refusal, the agreement of
  the airfoil incidence with the sections view, the kernel-reference agreement and
  the planform how-to example. Components whose mesh stations jump within the
  difference step are skipped with a reason. Regression tests: the lifting-line
  spacing rule on a swept cranked wing, the break-count limit, a break exactly on
  a mesh edge (the span-fraction gradient against central differences), mirror
  pairs with automatic and explicit reference values, and unordered sections.
* `tests/test_panel3d_adjoint.py`: the transposed solve against a dense solve for the
  SciPy and torch factors (and the dot-product identity), the Trefftz wash transpose
  against an explicit matrix, `check_gradients` of the panel solver in free air (full and
  half mesh), in ground effect at two heights, on a wing and tail, lateral ground
  gradients on a half mesh against full-mesh central differences (also with an
  off-plane reference point) and their symmetry zeros, free-air `p` and `r` gradients
  on a half mesh with an off-plane reference point against full-mesh central
  differences (1e-8 relative), parity pins of the ground
  longitudinal and free-air gradients (1e-12 relative; 3e-7 relative for the ground
  alpha and h derivatives, which hold the round-off of the assembly difference, and
  1e-11 for the free-air alpha and beta derivatives, which hold the round-off of a load
  difference; the test gives the derivation of both bounds), the refusals, the unchanged plain solve (factors
  still dropped), the forced direct ground LU, and the GPU float32 path against the CPU
  float64 gradients (1e-5 per component). The bounds 1e-8 of the lateral ground test,
  1e-10 of its symmetry zeros and 1e-5 of the GPU tests hold for the test wings, not in
  general: the ground derivatives with respect to alpha, beta and h hold the error of
  the assembly difference (relative step 1e-5, see the method above), and the
  documented float32 gate is 1e-3.
* `tests/test_vjp_kernels.py`: each VJP backend (numpy, Numba, Cython, Warp) against
  the PyTorch reference VJP for the products and all input gradients (1e-12 float64,
  1e-5 float32), the thread paths, the backend selection and the machine profile.
* `tests/test_mach_gradients.py`: adjoint gradients with the compressibility
  correction (vortex lattice in free air, wing and tail with sideslip, control
  and rates): `check_gradients` at Mach 0.3 and 0.6 for every supported input
  and for `"mach"` (1e-6 float64), kernel-reference parity, bit-for-bit
  equality at mach None and 0, and the scope refusals.
* The values come from `validation/run_verification.py` (unchanged by this feature).

## References

* J. R. R. A. Martins and J. T. Hwang, "Review and unification of methods for computing
  derivatives of multidisciplinary computational models", AIAA Journal 51(11), 2013,
  pp. 2582-2599.
* J. R. R. A. Martins and A. Ning, "Engineering Design Optimization", Cambridge
  University Press, 2021, ch. 6.
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001.
* J. L. Hess and A. M. O. Smith, "Calculation of potential flow about arbitrary bodies",
  Progress in Aerospace Sciences 8, 1967, pp. 1-138.
* L. Morino and C. C. Kuo, "Subsonic potential aerodynamics for complex
  configurations: a general theory", AIAA Journal 12(2), 1974, pp. 191-197.
* A. Griewank and A. Walther, "Evaluating Derivatives: Principles and Techniques of
  Algorithmic Differentiation", 2nd ed., SIAM, 2008.
* W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic
  lifting-line theory", Journal of Aircraft 37(4), 2000, pp. 662-670.
* J. Weissinger, [The Lift Distribution of Swept-Back Wings](https://ntrs.nasa.gov/citations/20030064148),
  NACA TM 1120, 1947.
* O. Cayon, M. Gaunaa and R. Schmehl,
  [Fast Aero-Structural Model of a Leading-Edge Inflatable Kite](https://doi.org/10.3390/en16073061),
  Energies 16, 3061, 2023.
* H. Glauert, "The Elements of Aerofoil and Airscrew Theory", Cambridge University
  Press, 1926.
* H. Glauert, "The Effect of Compressibility on the Lift of an Aerofoil",
  Proceedings of the Royal Society of London, Series A, 118, 1928, pp. 113-119.
* F. N. Fritsch and R. E. Carlson, "Monotone piecewise cubic interpolation", SIAM
  Journal on Numerical Analysis 17(2), 1980, pp. 238-246.
* M. Drela, "Flight Vehicle Aerodynamics", MIT Press, 2014.
* W. Oettli and W. Prager, "Compatibility of approximate solution of linear equations
  with given error bounds for coefficients and right-hand sides", Numerische Mathematik
  6, 1964, pp. 405-409.
* N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002,
  lemma 3.1 and theorem 7.3.
* R. D. Skeel, "Scaling for numerical stability in Gaussian elimination", Journal of the
  ACM 26(3), 1979, pp. 494-526.
* F. Bornemann, "A model for understanding numerical stability", 2005,
  [arXiv:math/0503100](https://arxiv.org/abs/math/0503100).
