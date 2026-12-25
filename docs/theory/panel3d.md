# Ventorum-3DP Potential Flow Panel Solver

This document describes the theory, boundary conditions, wake model, unit-onset superposition, and post-processing of the three-dimensional source-doublet panel solver in Ventorum-3DP.

## Overview

Section coordinates must use counterclockwise Selig order and unit chord,
with the leading-edge reference at (0, 0) and the trailing-edge midpoint
at (1, 0). Clockwise sections raise
`InputError` before the panel mesh is built. A half aircraft mesh requires
every surface to be symmetric; a one-sided surface raises `InputError`.

The reported strip induced angle is the local geometric angle minus the
effective angle. The geometric angle uses the strip chord direction and
normal. With body rates it uses the onset at the strip three-quarter chord,
as the lattice strip output does. Incidence and twist are included.

The strip span axis is the unit vector along the cross product of the
strip normal and the chord direction. The section lift on a fin or an
inclined strip is the pressure force in the section plane normal to the
quarter-chord onset (Katz and Plotkin, 2001). The strip pitch moment is
the moment about the span axis through the quarter chord. The stall
check uses this section lift coefficient and its effective angle.
Strips whose span axis is +y keep the aircraft lift direction. A swept wing with twist or incidence has slightly tilted span axes, so its strips use the strip frame; the effect is small (about 0.5 % at the tip without body rates).

Ventorum-3DP solves the steady, incompressible, inviscid potential flow around arbitrary three-dimensional lifting configurations and non-lifting bodies. The method discretizes the surface into planar quadrilateral and triangular panels. Each body panel carries a constant source distribution of strength $\sigma$ and a constant doublet distribution of strength $\mu$.

The total velocity potential $\Phi$ in the fluid is the sum of the onset potential $\Phi_{\infty}$ and the perturbation potential $\phi$:

$$\Phi(\mathbf{x}) = \Phi_{\infty}(\mathbf{x}) + \phi(\mathbf{x})$$

The perturbation potential satisfies Laplace's equation in the fluid domain:

$$\nabla^2 \phi = 0$$

## Formulation and Boundary Conditions

Ventorum-3DP uses the internal Dirichlet boundary condition introduced by Morino and Kuo (1974). A fictitious flow field is defined inside the closed body. The internal perturbation potential is set to zero throughout the interior:

$$\phi_{\text{int}}(\mathbf{x}) = 0$$

By Green's third identity, the perturbation potential at an interior point $\mathbf{x}_{\text{int}}$ approaches the internal boundary:

$$\phi_{\text{int}}(\mathbf{x}_i) = \sum_{j=1}^{N} \mu_j C_{ij} + \sum_{k=1}^{N_w} \mu_{w, k} C_{ik}^w + \sum_{j=1}^{N} \sigma_j B_{ij} = 0$$

where:
* $C_{ij}$ is the doublet influence coefficient of body panel $j$ on collocation point $i$.
* $C_{ik}^w$ is the doublet influence coefficient of wake panel $k$ on collocation point $i$.
* $B_{ij}$ is the source influence coefficient of body panel $j$ on collocation point $i$.
* $N$ is the total number of body panels.
* $N_w$ is the total number of wake panels.

### Collocation Points and Self-Influence

The collocation point of each panel is placed at the mean of its corner points (the area centroid for a parallelogram) $\mathbf{c}_i$. The evaluation from the interior side of the panel gives the self-influence term for a unit doublet:

$$C_{ii} = +\frac{1}{2}$$

Source panels exhibit continuous potential across the surface, giving a smooth self-influence integral:

$$B_{ii} = \int_{S_i} -\frac{1}{4\pi \|\mathbf{c}_i - \mathbf{x}'\|} \, dS'$$

#### On-plane limit of the influence kernels

Let $z$ be the signed height of the target above the panel plane in m.
Let $d$ be the distance in m from its projection to the nearest active
edge. Use the perpendicular distance if the foot lies on the segment.
Otherwise use the distance to the nearer endpoint. Ignore the zero-length
edge of a triangle.

[Hess and Smith (1967), equations 4.4.11 to 4.4.20](https://doi.org/10.1016/0376-0421(67)90003-6)
use local edge coordinates and give the limiting normal influence.
[Maskew (1987), NASA CR-4023, section 3.2.1.1](https://ntrs.nasa.gov/api/citations/19900004884/downloads/19900004884.pdf#page=49)
gives the near-field doublet expression and its limits as the height
tends to zero. See also Katz and Plotkin (2001) on
[constant-strength panels](https://doi.org/10.1017/CBO9780511810329.012)
and the [internal Dirichlet condition](https://doi.org/10.1017/CBO9780511810329.013).
For the body-side limit Ventorum uses the in-plane angle divided by
$4\pi$. This gives $1/2$ inside, $1/4$ on an edge, $\theta/(4\pi)$
at a corner of interior angle $\theta$ in rad, and zero outside.

Ventorum uses the following numerical test for this limit. Write $A$
for projected area in m$^2$, $D$ for diameter in m and $\epsilon_p$
for machine epsilon at precision $p$. The float64 band has half-width
$t_{64}=32\epsilon_{64}(D+\|\mathbf c\|)$ in m.

For float32 inputs or arithmetic, the developer path uses

$$
f = \max\left(t_{64},\;2\epsilon_{32}
       \sum_{i=1}^{3}|n_i|\max_k |p_{ki}|\right),\qquad
t_{32} = \max\left(f,\;32\epsilon_{32}\min(A/D,d)\right).
$$

Here $n_i$ is a component of the unit normal and $p_{ki}$ is the
corresponding coordinate of corner $k$ in m. The floor $f$ allows for
rounding of both the target and the panel in the normal direction.
It protects the self term when the target and corners round separately.
The length $A/D$ approaches the width of a long rectangular wake panel.
Near an edge, the angle changes on the scale $|z|/d$. The factor $d$
limits the error of replacing that angle by its plane value.
These factors are Ventorum choices.

For $|z|\le t_p$ the kernel uses the body-side limit. Otherwise it
evaluates the solid angle at the signed height.

For the float32 band, all backends transform the target and the
projected corners to the panel frame in float64. This preserves a
resolved displacement when the centroid lies between float32 values.
Only the height floor uses absolute positions. The in-plane tests use
differences from the panel centroid $\mathbf c$.
The floor is $f=2\varepsilon\sum_i |n_i|\max_k |p_{ki}|$ in m, with
$\varepsilon$ the float32 machine epsilon, $\mathbf n$ the unit normal
and $\mathbf p_k$ the corners. It weights the largest absolute corner
coordinate on each axis by the matching normal component. Thus, when the
normal lies on a coordinate axis, the band does not change when the panel
and the target move in the panel plane, and it changes when they move
along the normal. For an inclined panel, a move in the panel plane also
changes the absolute coordinates on the axes that the normal has
components on, so the band changes too.

Let $s_i=\max_k |p'_{ki}-c_i|$ in m, where $\mathbf p'_k$ is a
projected corner. The band test uses $\max_i s_i$ as the coordinate
scale in the repeated-corner test. A large translation along a long
edge must not remove a short edge from the angle sum.

Test for a vertex first. Both in-plane coordinate differences from
that vertex must be at most $v=32\epsilon_{64}D$ in m. This test is
independent of the uncertainty perpendicular to a side.

Let $\mathbf l,\mathbf m$ be the local unit axes. For an active side
with local components $(\Delta x,\Delta y)$ in m and length $L$ in m,
let $\mathbf q=\Delta x\,\mathbf m-\Delta y\,\mathbf l$.
Let $I$ contain the coordinate indices for which the projected ends
of the side differ. A constant coordinate along the side has no
rounding spread. For the vectors $\mathbf a,\mathbf b$ from the
projected target to the two ends, use the straight-edge limit when

$$
\mathbf a\cdot\mathbf b\le 0,\qquad
|\mathbf a\times\mathbf b|\le
\max\left(vL,\;K\epsilon_{32}\sum_{i\in I}|q_i|s_i\right).
$$

The cross product bound has units of m$^2$. Ventorum uses $K=2$.
It uses $K=32$ within $32\epsilon_{32}D$ in m of the midpoint on
both local axes. This allows for independent rounding of the midpoint
and both ends of an inclined side. A small perpendicular offset in
this range can be indistinguishable from rounding. The wider bound
does not affect the vertex test or the height band. On a straight
edge use $\pi$ rad directly.

For the doublet velocity the CPU kernels retain the vortex segment
cutoff $32\epsilon_p(D+\|\mathbf c\|)$ in m. They omit the singular
segment and keep the finite contributions from the other segments.

Rounding can erase a displacement on input or during the change of frame.
Float32 assembly remains restricted to developer tests. The solver uses
float64 assembly even when it factors the matrix in float32.

For the source integral a short edge of a long panel can give two nearly
equal logarithms. Let $r_a$ and $r_b$ be the distances to its endpoints
and $\ell$ its length, all in m. Write
$2s=(r_a+r_b)^2-\ell^2$ in m$^2$. The float32 GPU kernels evaluate
the logarithm in Hess and Smith (1967), equation 4.4.15, as

$$
\log\frac{r_a+r_b+\ell}{r_a+r_b-\ell}
=\log(1+u),\qquad u=\ell(r_a+r_b+\ell)/s.
$$

PyTorch uses `log1p`. In Warp, let $v$ be the rounded sum $1+u$.
Use $u$ when $v=1$. Otherwise multiply $\log(v)$ by $u/(v-1)$
to correct for the rounding of the small increment.

### Far-Field Influence

When a target is more than `far_ratio` panel diameters (default 6) from the area centroid of a panel, the influence of that panel comes from a multipole expansion about its area centroid instead of the exact integrals. The expansion keeps the area and the second moments of area of the panel (a Cartesian multipole expansion, Jackson 1999, section 4.1). Its relative error is $O((D / r)^3)$ for a general quadrilateral and $O((D / r)^4)$ for a parallelogram, with $D$ the panel diameter and $r$ the distance. The point source and point doublet alone have a relative error $O((D / r)^2)$, and $O(D / r)$ about the corner mean of a quadrilateral that is not a parallelogram; with them the lift did not converge with spanwise refinement. The collocation point stays at the corner mean. With `far_ratio = inf` the solver uses the exact integrals everywhere. The formulas and the error table are in the influence-kernel section of the [Ventorum-3DP chapter](ventorum_3dp.md). With the default ratio 6 the largest relative differences to exact integration on the accuracy test set (AR 4, 8 and 16; NACA 0012 and 2412; 4 deg; free air and h/c 0.2 and 0.1; 20 to 160 spanwise panels; 40 chordwise panels) are 0.029 % in CL, 0.092 % in Cm and 0.031 % in CDi. The table gives the four measured ratios:

| `far_ratio` | largest CL | largest Cm | largest CDi |
| --- | --- | --- | --- |
| 5 | 0.071 % | 0.273 % | 0.074 % |
| 6 (default) | 0.029 % | 0.092 % | 0.031 % |
| 7 | 0.011 % | 0.036 % | 0.012 % |
| 8 | 0.005 % | 0.015 % | 0.005 % |

Ratio 5 fails the 0.2 % rule in Cm (the free-air Cm of the AR 8 wing at 160 spanwise panels); 6, 7 and 8 meet it. `tests/test_panel3d_far_field.py` holds the rule.

### Known Source Strengths

The external Neumann boundary condition requires zero normal velocity through the impermeable surface:

$$\nabla \Phi \cdot \hat{\mathbf{n}} = 0 \implies \frac{\partial \phi}{\partial n} = -\mathbf{V}_{\text{onset}} \cdot \hat{\mathbf{n}}$$

Because $\phi_{\text{int}} = 0$, the jump in normal velocity across the boundary equals the source strength:

$$\sigma_j = \left(\frac{\partial \phi}{\partial n}\right)_{\text{ext}} - \left(\frac{\partial \phi}{\partial n}\right)_{\text{int}} = -\mathbf{V}_{\text{onset}}(\mathbf{c}_j) \cdot \hat{\mathbf{n}}_j$$

The source strengths are known directly from the onset flow and surface geometry.

## Wake Model and Kutta Condition

### Wake Geometry

This section describes the default rigid wake. The low-level solver
also has an [experimental relaxed wake](#experimental-relaxed-wake).

Each lifting surface sheds a flat vortex sheet from its trailing edge. The wake is discretized into strips of quadrilateral panels, one strip per trailing-edge panel pair. Each strip contains $n_{\text{wake}}$ panels ($n_{\text{wake}} = 1$ by default). The default wake length is 50 times the largest streamwise chord of the mesh: the largest x extent of a section, where a section is the set of nodes of one component in the station plane of a trailing-edge node (`ventorum.panel3d.wake.largest_streamwise_chord`). A node is in the station plane when its distance from the plane is at most a quarter of the width of the wake strip; this band is a code setting, not from a source. Without wake edges, or when no section is found, the chord is the x extent of the mesh. The option `wake_length` sets another length in m.

The aircraft solver checks the resolved length against the automatic
span of the main surface. A user reference span does not change the
check. Below two spans the solver adds a trust note without a penalty.
Below half a span it raises `InputError`. These are method limits for
the finite wake. A short wake can reduce lift and induced drag.

In free air the wake follows the body $+x$ axis. It does not rotate with angle of attack $\alpha$ or sideslip angle $\beta$, so the aerodynamic influence matrix does not depend on the flight condition and one factorization serves a whole sweep. The free-air wake does not turn with the free stream, so the Trefftz plane is normal to the body $x$ axis. The far-field drag is then the induced force along the body $x$ axis, not along the free stream. Its relative difference to the drag of a wake along the free stream is of order $\sin^2 \alpha$ (an estimate, not a measured value: about 1 % of $C_{D_i}$ at $\alpha = 6$ deg and 7 % at 15 deg). The solver has no option for a free-stream wake in free air.

In ground effect the wake follows the free stream, parallel to the ground (owner decision). The matrix depends on the attitude in ground effect anyway (see below), so this costs no extra factorization, and no wake panel goes below the ground plane: every wake panel keeps the height of its trailing edge. With an explicit ground plane that is not parallel to the free stream, the wake follows the projection of the free stream on the ground plane. The solver checks that the body and the wake stay above the ground. Far from the ground the image solve therefore tends to a free-air solve with a free-stream wake, not to the body-axis free-air solve; the difference is the effect of the wake direction.

### Wake Through Another Surface

The wake is a rigid flat sheet of constant doublet strength. It does not deflect around a surface behind it. When the wake of one surface passes through another closed surface (for example a tandem wing at the height of the front wing), the potential of the sheet jumps by the wake strength inside that surface. The internal Dirichlet condition (zero perturbation potential inside each body) then has no solution, and the discrete system gives loads that are wrong by orders of magnitude and change sign with the mesh. A wake that passes near a surface without touching it is not a problem: the potential of the sheet is continuous on each side of the sheet.

For each configuration (the free-air wake, and each attitude in ground effect) the solver therefore checks the wake of each component against the panels of the other components (`ventorum.panel3d.wake.check_wake_crossing`). A panel edge that touches or crosses a wake panel (tolerance $10^{-9}$ times the mesh size) makes the solver raise `ValidityError`. The check does not use a margin around the sheet, because tandem wings with the wake below the rear wing by much less than one panel size gave the same lift as with a larger gap (`tests/test_panel3d_wake_crossing.py`). In ground effect the wake follows the free stream, so the same geometry can pass at one angle of attack and be refused at another.

### Experimental relaxed wake

`PanelSolver.solve_relaxed` solves one steady inviscid condition.
The initial sheet is the rigid wake. The method follows B. Maskew,
[*Program VSAERO Theory Document*, NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
(1987), section 3.5. Each update aligns wake edges with the local flow.
Ventorum uses a midpoint velocity for each interval and updates all
lines together. The trailing edge stays fixed. Adjacent strips share
one path at a common node.

Use an incompressible condition with `mach=None` or `mach=0`. In
ground effect the plane is fixed in the body frame. The free stream
must be tangent to it. Any angular velocity must be parallel to its
normal. These conditions make the normal onset velocity zero at
every point on the plane. The images cancel only the normal velocity
from the body and wake. The solver checks both conditions for an
explicit plane and for a plane set by height. It refuses an incompatible
onset before it solves the initial sheet.

Let $d$ be the unit direction of the initial wake. The axial interval
is $s=L/n_{\rm wake}$ in m. The solver splits each quadrilateral along
the diagonal from corner zero to corner two. This keeps the edges of
the doublet sheet connected when a face twists. Each triangle carries
the strip strength. For each shape the solver assembles the new strip
columns and factors the system again. It applies the Morino condition
or closes the pressure condition below. The corrected pressure wake
strengths enter both the velocity and the exit calculation.

At each streamwise edge midpoint the velocity $V_i$ in m/s is the
sum of onset, body source, body doublet and wake doublet velocities.
In ground effect each source and doublet also has a reflected panel.
The solver reflects the current sheet and reverses its corner order.
It retains equal strengths. J. Katz and A. Plotkin,
[*Low-Speed Aerodynamics*](https://doi.org/10.1017/CBO9780511810329)
(2001), derive the equivalent vortex ring of a constant doublet panel
in section 10.4.3 and give the ring sum in section 10.4.6.
The midpoint and the finite part on an edge are numerical choices
in Ventorum. The finite part excludes the singular segment at the
midpoint. The other segments of that line still induce velocity.
The two rings on an internal diagonal cancel there. This treatment
adds no viscous core. Close passes can give large velocities.

For each line, let $X_i$ denote its nodes in m, starting at the pinned
node $X_0$. Form the dimensionless slope error

$$e_i = \frac{V_i}{V_i\cdot d} - \frac{X_{i+1}-X_i}{s}.$$

The undamped correction is $D_j=s\sum_{i<j}e_i$ in m. The next
trial uses $X_j + D_j/2$. The residual is the larger of the maximum
$\|e_i\|$ and the maximum $\|D_j\|/c_{\rm ref}$ over all lines.
The stopping limit is `tol` (default $10^{-5}$). The default cap is
200 updates. These are numerical controls. A small residual measures
edge alignment only. It gives no bound on the velocity normal to a
face interior or on the error in a load.

The solver checks both directions of edge against triangle contact
on each trial, including the shedding body. It excludes a narrow band
at the pinned edge. It checks ground clearance at every corner.
The checks apply to the discrete sheets. They do not certify the
motion between trials or detect all wake self-intersections.
A failed trial leaves the last solved sheet and its loads together.
The result includes a warning and a trust note. An invalid initial
sheet or a refused initial pressure solution has no previous solution.
The solver then raises the corresponding exception.

The Trefftz calculation uses the displaced strip ends at the last row
and the initial plane normal $d$. Connectivity sets the circulation
sign even when a tip rolls past vertical. The signed `state.exit_trace`
has no faces. If the sign requires an exchange of endpoints, the
control fraction changes from $f$ to $1-f$ to keep the same point.
Use `state.wake` only for plotting. The rigid rule infers orientation
from the first face and the exit tangent. It can reverse a rolled strip.

The relaxed wake is an experimental sensitivity tool. The size and
sometimes the sign of a load change depend on where the sheet ends.
The exit estimate assumes parallel downstream filaments. The exit
drag is too sensitive for design ranking. The pressure integral uses
the real body panels. Compare both estimates under independent mesh
and wake refinement. A closed wake iteration does not establish an
accuracy gain.

### Morino Kutta Condition

The Kutta condition enforces finite velocity at the trailing edge. In the Morino potential formulation, this condition sets the doublet strength of each wake strip $\mu_w$ equal to the difference between the upper and lower surface doublet strengths at the trailing edge:

$$\mu_w = \mu_{\text{upper}} - \mu_{\text{lower}}$$

All panels along the same streamwise wake strip carry this identical doublet strength $\mu_w$.

Substituting the Kutta condition into the boundary integral equation incorporates the wake influence directly into the body doublet influence matrix:

$$A_{ij} = C_{ij} + \sum_{s \in \mathcal{W}_j} \pm C_{i, s}^w$$

where $+C_{i, s}^w$ adds to the upper trailing-edge panel column and $-C_{i, s}^w$ adds to the lower trailing-edge panel column. The final linear system is:

$$\mathbf{A} \boldsymbol{\mu} = -\mathbf{B} \boldsymbol{\sigma}$$

### Pressure Kutta Condition

The Morino condition can leave a pressure jump at a thick trailing edge. The option `kutta="pressure"` in `PanelSolver` adjusts the wake strip strengths to give equal pressure for the edge-reconstructed trailing-edge velocity at a common edge. The default `kutta="morino"` keeps the linear result.

The mesh sets the formulation for all flight conditions. If any shedding pair has separate corners, as on a solid base (`trailing_edge="base"`), the solver uses independent panel gradients on the entire mesh. The wake correction and the pressure test still apply. The two reported jumps then measure the same quantity. Use a solid base only for comparisons. The two corner flows are singular under refinement. See [Section resampling](#section-resampling).

The unknowns are the wake strip strength corrections $\delta_s$. The residual at each trailing-edge panel pair is the pressure jump:

$$R_s = C_{p, \text{upper}(s)} - C_{p, \text{lower}(s)}$$

The iteration starts from the Morino solution ($\boldsymbol{\delta} = 0$). Each Newton step solves:

$$\mathbf{J} \, \Delta\boldsymbol{\delta} = -\mathbf{R}$$

Each wake strength enters the solved linear system on the right-hand side only. The sensitivity of the body doublets to correction $t$ reuses the factored body matrix with one triangular solve per wake strip:

$$\mathbf{z}_t = \mathbf{A}^{-1} (-\mathbf{D}_{:, t})$$

where $\mathbf{D}_{:, t}$ sums the wake doublet influences of strip $t$ (and of its images). The surface pressure depends on the square of the surface speed, so the Jacobian entry uses the current surface velocity $\mathbf{V}_i$ and the surface gradient $\mathbf{g}_{t, i}$ of the sensitivity:

$$J_{s, t} = \frac{2 \left( \mathbf{V}_{\text{upper}(s)} \cdot \mathbf{g}_{t, \text{upper}(s)} - \mathbf{V}_{\text{lower}(s)} \cdot \mathbf{g}_{t, \text{lower}(s)} \right)}{V_{\infty}^2}$$

One sparse product gives the ordinary gradient of all sensitivity columns. At a common edge the fit below gives the $\mathbf{g}_t$ used in the Jacobian. The solver uses the iterative pressure condition of Kinnas and Hsin (1992). It computes the exact Jacobian at each step. The inviscid solver allows 20 Newton steps. The ordinary panel iteration tries up to five halvings before it takes the full step. The common-edge iteration allows ten halvings and accepts only a decrease in $\max |R_s|$. The convergence test is $\max |R_s| < 10^{-6}$. Within the same budget the common-edge iteration can reduce the residual further to below $10^{-10}$ to resolve small differences in the wake response. It keeps a closed root if no further step improves it.

(pressure-closure-at-a-wing-tip)=

#### Pressure closure at a wing tip

The crossflow can be large near the end of the trailing edge. Chouliaras, Kaklis, Kostas, Ginnis and Politis (2021) discuss the tip singularity. The reference to section 4.2 has not been verified. The pressure jump contains the difference of two squared crossflow speeds. The two independent panel gradients can give a stationary pressure residual away from zero. A smaller Newton step alone cannot remove this error. Ground images and the change in wake direction can move a strip into this regime.

At a common edge the solver starts at Morino and uses an auxiliary edge potential following Neil Bose (1994). The three-dimensional extension and the choice of side below are Ventorum's own. The construction retains the velocity along the edge on each side and solves the full nonlinear pressure condition.

Let $\mathbf r_i$ point from panel centroid $i$ to the common edge midpoint [m]. The linear estimate of the doublet there is $\mu_i+\mathbf r_i\cdot\mathbf g_i$, where $\mathbf g_i=\nabla_s\mu_i$ [m/s]. The wake strength is $\mu_u-\mu_l+\delta_s$ [m$^2$/s]. Thus the missing jump in the edge estimates is

$$e_s=\delta_s-\mathbf r_u\cdot\mathbf g_u+\mathbf r_l\cdot\mathbf g_l.$$

Let $\mathbf t_i$ be the unit vector in the panel plane, perpendicular to the edge and towards it. Select one panel $i$ of the pair and use

$$\mathbf g_i^*=\mathbf g_i+\epsilon_i\,\mathbf t_i\,\frac{e_s}{\mathbf t_i\cdot\mathbf r_i},
\qquad \epsilon_u=+1,\quad \epsilon_l=-1.$$

The edge estimates now differ by exactly the wake strength. To select the panel, set the transverse speed to zero in Bernoulli's equation on each side at Morino. This gives the largest attainable $C_p$ for each fixed along-edge speed. Adjust the side with the larger maximum. It can match the other pressure with a real transverse speed at the initial state. Keep this choice fixed during Newton iteration. For Jacobian column $t$, apply the same formula to the gradients of $\mathbf z_t$ with $\partial\delta_s/\partial\delta_t$ equal to the identity matrix entry. The viscous strip coupling applies the same fit to the gradients of its incidence columns, with zero direct wake correction. It then adds the tangential onset change. The returned velocities, pressures and integrated loads use the fit.

(choice-of-the-outflow-root)=

#### Choice of the outflow root

Let $u=\mathbf V_i\cdot\mathbf t_i$ [m/s] on the selected side and let $a$ [m$^2$/s$^2$] be the squared transverse speed required for equal pressure. Bernoulli's equation gives

$$R_s=\epsilon_i(a-u^2)/V_\infty^2,\qquad
a=u^2+\epsilon_i V_\infty^2 R_s.$$

The second expression includes the other velocity components and the body-rate term through $R_s$. For $a>0$ the pressure equation admits both signs of $u$. With $a$ fixed the Newton correction $(a-u^2)/(2u)$ exceeds the current positive speed when $a>3u^2$. Near zero the pressure derivative can vanish or change sign as the opposite velocity changes.

Ventorum uses the outgoing root for the Newton row when $a>0$ and either $u\leq 0$ or $a>3u^2$. For any wake or incidence unknown $x$ the dimensionless row and its derivative are

$$F_s=\frac{\sqrt a-u}{V_\infty},\qquad
\partial_x F_s=\frac{1}{V_\infty}\left(
\frac{2u\,\partial_x u + \epsilon_i V_\infty^2\,\partial_x R_s}{2\sqrt a}
-\partial_x u\right).$$

The other rows keep the pressure equation. This includes $a\leq 0$, where the positive root has no finite real derivative. The fit and its selected side stay fixed. Both the inviscid and viscous line searches and convergence tests use the actual pressure jump.

The result gives the maximum absolute jump with this fit in `kutta_residual`. The solver also evaluates the ordinary panel gradients at the corrected doublets. Their maximum absolute pressure jump is `kutta_panel_residual`. It can remain large. The trust note gives this value and recommends a mesh check.

The outflow test checks $\mathbf V_i\cdot\mathbf t_i>0$ on both sides of each full-wake strip. The opposite side can still have reverse flow. A closed root with reverse flow or stagnation keeps its loads. The trust warning lists the affected zero-based strip indices in `reverse_flow_strips`. The rating falls one level unless it is already UNRELIABLE. If the pressure equation does not close, the solver refuses the condition. Failure on a mesh does not prove that the continuous problem has no solution.

With symmetry folding the residual uses the strips of the full wake:
* Symmetric condition on a half mesh: one correction per right strip, which also applies to its mirror strip; the sensitivities come from the symmetric system.
* Asymmetric condition (sideslip, roll rate, yaw rate) on a half mesh: one correction per strip of the full wake. A correction on one side is half a symmetric and half an antisymmetric correction, so its sensitivity is $\frac{1}{2}(\mathbf{z}^{\text{sym}}_t \pm \mathbf{z}^{\text{asym}}_t)$ on the two halves. The symmetric and the antisymmetric factorizations are reused; no new factorization is needed.

The Trefftz drag of a pressure Kutta result uses the corrected wake strengths $\mu_w = \mu_{\text{upper}} - \mu_{\text{lower}} + \delta_s$.

### Section resampling

The section coordinates specify a unit chord. The mesh builder splits the outline at its minimum $x$.
It keeps the given reference frame and the two trailing-edge points. The upper and lower sides have independent fits.
At a rounded nose, the ordinate varies approximately as the square root of the distance aft of the nose.
Linear interpolation in $x$ replaces this part of the section by a wedge.

Ventorum uses the magnitude of the square-root coordinate of
[Heletkanycz, Coder and Thurman (2025), equation 10](https://ntrs.nasa.gov/citations/20250003963)
on each rounded side, $t=\sqrt{x-x_{\min}}$ in chord units.
It predicts the first interior ordinate from the nose and the next interior point.
It uses $t$ only if a line in $t$ predicts that ordinate more closely than a line in $x$.
The first one or two turns of a wedge can also satisfy this test.
If two successive segments just after either turn have the same slope in $x$ to within $10^{-12}$,
the builder uses $x$ to keep the straight face and the finite nose slope.
This local test cannot always distinguish an intentional corner from a poorly sampled curve.
With fewer than four points on a side, it keeps the segments on that side.
For a vertical edge or a reversal in $x$ on a side, that side keeps the previous polygon interpolation.
The other side keeps its fit.

On each smooth run a cubic spline gives the knot derivatives.
The Hermite fit limits each derivative to the interval between zero and three times each adjacent secant slope.
This is a sufficient monotonicity condition from
[Fritsch and Carlson (1980)](https://doi.org/10.1137/0717021).
Thus the ordinate stays between its two input values.
The builder splits the fit where an absolute second divided difference exceeds each neighbour by a factor of four.
It also splits at two adjacent knots if both differences exceed the two outside neighbours by this factor.
At either end it compares with the one available neighbour.
At a rounded nose it keeps the first interior knot smooth.
On a cambered section the sampled minimum can shift the origin of $t$ and give a large first difference.
A cut also needs a change of the secant slope $dy/dx$ above $10^{-2}$ at the knot.
Near an inflection of a smooth side the neighbours are almost straight, and a small turn can pass the ratio test.
These geometric tests are Ventorum choices.
The control builder inserts the hinge before deflection and keeps its corner.
The trailing-edge closure follows resampling.

### Chordwise resolution of a rounded nose

Flat panels need closer spacing where the surface turns rapidly.
See [J. L. Hess (1990)](https://doi.org/10.1146/annurev.fl.22.010190.001351) for a review of panel methods.
[B. Maskew (1987), NASA CR-4023, figure 22](https://ntrs.nasa.gov/api/citations/19900004884/downloads/19900004884.pdf)
shows how the local panel density affects pressure near the leading edge of a thin swept wing.
The full cosine spacing of [J. Katz and A. Plotkin (2001), chapter 11](https://www.cambridge.org/core/books/lowspeed-aerodynamics/077FAF851C4582F1B7593809752C44AE)
puts node $j$ at $x_j/c=\sin^2(j\pi/(2n))$ for $n$ panels per side.

Let $r=r_{\mathrm{LE}}/c$ be the fitted radius in chord units.
Ventorum uses the three rows of the swept-root gradient as a guide to the local mesh density.
For a refinement study, fit **three complete chordwise intervals per side** within one radius.
This is a Ventorum choice. It puts even the aft end of the third interval inside the radius,
whereas the gradient uses the midpoint of each root edge and a radius from the mesh.
The lowest cosine count that gives $x_3/c \le r$ is

$$n_*=\left\lceil\frac{3\pi}{2\arcsin\sqrt{\min(r,1)}}\right\rceil.$$

The trust note uses the largest count from the input sections.
It omits radii below the fit distance of 0.001 chord because a sharp wedge can give such an estimate.
It gives the count when it exceeds the default of 40 or when the swept-root offset warning applies.
The advice depends on the geometry. It stays visible during refinement.
It changes neither the mesh nor the score for integrated loads.

#### Chordwise refinement at fixed probes

The wing has a chord of 1 m, a semi-span of 2.5 m and 16 cosine strips per semi-span.
The free stream is 30 m/s at 4 and 10 deg incidence. The sections have 161 input points.
The calculation uses the Morino condition and the root quarter chord for the moment.
At the centre of the first strip, interpolate $C_p$ linearly in $\sqrt{x/c}$ between panel centres
on each side. Use local $x/c$ of 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075 and 0.1.

All differences use 160 cosine panels per side at the same span resolution as the reference.
The Cp columns give the RMS difference over both sides, all probes and both incidences.
The last three columns give the largest absolute changes over the two incidences
from $n_*$ to 160 panels. Induced drag comes from the Trefftz plane.

| NACA | Sweep (deg) | $r$ | $n_*$ | Cp at 40 | Cp at $n_*$ | Cp at 128 | $\Delta C_L$ | $\Delta C_m$ | $\Delta C_{Di}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0006 | 0 | 0.00386 | 76 | 0.3266 | 0.0730 | 0.0124 | 0.001937 | 0.000674 | 0.000202 |
| 0006 | 45 | 0.00386 | 76 | 0.1002 | 0.0808 | 0.0509 | 0.001877 | 0.002670 | 0.000172 |
| 0009 | 0 | 0.00869 | 51 | 0.1769 | 0.1108 | 0.0040 | 0.004383 | 0.001403 | 0.000462 |
| 0009 | 45 | 0.00869 | 51 | 0.0675 | 0.0697 | 0.0314 | 0.004365 | 0.006242 | 0.000412 |
| 0012 | 0 | 0.01544 | 38 | 0.1237 | 0.1352 | 0.0030 | 0.007563 | 0.002263 | 0.000802 |
| 0012 | 45 | 0.01544 | 38 | 0.0333 | 0.0357 | 0.0066 | 0.007671 | 0.010955 | 0.000742 |
| 2412 | 0 | 0.01624 | 37 | 0.0943 | 0.1080 | 0.0352 | 0.011509 | 0.003602 | 0.001526 |
| 2412 | 45 | 0.01624 | 37 | 0.0641 | 0.0660 | 0.0189 | 0.011166 | 0.016193 | 0.001335 |

The reference still has discretization error. The geometric count starts a convergence check.
For example, the swept NACA 0009 has a slightly larger pressure difference at the recommended
count than at the default. Further refinement reduces that difference.
On a swept wing, check the root strip width separately. A change in chordwise count can move
a fixed probe between rows with different gradient reconstructions.

### Finite (blunt) Trailing Edge

The mesh builder closes an open trailing edge by default (`trailing_edge="close"` of `mesh_lifting_surface`). With the trailing-edge gap $g$ (in chord units) of a section, the upper and the lower ordinates move toward the mid point of the gap:

$$z_u' = z_u - \tfrac{1}{2} g \, x^4, \qquad z_l' = z_l + \tfrac{1}{2} g \, x^4$$

The camber line does not move, the thickness changes by at most $g$, and for the NACA 4-digit and 5-digit thickness law the result is the published closed trailing edge (the $x^4$ coefficient $-0.1036$ instead of $-0.1015$; Ladson, Brooks, Hill and Sproles, 1996).

The reason is the Kutta condition. Maskew (1987, sections 2.2 and 3.1.4) states that the wake doublet implies the Kutta condition at a trailing edge, that any panel edge may shed a wake, and that the user must choose a physically realistic wake model. With constant-strength panels and the internal Dirichlet condition, a solid base between the two trailing-edge corners has no fine-mesh limit that satisfies the Kutta condition at both corners:

* With the wake shed from the upper corner and the Morino condition, the circulation flows around the base from the lower corner once the trailing-edge panels become shorter than the base height. The Kutta point is then in effect at the upper corner, and the lift falls with chordwise refinement toward a limit well below the lift of the closed section (`tests/test_panel3d_refinement.py`).
* The wake from the lower corner, from the base centre or from both corners, a base without its Dirichlet equation (doublet tied to the trailing-edge doublets), and a base with an outflow source give the same circulation: the potential outside the region behind the base does not change when the wake moves inside that region, and the outflow changes only the thickness part of the solution.
* An explicit Kutta condition on the trailing-edge panels (equal chordwise velocity, Maskew 1987 section 2.2) or the pressure Kutta condition make the lift rise without limit: the flow around both corners into the base is singular.

The two-dimensional gap model of Drela (1989), used by Ventorum-2D, avoids this with a gap panel that is not a wall. It has no counterpart in the constant-strength Dirichlet method that converged in these tests, so the 3D panel mesh closes the gap. The option `trailing_edge="base"` keeps the former blunt base (base panels, wake from the upper corner) for comparisons. The base drag of a separated blunt trailing edge is a viscous effect that the potential solution does not give in either case.

## Body Surface Mesh

`ventorum.panel3d.body_mesh.mesh_body` turns a `ventorum.bodies.SlenderBody` into a closed quadrilateral mesh for the panel solver. The solver treats the body panels as ordinary source-doublet panels: a closed body carries no wake edge and no Kutta condition, so the internal Dirichlet condition alone determines its doublets. The public `panel3d` solver path accepts bodies alone, bodies clear of every lifting surface, and one mid wing that crosses one body of revolution (see [Wing-Body Junction](#wing-body-junction)). `check_body_support` refuses each other lifting surface that touches or enters a body, with the names of both components and the reasons. `combine_panel_meshes` refuses a mix of half and full meshes, and `mesh_aircraft` refuses two bodies that touch or overlap for the same near-singular-matrix reason as a wing-body contact.

### The body surface

The body is a table of elliptic sections normal to its local x axis: width and height [m] (full dimensions, semi-axes $a = w/2$ and $b = h/2$), an optional centreline offset $z_c$ [m], and a frame (position [m], roll, pitch and yaw [rad], mirror). Between two stations the width, height and centreline are linear ("linear" profile); the "spheroid" profile uses the exact spheroid section. A section point at the parameter $\theta$ is

$$
\mathbf{p}(\theta) = \mathbf{o} + \mathbf{R}
\begin{bmatrix} x \\ a \cos\theta \\ z_c + b \sin\theta \end{bmatrix},
$$

with $\mathbf{o}$ the origin [m] and $\mathbf{R}$ the rotation matrix of the attitude (with the mirror sign rule of `SlenderBody`).

The builder lays rings of nodes at axial stations and joins neighbour rings with quadrilaterals. The axial stations are a cosine distribution (clustered at the nose and the tail), and the stations of the body table are always kept, because the width and the height are only piecewise linear between them. Two stations closer than $10^{-6}$ of the body length are merged into one ring, because the band would have an aspect ratio above about $10^{4}$ at the default ring count and its influence matrix would amplify round-off; the first and the last station are always kept. Near a pointed end an interval is split while its aspect ratio is high: at a cone tip the cosine step shrinks faster than the circumference. Each ring has `n_circ` panels with equal arc length on the ellipse; equal arc length bounds the panel aspect ratio of a wide, shallow section. An even count keeps the section symmetric, so a symmetric body mesh is symmetric and a closed body in uniform flow gives zero lift to round-off.

### Closure of the ends

A pointed end (zero width and height at the end station) is closed by a sequence of rings with geometric size fractions that follow the body shape, and a flat disk of triangles closes the smallest ring. A pole fan is not used; this is a choice of the mesher, not a limit of the method. A pole fan whose panels have a positive area gives a regular system (a spheroid meshed with pole fans gives zero lift to round-off and a Munk moment that converges with the mesh). A mesh with zero-area panels at a pole, for example a ring of zero radius fanned to the pole, makes any panel system singular. The disk is 1/16 of the end ring size. The flat closure panels at a pointed end are the local accuracy limit of the mesh: the surface $C_p$ RMS of the tip region falls only slowly with refinement (a flat-panel closure at a pointed end), so the total $C_p$ RMS can be non-monotone on coarse meshes. The middle-body $C_p$ RMS falls over three meshes (a convergence check in `tests/test_panel3d_body_mesh.py`). A blunt end (positive section at the end station) is closed by a flat base disk at that station with $n_b$ rings at the radius fractions $\cos(\pi i / (2 n_b))$, $i = 0, \ldots, n_b - 1$, clustered at the rim, and a fan of triangles at the centre ($n_b$ is the larger of 8 and half of the axial base interval count, so `panel_body_n_rings` also sets it; `mesh_body` takes `n_base`). The surface gradient cuts the rim, so a single fan of triangles cannot carry a radial change of the doublet: its panels keep the stagnation pressure and give a false thrust of about $q S_b$ on the base area $S_b$. With the base rings the base-centre $C_p$ is near +1 at zero incidence and the ring $C_p$ falls toward the rim, where exact attached potential flow is singular: the speed grows like $d^{-1/3}$ at a 90 deg convex rim ($d$ the distance to the rim), and the pressure stays integrable. The thin rim ring keeps a $C_p$ near +1 on the measured meshes, also with a finer side mesh; its area is a small part of the base. Exact attached potential flow gives zero force on the closed body, and the force of the panel solve falls only slowly with the mesh, so the pressure force check of the trust score stays on. `tests/test_panel3d_body_mesh.py` checks the base-centre $C_p$, the fall of the ring $C_p$ to the ring next to the rim and the fall of the force over three meshes. The lateral panels carry the kind "body" and the disks the kind "base". No body edge is a lifting trailing edge: the wake edges are an explicit input and the body has none. The surface gradient cuts at the flat ends, where the kind changes.

### Half mesh and merge

A body whose plane of symmetry is $y = 0$ (position $y$ zero, zero roll and yaw, no mirror) can be meshed as its right half, open at $y = 0$, and the solver mirrors it. A body off the centreline, rolled, yawed or mirrored uses the full mesh. The 3D panel solver uses the half mesh only when every surface is symmetric, no antisymmetric control is deflected, the flow is symmetric about $y = 0$ and every body has its plane of symmetry at $y = 0$; otherwise it builds the full mesh with the bodies. `mesh_aircraft` appends the body meshes after the wing meshes: the wing nodes, panels and strip indices do not change, and the body panels get their own component index and the strip index -1. `mesh_aircraft` with bodies and no lifting surfaces returns the body mesh. `mesh_aircraft` refuses a lifting surface that touches or enters a body, with the names of both. A separate builder makes the closed mesh of a wing and a body (see [Wing-Body Junction](#wing-body-junction)), and the 3D panel solver uses it when the wing crosses the body.

### Bodies in the 3D panel solve

The body meshes are merged after the lifting-surface panels as separate
components with strip index -1 and no wake edges. The internal Dirichlet
condition solves their source and doublet strengths like the panels of a
closed lifting surface. The pressure integral then gives the force [N],
the moment [N m] about the reference point and the six pressure
coefficients of each component (`details["component_loads"]`, a list with
one `ComponentLoads` entry per surface and per body, in component order):
the component forces and moments add up to the totals. A body that is
clear of every lifting surface carries pressure loads only and has no wake,
so the Trefftz-plane induced drag comes from the lifting-surface wake only
and a body alone has $CD_i = 0$. The result carries trust notes that state
this. A mid wing that crosses a body has one closed mesh with it, and its root
wake lies along the body: see [Wing-Body Junction](#wing-body-junction).

The solver reads the body mesh counts from
`SolverSettings.panel_body_n_rings` (axial base intervals [-]) and
`SolverSettings.panel_body_n_circ` (circumferential panels of a full ring
[-]). None (the default) keeps the defaults of `mesh_body`: 32 axial base
intervals by 32 circumferential panels. The default call and its mesh are
unchanged. The solver cache key includes both counts. The settings refuse
counts below a minimum with `InputError` (the numbers are below).

A body mesh may have at most 2000 panels (the full body mesh). The refusal
message names `panel_body_n_rings` and `panel_body_n_circ` and gives an
example count with the full panel count it gives (a coarser mesh that fits
the cap, never below the minimum counts). A configuration with bodies that
exceeds 8000 solved panels gets a trust warning, and a configuration with
more than 10000 solved panels is refused with `InputError`.

The trust factor `body_resolution` grades each body mesh. The solver
computes the enclosed volume of each body mesh (the half mesh holds half
the volume) and its relative error against the exact volume of the body
(`SlenderBody.volume`). The flat panels lie inside the curved surface, so
the error is negative. The predicted Munk moment error of the mesh is

$$
e = k\,\left|\frac{\Delta\mathcal V}{\mathcal V}\right|
+ \frac{c}{k_2-k_1}\sum_i\left(\frac{\delta_i}{\pi/4}\right)^2\frac{A_i}{A_{\max}}
\left(\frac{l_i}{d_i}\right)^{\frac{\pi-\delta_i}{\pi+\delta_i}},
$$

with the volume factor $k$ [-] of the body profile and the volume error
$\Delta\mathcal V/\mathcal V$ [-]. The sum acts on a linear body only (straight
lines between the stations). It has one term for each convex corner: the
turn $\delta_i$ [rad] of a generator toward the axis at a station, the area
$A_i$ [m$^2$] and the equivalent diameter $d_i$ [m] of the section there, the
largest section area $A_{\max}$ [m$^2$], and the axial length $l_i$ [m] of the
panel rings near the corner. The apparent-mass difference $k_2-k_1$ [-] is
that of a spheroid with the fineness of the body, and at least with the
fineness 1.2 (H. Lamb, Hydrodynamics, article 114). The penalty is one minus
the trust score of the predicted error, so the rating follows the error bands
of the [trust score](trust_score.md). A predicted error of 2 % or more also
gives the warning `Body mesh error` and the body mesh advice.

* Spheroid. The volume error tracks the Munk moment error closely.
  `validation/panel3d_body_mesh.py --volume-table` measures the two errors of
  three spheroids (exact Lamb value) from the minimum counts to 40 x 40. The
  factor is the 90th percentile of the ratio of the two errors, the percentile
  of the factors of the calibrated error model, rounded up to 0.05.
* Linear body. The mesh has the exact axial shape at any axial count: the volume
  error sees only the circumferential count, while the Munk moment error also
  falls with the axial count. This part of the error comes from the corners. At
  a convex corner the exact speed grows without a limit (see
  [Pressure force of a body alone](#pressure-force-of-a-body-alone)). The load
  error of a panel ring near the corner then goes like
  $\delta^2\,l^{(\pi-\delta)/(\pi+\delta)}$. It is largest with few axial
  intervals, where a long ring on a cylinder part begins at a corner, and it
  falls only slowly with a finer mesh. The length $l_i$ is that of the longest
  ring that is not farther from the corner than its own length, so a station
  that splits a ring near the corner does not hide it. A body with many
  stations has short rings also with few base intervals. The Munk moment goes
  like $k_2-k_1$, which is small for a short body, so the same corner gives a
  larger relative error there. At a concave corner the exact speed is zero,
  and the error is small. The largest turn around a section counts for the
  whole section. The predicted error of a body with elliptic sections is thus
  usually too large.
  To make the sum smaller, give more axial intervals, or more stations with a
  smaller corner at each if the real body is round there.
  `validation/panel3d_body_mesh.py --corner-table` measures the moment error of
  round bodies with corners against an independent Munk moment and derives $k$
  and $c$ together. They put the largest number of meshes in the band of
  their error, minus two times the number of meshes in a better band. So the
  predicted error is not a bound on each mesh. The option `--volume-table`
  checks the result for a double cone, a hull and a body with elliptic
  sections. With a wing, the force at a corner is also in the comparison of the
  near-field and the far-field drag (`mesh_resolution`). Then the penalty for
  the corners and the penalty of this comparison do not add: the larger one
  counts. The option `--corner-table` also rates other bodies with random
  dimensions. The table gives the ratings for each range of the axial count,
  and then the error and the rating of one hull with four nose cones:

:::{include} ../_measured.inc
:start-after: <!-- body-corner-model:start -->
:end-before: <!-- body-corner-model:end -->
:::

The script checks the constants of the trust rule. The tests in
`tests/test_panel3d_body_mesh.py` check a
spheroid of fineness 8: the default mesh keeps its Munk moment within 1 %
of the exact Lamb value and its enclosed volume within 2 %, and the volume
error falls over three meshes. `validation/panel3d_body_mesh.py` measures
the spheroid range of the default mesh:

:::{include} ../_measured.inc
:start-after: <!-- body-mesh-default:start -->
:end-before: <!-- body-mesh-default:end -->
:::

The penalty of the default body mesh, and its effect on a wing with bodies:

:::{include} ../_measured.inc
:start-after: <!-- body-mesh-penalty:start -->
:end-before: <!-- body-mesh-penalty:end -->
:::

The numbers of the body trust rules come from the code:

:::{include} ../_measured.inc
:start-after: <!-- body-trust-rules:start -->
:end-before: <!-- body-trust-rules:end -->
:::

The mesh-error study includes the bodies at every level with the counts of
`panel_body_n_rings` and `panel_body_n_circ` (the defaults when None) and
adds a note that the body mesh counts do not change; a body-only
configuration gets a note and no mesh refinement study.

A body-only result (no lifting surface) has no wing trust rules. The
spanwise panel count warning, the calibrated wing error model, the
chordwise lift bias, the chordwise panels-longer-than-gap rule, the
Morino Kutta note, the near-field/far-field Trefftz lateral comparison, the
section stall rule and the sideslip penalty do not apply (the body incidence
rule counts beta).
The near-field pressure drag and far-field Trefftz induced drag comparison
stays as the body pressure force check: a closed body without a wake has
no pressure force in steady potential flow (d'Alembert's result). The
check measures the force on q times the largest body section area, not on
the reference area of the coefficients, so the check does not depend on
`S_ref`. A force above the level of the body profile gives the factor
`mesh_resolution`, a warning and the advice to refine the body mesh. The
section [Pressure force of a body alone](#pressure-force-of-a-body-alone)
gives the reasons, the levels and the limits of this check. A body with a
blunt end keeps its blunt end rule. The
rating comes from the body rules: the body mesh resolution factor
`body_resolution`, the pressure force check, the blunt end factor
`body_blunt_end`, the body incidence rule and the panel validity rules
`mesh_adequacy`. A body alone at any wing setting that does not change its
body mesh keeps the same rating and notes.

### Pressure force of a body alone

The exact pressure drag of a closed body without a wake is zero, in free air
and above a ground plane that is parallel to the stream. So each drag of the
panel solve is an error. The size of the drag that shows a wrong solution
depends on the profile of the body.

* Spheroid. The mesh is the same at the nose and at the tail, so a correct
  solution has no force in free air (to round-off). Near the ground or near a
  second body the flow is not the same at the two ends, and a correct solution
  has a small force. The level is the largest force measured at gaps to the
  ground of 0.05 and 0.3 diameters, rounded up. A larger force is probably
  from a wrong solution. There is one exception: in a smaller gap to the
  ground or to a second body, a correct solution on a coarse mesh can also
  have a larger force.
* Linear body (straight lines between the stations). The body has a corner at
  each station where the slope changes. At a convex corner with the turn
  $\delta$ [rad] the exact speed grows like $d^{-\delta/(\pi+\delta)}$ with the
  distance $d$ to the corner. The panels resolve this suction only slowly, so
  a correct solution has a corner force. The force changes its sign with the
  mesh. Its largest value grows with about the square of the largest corner,
  and the level of the penalty grows in the same way. The level at a corner of
  40 deg is the largest force of a mesh with a Munk moment error below 5 %,
  scaled to this corner and rounded up. A concave corner (the start of a flare,
  the end of a rear step) also gives a force on a correct solution, but a
  smaller one. It has its own level, and the larger of the two levels counts. A
  smaller force above the note level
  gives a note without a penalty: the solution can be correct, but most
  measured meshes with such a force had a larger moment error. Compare the
  moment with that of a finer body mesh.

The forces of several bodies can add, so the levels of several linear bodies
add too, each on its own section area. The level is never below that of a
spheroid.
`validation/panel3d_body_mesh.py --force-table` measures the forces and checks
the levels. The Munk moment of the round linear bodies has an independent
reference, the boundary solution of `validation/open_end.py`:

:::{include} ../_measured.inc
:start-after: <!-- body-force-levels:start -->
:end-before: <!-- body-force-levels:end -->
:::

The check has these limits:

* An error that is the same at the nose and at the tail of a symmetric body
  changes the moment without a force, so the check cannot see it. For example,
  a wrong scale of all sources gives such an error.
* At a steep corner the level is high, so the check sees gross errors only.
  With a concave corner the check misses most wrong solutions.
* The error of the mesh at a corner gives a force below the level. The check
  does not see this error. The graded body mesh rule (`body_resolution`) rates
  it from the corners and the axial length of the panels there, as the table
  above shows.

The check does not act with body rates. In a steady turn the momentum of the
fluid about the body turns too, and its change is a real force on the body
(Lamb 1932, chapter VI). With the angular velocity $q$ [rad/s], the drag of a
closed body of revolution is $\rho V q\,(k_2-k_1)\,\mathcal V\sin\alpha\cos\alpha$
[N], with the volume $\mathcal V$ [m$^3$] and the factors of
[Slender bodies](bodies.md). The speed $V$ [m/s], the incidence $\alpha$ and the
direction of the drag are those of the flow at the centre of the body. The body
turns about the moment reference point. When this point is the centre of the
body, they are those of the free stream. A ground plane that is not parallel to the stream
is another case with a real force. The force is normal to the plane, so it has
a part along the stream. The check then reads the part of the force along the
plane, which is zero in the exact flow. `tests/test_panel3d_bodies.py` checks
the panel solve of a spheroid in both cases.

### Owner rules of a body

Three owner rules act on results with bodies (a body alone or a wing with
bodies; a body with a blunt end is solved alone only):

* Blunt end. A body end with a positive section is blunt: the body mesh
  closes it with a flat nose or base disk (the same end test as the mesh
  builder). The panel solve gives attached potential flow at the end. At
  a base disk this gives no base drag and no base lift, while a real base
  separates (base pressure coefficient about -0.1 for small bodies, from
  the empirical relation of Hoerner 1965 as given by Diebler and Smith
  2002). That base pressure applies to a base only. At a flat nose a real
  flow separates at the sharp rim and reattaches on the body side behind
  it (a separation bubble; Sigurdson 1986). The result includes the
  attached-flow pressure on the nose disk and does not include the bubble,
  its pressure change on the body side or its drag. The warning gives the
  text of each end type. In exact attached flow the suction at the sharp
  rim cancels the stagnation pressure of the disk; the panel solve
  resolves that suction only slowly, so `CD_pressure`, `CL` and the
  moments keep a spurious end force. A blunt body alone gets a warning and
  the penalty of the factor `body_blunt_end`, which alone gives the rating
  LOW. A blunt body together with a lifting surface is refused with
  `InputError`: its end would also change the moment of the
  configuration. Both are interim rules until a base-separation model
  exists (and, for a flat nose, a separation model of the nose). The pressure force check reads the same
  spurious force, so the two penalties do not add: `body_blunt_end` is its
  penalty minus the `mesh_resolution` penalty, and at least 0.
* Ground effect. A body alone in ground effect is at most MODERATE: the
  factor `ground_proximity` is at least the strong ground effect penalty,
  and a note gives the measured ground suction error of the default body
  mesh. A wing with bodies in ground effect gets the note without the cap. `validation/panel3d_body_mesh.py --ground` solves a
  spheroid alone (length 6 m, diameter 1 m) at two incidences and six gaps
  with the body mesh counts 20, 28 and 40 and the default 32 x 32, and
  compares the lift of the default mesh with the Richardson value of the
  other three. The ground suction force of the default mesh is low; the
  script checks the range in the note.
* Incidence. The incidence of a body is the angle between its axis (nose to
  tail) and the free stream, with alpha, beta and the body attitude. The
  panel solve has no viscous cross-flow force: a real inclined body gets a
  normal force from its separated cross flow that the potential-flow solve
  does not give (Allen and Perkins 1951). The result gets a warning from
  the first incidence limit; from the second the rating is one band lower,
  and from the third it is also at most LOW. The
  [band step](trust_score.md#band-step) keeps the order of the scores, so it
  does not make the score rise with the incidence.
  The factor `body_incidence` records the change.

Every result with bodies adds the potential-flow
limits note: the panel solve has no viscous cross-flow lift, its Munk
moment is usually larger than the moment of a real body (afterbody
separation), and a blunt base separates in real flow. The note also states
that a closed body without a wake has no pressure force in steady potential
flow (d'Alembert's paradox) and that a blunt base or a sharp edge gives a
spurious force. The limits follow Munk (1924), Multhopp (1942), Allen and
Perkins (1951) and Jorgensen (1977); see [Slender bodies](bodies.md).

A wing and a body clear of it stay released. When the smallest surface-body
gap is below the small-gap threshold of `ventorum.core.trust` in local
panel sizes, the result gets a trust note (no penalty) that it depends on
the mesh at this gap. The threshold comes from the mesh-pair spread measured
by `validation/panel3d_body_gap.py`: the script solves the wing-body case
on two mesh levels and tabulates the total lift coefficient change against
the gap in local panel sizes. The script derives the threshold from a
stated spread criterion and checks it:

:::{include} ../_measured.inc
:start-after: <!-- body-gap-threshold:start -->
:end-before: <!-- body-gap-threshold:end -->
:::

The script also prints whether the measured spread is in the LOW band of
the error table; the rating is lowered one band below the threshold only
when it is, and here it is not, so the note adds no penalty. The rule stays
on the total lift. The body component loads change more with the mesh at
small gaps than the totals do, so the note also says that they change most
and gives the body Cm change between the two wing meshes at the smallest
measured gaps (the script derives and checks this range).

In ground effect the body panels get the same method-of-images system as
the lifting surfaces, also for a wing on a body. The clearance of a body
above the pitched ground
plane uses the exact skin of the body (`ventorum.bodies.clearance.probe_gap`),
not the inscribed panel mesh, and enters `details["h_min"]`; contact raises
`GroundStrikeError` with the body name. For a body alone the ground
proximity rule compares the clearance with the largest body diameter, not
the body length (`h_min/D`). The GPU backend solves the body cases with the
same influence kernels as the lifting-surface panels.

### Defaults and published sources

The default counts (32 axial base intervals and 32 circumferential panels) are inside the body panel budget of the release. The tests in `tests/test_panel3d_body_mesh.py` check a spheroid of fineness 8, and `validation/panel3d_body_mesh.py` measures the spheroid fineness range. `SolverSettings.panel_body_n_rings` and `SolverSettings.panel_body_n_circ` change the body mesh counts; `None` keeps these defaults.

Sources: Hess and Smith (1967) for quadrilateral panels on closed bodies; Lamb (1932, articles 105 and 114) for the exact spheroid pressure and inertia coefficients (used through `ventorum.reference.analytic3d`).

## Wing-Body Junction

A wing that passes through a body needs a mesh in which the two components are one closed surface. `ventorum.panel3d.junction.mesh_wing_body` builds this mesh, and the 3D panel solver uses it when a wing crosses a body.

### What an analysis accepts

`vt.analyze` with the 3D panel solver accepts one lifting surface that crosses one body, in steady symmetric flow, in free air or above a level ground plane. `ventorum.panel3d.junction.check_junction` checks the geometry:

- The body is a body of revolution with pointed ends, its axis is along $x$ in the plane $y = 0$, and the wing chord lies inside its length.
- The surface is a symmetric mid wing. Its root chord line is on the body axis, and it has no incidence or twist at the root, no root dihedral and no deflected control. The section at the body side is not higher than half of the local body diameter.
- The largest body radius is at most `JUNCTION_RATIO_LIMIT` times the semi-span of the wing. The wing meets the body only at its root.
- The number of panels around the body (`panel_body_n_circ`) is a multiple of 4.

Each other contact of a lifting surface and a body is refused with its reasons, also with a second surface or a second body. Sideslip, body rates, the relaxed wake, the viscous couplings, the gradients and the unsteady solvers are refused too, because the loads of this mesh are not checked for them. Near the ground, bank is refused too. For sideslip, bank, body rates and gradients use the vortex lattice, which has a slender-body model (see [Slender bodies](bodies.md)).

The strips of the result are those of the exposed wing: the first strip starts at the body side. The body and the wing have their own component loads. The body panel cap counts the body alone at the same counts, because the rings at the root chord depend on the wing mesh. The total cap counts all solved panels.

### One closed surface

The internal Dirichlet condition needs a closed volume. Two closed surfaces that pass through each other have panels of one component inside the other one, and the doublets of these panels have no physical meaning. Maskew (1987, section 4.6) models a wing and a body as "one complete volume" and does not recommend separate overlapping models.

Each chord station of the wing gives one line along the span on the upper surface and one on the lower surface. The junction node is the point where this line meets the body surface,

$$
y^2 + z^2 = r(x)^2,
$$

with $r$ the body radius [m] and $y$, $z$ measured from the body axis [m]. The wing panels start at these nodes, and the wing has no root cap. The body has no panel inside the root section. It has a ring of nodes at each chord station of the root, and on such a ring an upper and a lower arc end on the two junction nodes. Outside the root chord the rings are those of the body mesh. The chord stations are very close at the leading and the trailing edge, so the ring steps next to the root chord grow by a ratio of at most `JUNCTION_RING_GROWTH` until they reach the steps of the body stations. The trailing-edge node of the root is on the side meridian of the body.

### Width of the root strip

The spanwise strips of the exposed wing are those of a wing with the span of the exposed part. The automatic spacing of a swept wing puts narrow strips at the root, because the two halves of a wing alone meet there at a kink. On a body the two halves do not meet, and the kink is absent. The doublet of the body is constant on each panel, so a root strip that is much narrower than the body panel beside it gets a wrong strength: the jump of the body doublet behind the wing differs from the strength of the root wake, the lift is too low and the neutral point is too far forward. More strips alone make this worse.

So the automatic spacing keeps the clustered strips only while the root strip is at least `JUNCTION_ROOT_STRIP_LIMIT` times as wide as the body panel beside it. This is the case on a coarse mesh. Below the limit the exposed wing has the half-cosine stations, which are wide at the root. A spacing rule that the caller gives is used as it is. A result with a narrower root strip has a trust note. The half-cosine stations also give a narrow root strip when there are very many of them. Then use more panels around the body: a body panel about as wide as the root strip is a good choice. A change of the rule between two meshes of a convergence study moves the neutral point more than the refinement does, so give the spacing in such a study. `validation/panel3d_wing_body.py --root-strip-table` measures the effect for a straight and a swept wing.

### Jump line of the surface gradient

The wake of the wing root lies against the body side from the trailing edge to the tail. The sheet separates the flow over the wing from the flow under it, so the doublet of the body surface jumps across this line by the strength of the root wake strip,

$$
\mu_{upper} - \mu_{lower} = \mu_{w,root}.
$$

The surface velocity needs the gradient of $\mu$ on each side of the line and not across it. A stencil that crosses the line divides the finite jump by the panel size, so the false velocity grows without limit when the mesh is refined, and the false pressure with its square. With the Morino condition the solved doublets do not depend on the gradient, so a check of the doublets or of the wake strengths does not find this error. Maskew (1987, sections 3.1.3 and 3.4) ends the neighbour relations of the gradient at a potential jump, for example where a wake meets the fuselage side.

`PanelMesh.cut_edges` lists the edges of the line, from the trailing-edge node to the last ring and then across the tail disk to the axis. The gradient operator forms no node group and no neighbour stencil across these edges, so no entry of the operator couples two panels on the two sides. A panel next to the line gets the one-sided least-squares stencil of a mesh border. The line where the wing meets the body is a sharp concave edge between two panel kinds, and the operator cuts it like each other boundary of kinds.

### Root wake

The inboard edge of the wake strip next to the body lies on the body panel edges of the side line, and behind the tail on the body axis (Maskew 1987, section 3.5, the rigid wake line on the fuselage side). The left and the right strip meet on the axis, so a symmetric flow has no free vortex there. The strip keeps the one doublet strength that the Kutta condition gives at the root trailing edge, without another root condition. The jump of the body doublet across the side line is a result of the solution and not an input, so it is a check of the model.

The other strips go straight aft from the trailing edge. In the Trefftz plane the root strip starts on the axis, at the station of the other trailing-edge nodes, so each pair of neighbour strips keeps one common trace node (see [Far-Field Trefftz Plane Induced Drag](#far-field-trefftz-plane-induced-drag)). The solver refuses a wake that enters the body, for example of a body that grows behind the wing, and a wake that ends before the tail.

In the Trefftz plane the root strip covers the root strip of the exposed wing and one half of the body. Its circulation is constant, but the normal wash is not. The far-field sums take the wash of the two parts separately: the part on the wing at the control point of the strip, as for each other strip, and the part inside the body at `BODY_TRACE_POINTS` Gauss points (in `ventorum.panel3d.wake`). No vortex lies in the part inside the body, so the wash is smooth there and a few points give its integral. With one point for the whole strip the induced drag of a coarse mesh was too low.

### Load on the rigid wake

The vortex lines of the wake are parallel to $x$. The force on a vortex line is normal to it, so this wake has no force along $x$. But the flow closes in behind the widest part of the body and the straight wake does not follow it, so the cross flow loads the vortex lines along $z$. With the onset $(V \cos\alpha, 0, V \sin\alpha)$ and all strips along $x$ the momentum theorem gives the force along $x$ on the wing and the body [N],

$$
X = D_T - Z_{far} \tan\alpha, \qquad Z_{far} = \rho V \cos\alpha \sum_s \Gamma_s\, \Delta y_s,
$$

with $D_T$ the drag of the Trefftz plane [N] and $Z_{far}$ the normal force of the surfaces and the wake together [N]. The surfaces carry $Z_{near}$ and the wake carries $Z_{far} - Z_{near}$. The drag of the surface pressures is then

$$
D_{near} = X \cos\alpha + Z_{near} \sin\alpha = D_T \cos\alpha - (Z_{far} - Z_{near}) \sin\alpha .
$$

So the surface pressures of a wing on a closing body give less drag than the Trefftz plane, also on a fine mesh, when the wake carries a part of the lift. `validation/panel3d_wing_body.py` measures the two drags and this balance. The trust score compares the two drags on each mesh. For a wing on a body it first adds the part of the wake, $D_T - D_{near} = (Z_{far} - Z_{near}) \sin\alpha + D_T (1 - \cos\alpha)$, to the drag of the surface pressures. The entry `junction` of `details["mesh_stats"]` has this load.

### Reference and limits

The slender-body factors of Pitts, Nielsen and Kaattari (1957) give the lift of the wing and the body, without the nose lift, over the lift of the two exposed halves joined without the body: $K_{W(B)} + K_{B(W)} = (1 + r/s)^2$, with $s$ the semi-span of the wing [m]. They assume that the lift does not change behind the largest span. A body that closes behind the wing beside a wake of constant strength has more lift there, so these factors are a lower reference for it. The part of the body in this lift is a diagnostic only, because the factors put it on the wing root chord. The factors are not an error measure for each planform. The neutral point and the body moment converge slower with the mesh than the lift.

The model has no boundary layer: a real junction has a corner flow, and a real afterbody can separate. The checks cover a body fineness from 4 to 14, a leading-edge sweep from -20 to 45 deg and an angle of attack up to 8 deg. A result outside this range has a trust note. At the ends of this range the lift, the jump at the side line and the drag with the load on the wake stay inside the limits of the next table. The checks of the panel values can be above their limits there, for example the jump on a long body (2b), the near-field drag without the load on the wake with forward sweep (6a) and the axial force of a short body (6b). With many chordwise panels the pressure of a single small body panel next to the leading edge of the root can be too low. Its load is very small, but do not take the lowest body pressure from such a mesh.

### Measured errors

`validation/panel3d_wing_body.py` solves the configuration, the joined exposed wing and the body alone in symmetric flow at angles of attack from 0 to 8 deg, and it compares the value of each check with its limit. A level $k$ has $8k$ body rings and $8k$ panels around the body, $4k$ chordwise panels per side and $3k$ strips per exposed half wing. With the option `--analysis` the loads are those of `vt.analyze`, for a rectangular wing on a spheroid and on a cylinder with an elliptic nose and tail, at $r/s$ of 0.1, 1/6 and 0.2. In the table, tau is $r/s$ and PNK is the reference $K_{W(B)} + K_{B(W)}$:

:::{include} ../_panel3d_wing_body.inc
:start-after: <!-- wing-body-acceptance:start -->
:end-before: <!-- wing-body-acceptance:end -->
:::

The check 6a is close to its limit on the coarsest level. It leaves out the load on the wake.

A swept wing on the spheroid with the default panel counts of an analysis (many more strips than a level has beside the same body mesh):

:::{include} ../_panel3d_wing_body.inc
:start-after: <!-- wing-body-default:start -->
:end-before: <!-- wing-body-default:end -->
:::

The next tables give the change with the mesh. The observed order, the extrapolated value and the index follow Celik et al. (2008). The lift slope is that of the configuration on a fixed reference area, and the body moment is the slope that the wing adds on the body, about the quarter chord of the root:

:::{include} ../_panel3d_wing_body.inc
:start-after: <!-- wing-body-convergence:start -->
:end-before: <!-- wing-body-convergence:end -->
:::

### A larger body

The mesh builder and `PanelSolver` have no limit on $r/s$, so the script can also measure a larger body (without `--analysis`). Two checks fail at $r/s = 0.3$, and an analysis refuses such a body: the jump of the panel doublets behind the wing beyond one chord (check 2b, on the coarsest level of this check) and the near-field drag against that of the joined exposed wing (check 6a, on the two coarse levels). The first compares panel values, which are half a panel from the line; the jump at the line itself agrees better. The second leaves out the load on the rigid wake, which grows with the body; with this load the two drags agree better. The script prints both values. Read its table before you use the loads of such a mesh.

### Level ground below a wing on a body

The solver takes this mesh above a level ground plane, with the images of the section [Ground Effect by Method of Images](#ground-effect-by-method-of-images). A level plane has no bank and lies below the aircraft. A body or a wing that touches the plane raises `GroundStrikeError`. The clearance ratio of the trust score uses the smallest clearance of the wing and the body, and the rule for a thick wing near the ground applies to a wing on a body too.

**Path of the root wake.** Near the ground the strips run along the free stream, parallel to the ground. The body has an incidence to this direction. The root strip lies on the panel edges of the side line to the tail, as in free air. Then it leaves the point on the axis at the tail along the free stream. Its outboard edge is the straight edge of the next strip. These two edges are not in one plane, so the faces beside the body are triangles. A quadrilateral would be projected on its mean plane and would leave gaps on both edges.

The potential of a sheet of constant strength is that of a vortex ring along its border (Katz and Plotkin 2001, section 10.4.3). So the faces between the two edges do not change the solution, as long as no face enters the body. A face from the tail disk to the outboard point at the same distance along the free stream would pass through the end of an inclined body. So each node of the side line is joined to the outboard point at its own station $x$, and the point on the axis to a point farther downstream.

In the Trefftz plane the root strip starts at the trace of the tail. At a positive angle of attack this trace is nearer to the ground than that of the trailing edge. The part of the trace inside the body holds no vortex in symmetric flow, and the flow in this plane has no sources. So the flux through this part depends only on its two ends.

**Load on this wake.** Let $\varepsilon$ be the angle from the wake direction to the free stream. The vortex lines have no force along the wake direction. By symmetry the images do not change the force along the ground, except through the Trefftz drag $D_T$, which includes them. So the balance of the section [Load on the rigid wake](#load-on-the-rigid-wake) keeps its form with $\varepsilon$ in place of $\alpha$:

$$
D_{near} = D_T \cos\varepsilon - \left(\rho V \cos\varepsilon \sum_s \Gamma_s\, \Delta y_s - Z_{near}\right) \sin\varepsilon,
$$

with $Z_{near}$ the force of the surface pressures normal to the wake direction [N]. In free air the wake lies along $x$ and $\varepsilon = \alpha$. The height of a condition gives a plane along the free stream, so $\varepsilon = 0$ and $D_{near} = D_T$: the drag of the surface pressures tends to the Trefftz drag when the mesh becomes finer, as for a wing alone. With an explicit plane that is parallel to the body axis the wake lies along this axis, and $\varepsilon = \alpha$ again. The trust score uses the balance with $\varepsilon$, and the entry `junction` of `details["mesh_stats"]` has this angle.

**Measured errors.** `validation/panel3d_wing_body_ground.py` takes the bodies, the levels and the limits of the free-air table to three clearances of the body from the ground. Some checks need another form near the ground:

- The lift is not linear, also for a wing alone. The thickness of the wing and of the body causes a force to the ground at zero incidence, and the body turns to the ground with the angle of attack. The checks of the linear lift thus use a plane that is parallel to the body axis and the part of the lift that is odd in the angle of attack.
- The body alone has a force to the ground. Its force along the free stream must be zero.

The script also compares the loads far above the ground with free air, the velocity through the ground with zero, the moment that the wing induces on the body with the panel values of `validation/body_field_panel.json`, and the gain of the lift from the ground with that of the joined exposed wing for a body that becomes smaller. A separate table compares the two drags for a plane that is parallel to the body axis, with the load on the wake. There the difference on the coarsest level can be above the limit of the check 6a, and it becomes small on the finer levels.

:::{include} ../_panel3d_wing_body_ground.inc
:start-after: <!-- wing-body-ground-acceptance:start -->
:end-before: <!-- wing-body-ground-acceptance:end -->
:::

The check C is outside its limit: the height centre, $x_{ref} - c\,(\partial C_m / \partial h) / (\partial C_L / \partial h)$. At small clearances it moves by more than 0.01 m from level 4 to level 6, most for a small ratio of the body radius to the semi-span. The moment of the body changes with the height, so this centre is far ahead of that of the wing alone, and the wing mesh of level 4 is coarse for a wing of large span. A result in ground effect has a trust note on this. Solve two meshes when you need the height derivative of the moment. The two centres at each level:

:::{include} ../_panel3d_wing_body_ground.inc
:start-after: <!-- wing-body-ground-centres:start -->
:end-before: <!-- wing-body-ground-centres:end -->
:::

The gain of the lift from the ground, for a body that becomes smaller on the same wing at the mesh level 4. The slope has the plane parallel to the body axis. The lift at 4 deg includes the force to the ground from the thickness:

:::{include} ../_panel3d_wing_body_ground.inc
:start-after: <!-- wing-body-ground-gain:start -->
:end-before: <!-- wing-body-ground-gain:end -->
:::

## Six Unit-Onset Superposition

The aerodynamic influence matrix $\mathbf{A}$ and source influence matrix $\mathbf{B}$ depend only on the surface and wake geometry. They do not depend on the flight condition.

Ventorum-3DP factors matrix $\mathbf{A}$ by LU decomposition:

$$\mathbf{P} \mathbf{A} = \mathbf{L} \mathbf{U}$$

The solver computes six unit onset solutions:
1. Unit forward speed $u = 1$: $\mathbf{V}^{(u)} = [1, 0, 0]^T$
2. Unit lateral speed $v = 1$: $\mathbf{V}^{(v)} = [0, 1, 0]^T$
3. Unit vertical speed $w = 1$: $\mathbf{V}^{(w)} = [0, 0, 1]^T$
4. Unit roll rate $p = 1$: $\mathbf{V}^{(p)} = [0, -(z - z_{\text{ref}}), y - y_{\text{ref}}]^T$
5. Unit pitch rate $q = 1$: $\mathbf{V}^{(q)} = [-(z - z_{\text{ref}}), 0, x - x_{\text{ref}}]^T$
6. Unit yaw rate $r = 1$: $\mathbf{V}^{(r)} = [-(y - y_{\text{ref}}), x - x_{\text{ref}}, 0]^T$

The unit right-hand sides $\mathbf{b}^{(k)} = -\mathbf{B} \boldsymbol{\sigma}^{(k)}$ are solved with the stored LU factors:

$$\boldsymbol{\mu}^{(k)} = \mathbf{A}^{-1} \mathbf{b}^{(k)}, \quad k \in \{u, v, w, p, q, r\}$$

For any arbitrary flight condition with speed $V_{\infty}$, angles $(\alpha, \beta)$, and rotation rates $(p, q, r)$, the translation velocity components in geometry axes are:

$$u = V_{\infty} \cos\alpha \cos\beta, \quad v = -V_{\infty} \sin\beta, \quad w = V_{\infty} \sin\alpha \cos\beta$$

The doublet and source strengths for the condition are obtained by linear superposition:

$$\boldsymbol{\mu} = u \boldsymbol{\mu}^{(u)} + v \boldsymbol{\mu}^{(v)} + w \boldsymbol{\mu}^{(w)} + p \boldsymbol{\mu}^{(p)} + q \boldsymbol{\mu}^{(q)} + r \boldsymbol{\mu}^{(r)}$$

$$\boldsymbol{\sigma} = u \boldsymbol{\sigma}^{(u)} + v \boldsymbol{\sigma}^{(v)} + w \boldsymbol{\sigma}^{(w)} + p \boldsymbol{\sigma}^{(p)} + q \boldsymbol{\sigma}^{(q)} + r \boldsymbol{\sigma}^{(r)}$$

The doublets (and so the circulation of each wake strip and the Kutta-Joukowski lift of the wake) are linear in the onset components. The pressure-integrated coefficients are not: $C_p$ is quadratic in the surface velocity.

### Configurations and factorization count

A configuration is the wake and the image system of a group of conditions: all free-air conditions form one configuration; in ground effect each (attitude, height) group is one configuration. The construction of `PanelSolver` builds the geometry only. A system is assembled and factorized when a condition first needs it, and each factorization is counted in one place (`PanelSolver.factorization_count`). A free-air sweep on a full mesh needs one factorization. On a half mesh the antisymmetric system is factorized only when a condition has sideslip, roll rate or yaw rate.

## Surface Velocity and Pressure Coefficient

### Tangential Perturbation Velocity

On the outer surface of a closed body with zero internal perturbation potential, the tangential perturbation velocity equals the negative surface gradient of the doublet strength:

$$\mathbf{v}_{\text{pert}, t} = -\nabla_s \mu$$

The surface gradient is a sparse linear operator $\mathbf{G}$ built once per mesh (`build_surface_gradient_operator`), so $\nabla_s \mu = \mathbf{G} \boldsymbol{\mu}$ for any doublet vector.

1. Node groups. At each corner node $v$ of panel $i$, the group is the set of panels around $v$ that panel $i$ reaches through edges at $v$ that are not cut. Wake shedding edges are cut, so the gradient never differentiates across the doublet jump of the wake. Sharp edges are cut too: in a mesh with panel kinds (surface, tip, base, side, body), an edge between panels of different kinds; in a mesh with one kind, an edge where the panel normals differ by more than 45 deg (a method choice). The flat tip caps, the trailing-edge base panels and the control side closures meet the surface at about 90 deg, and a doublet value across such an edge does not belong to the tangent plane of the panel. The folds between surface panels stay connected, because a coarse leading edge can fold by more than 90 deg on a smooth surface. At a node of a wake edge, the group of a trailing-edge panel also excludes the panels on the other side of the wake.
2. Interior panels (every corner group closes around its node). The node value is the value at the node of the least-squares linear fit $\mu_j \approx a + \mathbf{b} \cdot \mathbf{d}_{j, t}$ of the group values (least-squares reconstruction, Blazek, 2015, chapter 5), with $\mathbf{d}_{j, t}$ the displacement from the node to the centroid of panel $j$ projected on the node tangent plane (normal: the normalized sum of the group normals). The node weights are the first row of the pseudo-inverse of $[1, \mathbf{d}_{j, t} / L]$, with $L$ the root-mean-square length of the projected displacements and the singular-value threshold $10^{-5}$. They sum to 1, and they give the exact node value of every field that is linear in the node tangent plane, on any mesh: also at nodes with three panels, planform kinks and cosine end strips, where the inverse-distance mean (Shepard, 1968; weight $1/d$) is not exact because the weighted centroids do not average to the node. Only a fit of rank below 3 (too few panels or collinear centroids) needs the inverse-distance mean. A full-rank fit can have large weights at a swept root. The nose rule below changes complete panel gradients and leaves these shared node values intact. The Green-Gauss theorem on the panel polygon (Blazek, 2015, chapter 5) then gives

$$\nabla_s \mu_i = \frac{1}{A_i} \sum_{e = (a, b)} \frac{\mu_a + \mu_b}{2} \, (\mathbf{p}_b - \mathbf{p}_a) \times \hat{\mathbf{n}}_i.$$

With exact node values the theorem is exact for a linear field on a planar panel. The node values smooth the doublet error of the thin triangle fans at the poles of latitude-longitude meshes, where an edge-neighbour fit is weak. On a curved surface the centroids lie off the node tangent plane by about the squared panel size times the curvature, so a 3D linear field has a small error that falls with the panel size; at a fold of the coarse leading edge or at a dihedral crease it does not fall, but a doublet distribution on the surface has no component normal to the surface. With the exact doublet of a sphere, the largest $C_p$ error on a cubed-sphere mesh falls with refinement; with inverse-distance node values it does not (`tests/test_panel3d_linear_gradient.py`).
3. Border panels (a corner group is open: a wake edge, a sharp edge or a mesh border). A node mean would sit about half a panel away from the node, and a node mean is blind to a spanwise saw-tooth of the trailing-edge doublets, which the pressure Kutta iteration must see. These panels use the least-squares fit over the panels that share an edge that is not cut, in the tangent plane and anchored at the panel value:

$$\Delta \mathbf{r}_{ij, t} \cdot \nabla_s \mu_i \approx \mu_j - \mu_i, \qquad \Delta \mathbf{r}_{ij, t} = \Delta \mathbf{r}_{ij} - (\Delta \mathbf{r}_{ij} \cdot \hat{\mathbf{n}}_i) \hat{\mathbf{n}}_i.$$

For each panel of a trailing-edge pair, divide both sides of each
equation by $\lVert\Delta \mathbf{r}_{ij,t}\rVert$ (inverse-distance
weighting, Blazek, 2015, chapter 5). A zero displacement gives no
direction. At a root kink the spanwise neighbours can be much farther
away than the next chordwise panel. This weighting keeps the short
chordwise difference in the fit. Other borders keep the unweighted fit.

The minimum-norm solution keeps the gradient in the panel plane; displacement directions below $10^{-5}$ of the largest are treated as round-off (a row of collinear centroids gives the gradient along the row only). A flat tip cap panel (kind "tip") always keeps only the leading singular direction of its stencil, with no threshold, so its gradient is along its row of neighbours. The cut edges leave a cap panel with its two chordwise cap neighbours only. On a symmetric section their centroids lie on the chord line, and the threshold already gives this result. On a cambered section the centroids follow the camber line, and the second singular value is $10^{-4}$ to $10^{-1}$ of the first. A fit in that weak direction multiplies the round-off of the doublet values, and it gave cap pressures of order $10^3$. A fixed threshold cannot remove it: the stencils of the trailing-edge surface panels have ratios down to about $7 \times 10^{-3}$ on a fine cosine spacing.

A consequence for the body rates: the cap gradient is chordwise only, so the flat tip cap carries no spanwise edge suction. The roll-rate side force $C_{Y_p}$ of a planar wing is therefore 0 by construction of the cap model. In attached potential flow the tip side-edge suction gives a positive $C_{Y_p}$ (the edge-singularity method of J. E. Lamar, NASA TR R-428, 1974), but real square tips usually lose it: measurement on an unswept wing gives $C_{Y_p}$ of about 0 (M. J. Queijo and T. A. Toll, NACA TN 1581, 1948). See [Body rates](rotation_rates.md), section *Envelope*.

The total surface velocity on panel $i$ is:

$$\mathbf{V}_{\text{surf}, i} = \mathbf{V}_{\text{onset}, t}(\mathbf{c}_i) - \nabla_s \mu_i$$

where $\mathbf{V}_{\text{onset}, t} = \mathbf{V}_{\text{onset}} - (\mathbf{V}_{\text{onset}} \cdot \hat{\mathbf{n}}_i) \hat{\mathbf{n}}_i$.

### Directional gradient at a swept root

At a swept root the panel centres on both sides of the symmetry plane can lie aft of a corner.
Extrapolation to that corner can give a false suction peak on a short nose panel.
Let $\Delta x_{\mathrm{LE}}$ be the change of the leading-edge $x$ across the root strip,
and $r_{\mathrm{LE}}$ the dimensional nose radius of the root section.
The half thickness of the fitted section at $\delta x = 10^{-3}$ chord
aft of the nose is approximately $\sqrt{2 r_{\mathrm{LE}} \delta x}$ (`section_nose_radius`).
For NACA 4-digit sections the estimate is within 4 % of $1.1019\,t^2$ (Abbott and von Doenhoff, 1959, section 6.4).
A sharp nose gives a small radius.

The gradient operator follows the root contour from one trailing-edge panel to the other.
The two sides have equal panel counts, so the middle node is the nose even on a rotated section.
The operator estimates $r_{\mathrm{LE}}$ from this mesh contour in the local chord frame.
The rule applies to rows 0, 1 and 2 of the two strips next to the symmetry plane.
The midpoint of the root edge must lie within one radius aft of the nose.
An open corner, a cut edge or an incomplete set of surface quadrilaterals keeps the original gradient.
For a resolved row let $R=|\Delta x_{\mathrm{LE}}|/(2 r_{\mathrm{LE}})$.
Blend the Green-Gauss row $G_i$ and the directional row $H_i$ before the velocity calculation.

$$w=\operatorname{clip}\left(\frac{R-0.7}{0.2},0,1\right),\qquad
\nabla_s\mu_i=[(1-w)G_i+wH_i]\boldsymbol{\mu}.$$

The weight depends only on geometry. The gradient stays linear in the doublets.
At fixed row eligibility the operator varies continuously with the sweep offset.
The row limits and the ramp are Ventorum choices.

To form $H_i$, follow the two panel medians
([B. Maskew, 1987, NASA CR-4023](https://ntrs.nasa.gov/api/citations/19900004884/downloads/19900004884.pdf#page=62),
sections 3.1.2 and 3.4). Measure the distance between centres through the shared edge midpoint.
This follows the surface around the nose and across the sweep kink.
For inboard and outboard distances $a,b$ and doublets $\mu_-,\mu_+$, equation (48) gives the span derivative

$$D_v = \frac{b(\mu_i-\mu_-)/a + a(\mu_+-\mu_i)/b}{a+b}.$$

Use the actual doublet of the opposite half for $\mu_-$. This retains the odd part in sideslip and roll.
In the chord direction use the two neighbours on each side of the panel, all in the same strip.
Fit a least-squares quadratic, as in [P. A. Gorry (1991)](https://doi.org/10.1021/ac00005a031).
Ventorum uses five signed arc positions $s$ from the panel centre to reduce sensitivity to individual doublet errors.
For $A+B s+C s^2$ the chord derivative is $D_u=B$.

Maskew resolves the derivatives into tangential components in equation (49).
In Ventorum's normalisation, let $U$ have the two unit median vectors as rows.
The minimum-norm solution $H_i\boldsymbol{\mu}=U^+ (D_u,D_v)^\mathsf{T}$
gives the tangent-plane gradient even when the medians are oblique.
The CPU and GPU use the same sparse operator for both Kutta conditions.
The wake strengths and the Trefftz drag do not change.

The ramp limits come from a comparison with a fine-mesh reference.
The wings are rectangular, AR 5, with NACA 0006, 0012 and 2412 sections, 30 and 45 deg sweep,
and 4 and 10 deg angle of attack. The coarse meshes have 6 to 66 uniform strips
or 8 to 22 cosine strips per half-span, and 36, 40 or 72 panels per side of the section (93 meshes).
For each case the reference uses only the solved doublets of a cosine mesh with 60 strips
and 112 panels per side. Cubic splines in span (on the positive half only) and in the signed cosine
angle around the section give the two surface derivatives. Bernoulli's equation then gives $C_p$.
Each coarse panel of rows 0, 1 and 2 is compared with the reference at its own centre:
the same span fraction, the same local $x/c$ and the same side.
A read point at one fixed span fraction for all meshes is not correct, because the root pressure
changes strongly with the span fraction near the apex.
From the 48 by 80 to the 60 by 112 mesh the reference changes by at most 0.04 (NACA 0012),
0.05 (NACA 2412) and 0.20 (NACA 0006) at the sample points.

The table gives the mean of the root-mean-square $C_p$ error of the six panels of each case
(the six panels of one mesh at one incidence have equal weight), for bands of $R$.
The last column gives the number of cases where Green-Gauss alone is more accurate.

| $R$ | Cases | Green-Gauss | Directional | Ramp 0.7 to 0.9 | Green-Gauss better |
| --- | --- | --- | --- | --- | --- |
| below 0.7 | 12 | 0.085 | 0.114 | 0.085 | 12 |
| 0.7 to 0.9 | 12 | 0.130 | 0.106 | 0.104 | 4 |
| 0.9 to 2 | 42 | 0.218 | 0.106 | 0.106 | 11 |
| 2 to 5 | 48 | 0.543 | 0.137 | 0.137 | 0 |
| above 5 | 72 | 35.716 | 0.765 | 0.765 | 0 |

Over all 186 cases the mean error is 14.029 with Green-Gauss alone, 0.369 with the directional
fit alone, 0.501 with the earlier ramp from 4.3 to 5.4 radii and 0.367 with the ramp from 0.7 to 0.9.
A search on a grid of 0.05 radius gives the lowest mean, 0.367, for limits near 0.75 and 0.8.
For NACA 0012 and 2412 alone the best start is 0.7 and the best end is 0.75 to 0.85.
Ventorum uses 0.7 and 0.9: a finite width keeps the operator continuous in the sweep offset.
Where Green-Gauss is better above $R = 0.9$, it is better by at most 0.03, all at 45 deg sweep and mostly at 4 deg.
With cosine span spacing and 16 or more strips, NACA 0012 and 2412 at 30 deg sweep give $R$ below 0.5,
so these results do not change. At 45 deg the 16-strip cosine mesh gives $R$ from 0.70 to 0.78 for these two sections.
The thin NACA 0006 nose gives $R$ from 0.95 to 3.1 on the same cosine meshes.
The large errors above $R = 5$ come from NACA 0006: 36 chord panels do not resolve its nose
radius of 0.004 chord, and both methods have errors of order 1 there.
These limits are tested only for these three sections, the two incidences and rows 0 to 2.
The script that produces the numbers is kept with the evidence of this change.

For the odd field $\mu=y$ with unit slope, the exact gradient is
$\mathbf{e}_y-n_y\mathbf{n}$. The full directional rows give it to round-off.
Inside the ramp the blend gives an error between that of Green-Gauss and zero.

The trust check estimates the radius from the input section, which can differ slightly from the mesh fit.
It warns whenever the half-strip offset exceeds five input nose radii, also with the directional fit.
This warning is about the rows aft of rows 0 to 2. There the gradient stays Green-Gauss,
and a wide root strip can still give large local pressure errors. The trust score covers integrated loads.
Compare pressure at fixed local $x/c$ and span fraction on the same side of the wing.
Use a narrower root strip, for example the default cosine span spacing.

### Pressure Coefficient

Without body rates, the local pressure coefficient $C_p$ is determined from Bernoulli's equation:

$$C_p = 1 - \frac{\|\mathbf{V}_{\text{surf}}\|^2}{V_{\infty}^2}$$

With body rates the flow is steady in the body frame but not in the earth frame. The unsteady Bernoulli equation in the earth frame then gives

$$C_p = \frac{\|\mathbf{V}_k(\mathbf{x})\|^2 - \|\mathbf{V}_{\text{surf}}\|^2}{V_{\infty}^2}, \qquad \mathbf{V}_k(\mathbf{x}) = V_\infty \hat{\mathbf{d}} - \boldsymbol{\Omega} \times (\mathbf{x} - \mathbf{x}_{\text{ref}}),$$

where $\mathbf{V}_k$ is the local onset velocity (the velocity of the body point with the opposite sign). Without rates $\|\mathbf{V}_k\| = V_\infty$ and the two forms are the same. The [Ventorum-3DP chapter](ventorum_3dp.md) gives the derivation and the check on a sphere that flies a circle.

## Force and Moment Integration

### Near-Field Surface Integration

The total aerodynamic force vector in geometry axes is obtained by integrating surface pressure over all panels:

$$\mathbf{F} = \sum_{i=1}^{N} -C_{p, i} \, q_{\infty} \, A_i \, \hat{\mathbf{n}}_i$$

where $q_{\infty} = \frac{1}{2} \rho_{\infty} V_{\infty}^2$.

The aerodynamic coefficients in stability/wind axes are:

$$C_L = \frac{\mathbf{F} \cdot \hat{\mathbf{l}}_{\text{wind}}}{q_{\infty} S_{\text{ref}}}, \quad C_Y = \frac{\mathbf{F} \cdot \hat{\mathbf{y}}_{\text{wind}}}{q_{\infty} S_{\text{ref}}}, \quad C_{D, \text{pressure}} = \frac{\mathbf{F} \cdot \hat{\mathbf{u}}_{\text{wind}}}{q_{\infty} S_{\text{ref}}}$$

where $\hat{\mathbf{u}}_{\text{wind}} = [\cos\alpha \cos\beta, -\sin\beta, \sin\alpha \cos\beta]^T$, $\hat{\mathbf{l}}_{\text{wind}} = [-\sin\alpha, 0, \cos\alpha]^T$, and $\hat{\mathbf{y}}_{\text{wind}} = \hat{\mathbf{l}}_{\text{wind}} \times \hat{\mathbf{u}}_{\text{wind}}$.

In ground effect, the strip loads of the outermost strip of a closed tip are not resolved (sharp-edge feature); $C_L$ and $C_m$ are not affected by more than the mesh error.

### Moments

The total aerodynamic moment vector about the reference point $\mathbf{r}_{\text{ref}}$ in geometry axes is:

$$\mathbf{M} = \sum_{i=1}^{N} (\mathbf{p}_{c, i} - \mathbf{r}_{\text{ref}}) \times \left(-C_{p, i} \, q_{\infty} \, A_i \, \hat{\mathbf{n}}_i\right)$$

Here $\mathbf{p}_{c, i}$ is the area centroid of panel $i$ (from its projected corners, as for the far-field expansion). The force of a constant $C_p$ on a flat panel acts at this point. On a skewed or tapered panel it differs from the corner mean (the collocation point) by a fraction of the panel size, so the corner mean as the arm gives a moment error that falls with the square of the panel size. The CPU and GPU integrations and the viscous coupling use the area centroid. The onset velocity of the body rates stays at the collocation point.

Moments follow the standard flight-dynamics body axis convention (AVL style):

$$C_l = -\frac{M_x}{q_{\infty} S_{\text{ref}} b_{\text{ref}}} \quad (\text{right wing down positive})$$

$$C_m = +\frac{M_y}{q_{\infty} S_{\text{ref}} c_{\text{ref}}} \quad (\text{nose up positive})$$

$$C_n = -\frac{M_z}{q_{\infty} S_{\text{ref}} b_{\text{ref}}} \quad (\text{nose right positive})$$

### Quarter-chord moment of a thin cambered wing

The pressure integral (Katz and Plotkin, 2001, chapter 12) gives
$M_y=\sum_i [(z_i-z_{\rm ref}) F_{x,i}-(x_i-x_{\rm ref}) F_{z,i}]$.
An upward force ahead of the reference gives a nose-up moment.
The same force aft of the reference gives a nose-down moment.
An error that moves load from one part of the chord to the other
can have little effect on lift and a large effect on $C_m$.

The check in `tests/test_camber_line_mesh.py` uses a rectangular
NACA 2402 wing of aspect ratio 8 at 5 deg. It uses the quarter chord
on the chord line for both the moment and the ground height.
It sums the pressure forces at the centres of the rectangular wing's
skin panels. The flat tip cap contributes only a side force.

In free air and at $h/c=0.2$, refine the cosine chord at fixed span
resolution. Compare the same intervals of $x/c$ on each grid.
The nose gives less nose-up moment as the mesh gets finer.
The aft part of the wing gives more nose-down moment even when the
rows nearest the trailing edge are excluded. Both changes make
$C_m$ more negative. The test also compares the result with the
mean-line vortex lattice on the same wing.

The two-dimensional section has no tips. In ground effect the
finite wing retains a spanwise variation in load. Increasing the
aspect ratio moves the panel moment toward the section value.
Use the large-aspect-ratio limit of the lattice for the comparison
with the two-dimensional references. The explicit mirror check in
`tests/test_panel3d_images.py` tests the ground images separately.
It solves for the wing and its reflection with independent unknowns
and compares the pressure and moment on the real wing.

### Far-Field Trefftz Plane Induced Drag

Near-field pressure drag integration on coarse meshes can suffer from numerical discretization noise. Ventorum-3DP also computes the induced drag in the downstream Trefftz plane, the plane normal to the wake direction (the body $x$ axis in free air, the free stream in ground effect).

Each wake strip $s$ carries circulation $\Gamma_s = \mu_{w, s}$. The trailing edge of each strip is projected on the Trefftz plane; its two ends carry 2D point vortices, $+\Gamma_s$ at the end with the larger projection on $\hat{\mathbf{n}}_w \times \hat{\mathbf{d}}$ ($\hat{\mathbf{n}}_w$ the strip normal on the upper side, $\hat{\mathbf{d}}$ the wake direction) and $-\Gamma_s$ at the other end. For a horizontal surface this is the end with the larger $y$. The normal wash $w_{n, s}$ is evaluated at the control-point span fraction of the strip, $\mathbf{q}_s = \mathbf{p}_{l, s} + f_s (\mathbf{p}_{r, s} - \mathbf{p}_{l, s})$ with $f_s = (\eta_{\text{mid}, s} - \eta_{l, s}) / (\eta_{r, s} - \eta_{l, s})$ from the spacing parameter (defaulting to $0.5$ when a mesh carries no spacing metadata, and flipped to $1 - f_s$ when the strip ends reverse). On cosine-family span spacings, this is the midpoint in the angle parameter, not the geometric midpoint of the strip; the two differ most on the clustered tip strips. In ground effect the image vortices (the ends reflected in the ground, with opposite circulation) add their normal wash (method of images), so the induced drag falls near the ground.

The strip ends are merged per trace node before the Biot-Savart sum. Two strip ends at the same position (strips that share a mesh node, or ends that coincide to $10^{-9}$ of the trace extent, `TREFFTZ_NODE_TOLERANCE`) are one node. The node carries one 2D vortex with the sum of the signed strip circulations that end or start there (the net jump $\Gamma_s - \Gamma_{s+1}$ at an interior node), as the trailing legs of a vortex lattice. Strips of different surfaces that do not share a node stay separate. Each node has one core radius $r_{c, v} = 0.01 \, \min l_s$ over the strips adjacent to the node (one strip at a free end), where $l_s$ is the 3D length of the trailing-edge segment of strip $s$ before projection (`TREFFTZ_CORE_FRACTION`, equal to `CORE_RADIUS_FRACTION`). The image vortices use the same nodes and take the core radius of their source node. The squared distance in the Biot-Savart kernel is $r^2 + r_{c, v}^2$. A core from the adjacent strips, instead of a global mean, keeps the core small next to the narrow tip strips of a fine mesh. The core changes the wash only near a node, where a vortex lies close to an evaluation point.

The merge is necessary because two vortices with different cores at one node do not cancel. With one core per strip end, an interior node next to a narrow strip of width $w$ and a wide strip of width $W$ (with $0.01 \, W > w / 2$) carries $+\Gamma$ with a small core and $-\Gamma$ with a large core. At the evaluation point of the narrow strip the difference gives a false wash proportional to the full strip circulation, not to the jump. The mesh builder makes such narrow strips at control-surface edges, and the false wash made the Trefftz drag of a flapped wing change erratically with the spanwise panel count. With the merge, a strip split into two strips of width ratio 0.01 with equal circulation gives the wash of the unsplit strip (`tests/test_panel3d_trefftz_nodes.py`). On equal neighbour strips the merged core is the old core, so the values change only at round-off level.

Reason for the control-point fraction, and its limits. The vortex lattice evaluates its Trefftz wash at the span fraction of its control points (see [Forces and moments](forces_and_moments.md)). There the fraction has a quadrature argument: the boundary condition is set at that point, and on cosine-family spacings it is the Multhopp and quasi-vortex-lattice point of the Cauchy kernel of the trailing vortices (Multhopp 1950; Lan 1974). In the panel method the argument does not carry over directly. The strip doublet $\Gamma_s$ comes from the trailing-edge panels, and their collocation points are the panel centroids, near the geometric midpoint of the strip. The panel method uses the control-point fraction as a method choice: it gives the same Trefftz rule as the vortex lattice on the same spanwise spacing, and it converges on the wings below. Ventorum does not claim second-order spanwise convergence for it.

Measured spanwise convergence (NACA 0012 sections, $\alpha = 4$ deg, Morino Kutta condition, 16 chordwise panels, default spanwise spacing, 8, 16, 32 and 64 spanwise panels per semi-span; wings of the verification report: the rectangular wing of V13, the swept wing of V4 at 30 deg and the tapered wing of V2 with taper 0.5). The observed order is $p = \log_2((f_n - f_{2n}) / (f_{2n} - f_{4n}))$ of the Trefftz $C_{Di}$, for the pairs 8-16-32 and 16-32-64:

:::{include} ../_measured.inc
:start-after: <!-- span-convergence:start -->
:end-before: <!-- span-convergence:end -->
:::

The order is between 1 and 2 and rises with the panel count, so the meshes are not yet in a clear asymptotic range. The script `validation/document_numbers.py` runs `make_solver("panel3d").solve` on these wings.

The far-field induced drag and yawing moment use the same evaluation points $\mathbf{q}_s$:

$$D_i = -\frac{1}{2} \rho_{\infty} \sum_{s=1}^{N_{\text{strips}}} \Gamma_s \, w_{n, s} \, l_s$$

$$C_{Di, \text{trefftz}} = \frac{D_i}{q_{\infty} S_{\text{ref}}}$$

The product $w_{n, s} \, l_s$ uses the in-plane normal $\hat{\mathbf{d}} \times (\mathbf{p}_r - \mathbf{p}_l) / l_s$, so it equals the normal wash times the length of the segment projected on the Trefftz plane, also for a swept trailing edge.

**References:** Multhopp, H. (1950), *Methods for calculating the lift distribution of wings (subsonic lifting-surface theory)*, ARC R&M 2884; Lan, C. E. (1974), *A quasi-vortex-lattice method in thin wing theory*, Journal of Aircraft, 11(9), 518-527.

## Symmetry Folding about y = 0

When a configuration is symmetric about the x-z plane, the problem can be solved on a right-half mesh (`PanelMesh.half=True`). This halves the number of unknowns $N$. The assembly computes the self and mirror influences of the half mesh, $4 (N/2)^2 = N^2$ entries for $\mathbf{B}$ and $\mathbf{C}$ instead of $2 N^2$: half the assembly work of the full mesh. One factorization of an $N/2$ system costs one eighth of a full factorization; a symmetric condition needs only the symmetric system (one eighth), and a condition with sideslip or rates needs both systems (one quarter).

The solver uses two systems on the half mesh:
1. Symmetric system: Unit onsets $u$, $w$, and $q$ produce symmetric normal velocity on the surface. Doublets and sources on the left-half mirror panels have equal strengths:

$$\mu_{\text{mirror}} = +\mu, \quad \sigma_{\text{mirror}} = +\sigma$$

The symmetric aerodynamic influence matrix and source matrix add the influence of the mirror panels:

$$\mathbf{A}^{\text{sym}} = \mathbf{A}_{\text{self}} + \mathbf{A}_{\text{mirror}}, \quad \mathbf{B}^{\text{sym}} = \mathbf{B}_{\text{self}} + \mathbf{B}_{\text{mirror}}$$

2. Antisymmetric system: Unit onsets $v$, $p$, and $r$ produce antisymmetric normal velocity on the surface. Doublets and sources on the left-half mirror panels have opposite strengths:

$$\mu_{\text{mirror}} = -\mu, \quad \sigma_{\text{mirror}} = -\sigma$$

The antisymmetric matrices subtract the mirror panel influences:

$$\mathbf{A}^{\text{asym}} = \mathbf{A}_{\text{self}} - \mathbf{A}_{\text{mirror}}, \quad \mathbf{B}^{\text{asym}} = \mathbf{B}_{\text{self}} - \mathbf{B}_{\text{mirror}}$$

Any flight condition with sideslip or asymmetric rates is evaluated by linear superposition of the symmetric and antisymmetric unit solutions. The post-processing (surface gradient, forces, Trefftz drag) runs on the reconstructed full mesh; the right-half and mirror panels have the same order, and the builder metadata of the mesh (strip index, chordwise index, side, node station) is kept.

## Ground Effect by Method of Images

Near flat ground, Ventorum-3DP models the ground plane using the classical method of images (Wieselsberger 1921; Katz and Plotkin 2001).

### Ground Plane and Image Geometry

The aircraft remains in its body geometry axes while the ground plane orientation moves with attitude $(\alpha, \beta, \phi)$. The unit normal pointing from the ground to the aircraft is $\hat{\mathbf{k}} = \text{ground\_normal}(\alpha, \beta, \phi)$. The ground plane satisfies $\mathbf{x} \cdot \hat{\mathbf{k}} = o$, where $o = \mathbf{r}_{\text{ref}} \cdot \hat{\mathbf{k}} - h$. An explicit ground plane (normal and offset) can replace `condition.h`, as for the vortex lattice.

An image body is placed below the ground plane by reflecting every panel corner across the ground:

$$\mathbf{x}' = \mathbf{x} - 2 (\mathbf{x} \cdot \hat{\mathbf{k}} - o) \hat{\mathbf{k}}$$

The loop order of the reflected panel vertices is reversed to preserve an outward-pointing unit normal on the image body: $\hat{\mathbf{n}}' = \mathcal{R} \hat{\mathbf{n}}$.

The default far-field kernel is a second-moment expansion about the panel centroid; in the tested cases it agreed with exact integration within about 0.03 % in lift and induced drag and about 0.1 % in the moment, in free air and in ground effect, also at fine spanwise meshes. In ground effect the largest differences are 0.0044 % in lift, 0.035 % in the moment and 0.0073 % in induced drag at h/c 0.2, and 0.029 %, 0.022 % and 0.031 % at h/c 0.1. Use `far_ratio=inf` for reference values. The trust note that quotes these figures is for lifting-surface results; its figures are lifting-surface figures, so a body-alone result does not get it.

### Boundary Condition and Mirror Signs

To make the ground plane a stream surface ($\mathbf{V} \cdot \hat{\mathbf{k}} = 0$ on the ground), the image body carries:
* Equal source strength: $\sigma' = +\sigma$
* Equal doublet strength: $\mu' = +\mu$

Because the outward normal of the image panel is the mirror image of the real panel normal ($\hat{\mathbf{n}}' = \mathcal{R} \hat{\mathbf{n}}$), equal source and doublet strengths cause the normal velocities from the real and image panels to cancel exactly at the ground plane.

The wake image follows the wake: each wake panel is reflected across the ground plane with doublet strength $\mu_w' = \mu_w$. The wake follows the free stream, parallel to the ground, so the wake and its image do not cross.

### Attitude Dependence and Condition Grouping

In ground effect, the relative orientation and distance between the aircraft and the ground depend on the attitude $(\alpha, \beta, \phi)$ and height $h$, and the wake follows the free stream. Consequently, the influence matrix depends on attitude and height. Linear superposition of the six unit onsets remains valid for a fixed attitude and height.

The method `solve_conditions` groups flight conditions by configuration (ground normal, ground offset and wake direction), factorizes the system once per group, and evaluates all conditions within that group. This is the direct ground solve. The default ground solve (`panel_ground_solver="auto"`) uses a Krylov method for CPU configurations with the Morino Kutta condition: the first configuration at each reference-point ground height is factorized as an anchor, and GMRES, preconditioned by the anchor LU, solves the later configurations at that reference-point height without a new factorization. Free air, the GPU backend and the pressure Kutta condition use the direct solve (see the Ventorum-3DP chapter, section *Krylov solve in ground effect*).

Any geometry or wake touching or crossing below the ground plane raises a `GroundStrikeError` (a `ValueError`).

## Combined Symmetry and Ground Effect

When solving a symmetric aircraft in ground effect on a half mesh (`PanelMesh.half=True`), four-fold images are used:
1. Real right-half body above ground: $\mathbf{A}_{\text{self}}, \mathbf{B}_{\text{self}}$
2. Y-mirror body (left wing) above ground: $\mathbf{A}_m, \mathbf{B}_m$
3. Ground-mirror body (right wing) below ground: $\mathbf{A}_g, \mathbf{B}_g$
4. YG-mirror body (left wing) below ground: $\mathbf{A}_{yg}, \mathbf{B}_{yg}$

For symmetric onsets ($u, w, q$):

$$\mathbf{A}^{\text{sym}} = \mathbf{A}_{\text{self}} + \mathbf{A}_m + \mathbf{A}_g + \mathbf{A}_{yg}, \quad \mathbf{B}^{\text{sym}} = \mathbf{B}_{\text{self}} + \mathbf{B}_m + \mathbf{B}_g + \mathbf{B}_{yg}$$

For asymmetric onsets ($v, p, r$):

$$\mathbf{A}^{\text{asym}} = \mathbf{A}_{\text{self}} - \mathbf{A}_m + \mathbf{A}_g - \mathbf{A}_{yg}, \quad \mathbf{B}^{\text{asym}} = \mathbf{B}_{\text{self}} - \mathbf{B}_m + \mathbf{B}_g - \mathbf{B}_{yg}$$

The four-fold images need a configuration that is symmetric about $y = 0$: the ground normal and the wake direction must have no $y$ component. With bank ($\phi \neq 0$) the ground normal has a $y$ component, and with sideslip the free-stream wake has one. In these cases the half-mesh solver solves the full mesh of the configuration instead (a full-mesh solver built once, when needed; its factorizations count in the factorization count) and returns the distributions of the right half. The assembly of a symmetric configuration in ground effect is again half the work of the full mesh, and its factorization one eighth.

### Assembly of the parity systems

The solver does not keep the separate matrices of the equations above. A pair kernel evaluates each panel and its mirror (or its image) for the same collocation point and writes only the sum $\mathbf{C}_a \pm \mathbf{C}_b$ of the system that is factorized. The source matrices are not kept either: they enter the solution only through the products $-(\mathbf{B}_a \pm \mathbf{B}_b)\,\boldsymbol{\sigma}_{\text{unit}}$ with the source strengths of the unit onsets, so the kernel adds each source influence, times the unit source strengths, directly to the right-hand sides of its collocation point. The solver keeps the free-air parity matrix of the body without the wake ($\mathbf{C}_{\text{self}} \pm \mathbf{C}_m$, or $\mathbf{C}_{\text{self}}$ on a full mesh) for the later configurations. For each system of a configuration it copies this matrix, adds the image parity matrix $\mathbf{C}_g \pm \mathbf{C}_{yg}$ in ground effect, adds the summed wake strip influences of the same parity to the trailing-edge columns, and factorizes the result (on the CPU in place, without a second copy). The mathematical system is the same as with separate matrices; only the order of the floating-point additions changes (for example, the wake strips are added after the parity sum), so the results agree to round-off. The GPU kernels compute in float64 and round the parity matrix to the solve precision in blocks of rows.

### Accuracy at the trailing edge and on the GPU

The last upper and lower panels can be close together. Their doublet
influences nearly cancel. All panel kernels (the numpy reference, Numba,
Warp and PyTorch) check for cancellation in the solid angle of van
Oosterom and Strackee (1983).
Let $\mathbf v_i$ point from the target to corner $i$ of a triangle,
with $r_i=\|\mathbf v_i\|$. Each of the four terms of the denominator
has magnitude at most $r_0 r_1 r_2$. The kernel compares their rounding
scale $4\epsilon r_0 r_1 r_2$ with $10^{-12}$ times the larger
absolute argument of the two-argument arctangent. Here $\epsilon$ is
the machine epsilon of the arithmetic of the evaluation. The numpy and
Numba kernels compute in float64 for both input precisions. The Warp
and PyTorch kernels evaluate the triangle solid angles in float64 also in
their float32 developer paths (see below); they store the results rounded
to the output precision. A float32 kernel evaluates the solid angle in
float32 arithmetic only for an input coarser than float32, such as
float16, because such inputs have no float64 panel frame for the band.

If the rounding scale is larger and two dot products are negative,
label their common corner 0 by cyclic permutation. The third dot
product must be nonnegative. Set $\mathbf u=\mathbf v_0/r_0$. Off
the panel corners, $r_0>0$. Divide both arguments by $r_0$ to get the
equivalent denominator

$$
r_1 r_2 + r_2 \mathbf u\cdot\mathbf v_1
+ r_1 \mathbf u\cdot\mathbf v_2 + \mathbf v_1\cdot\mathbf v_2
= (\mathbf v_1 + r_1\mathbf u)\cdot(\mathbf v_2 + r_2\mathbf u).
$$

The right side adds nearly opposite vectors first. It avoids subtraction
of large products for a target near the centre of a thin panel. The two
forms are equal in exact arithmetic. This regrouping is our own
derivation; it is not taken from a published source.
The on-plane limit is unchanged.

Near a long panel edge the exact dot product of the two residual vectors
is of order $h^2$, with $h$ the target height in m. The rounding error of
the residual vectors does not fall with $h$. In float32 it can be larger
than this dot product, so the error in the solid angle grows as the height
falls. The Warp and PyTorch float32 kernels therefore evaluate the two
triangle solid angles in float64. They use the original float64 target
coordinates and the float64 panel frame (centroid, axes and local corners)
that the band test already stores. They keep the cancellation test with the
float64 machine epsilon, the same regrouped form and the same sign branches.
They round the sum of the two triangle solid angles to float32. The source
edge sums and the far-field formulas stay in the kernel precision. The
numpy and Numba arithmetic is unchanged, and the float64 results of all
four backends are unchanged. The float32 tests of these kernels
(`tests/test_panel3d_float32_refusal.py`) check targets $2^{-21}$ m above
and below the corners, the edge midpoints and the centre of a 50 m by
1/16 m rectangle moved 123.456 m along its long side. On each GPU backend
the float32 doublet potential must agree with the float64 reference on the
same float32 input values to $10^{-5}$ of the largest entry.

The float32 GPU solve uses one step of mixed-precision iterative refinement
(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002,
chapter 12, and [Carson and Higham, 2018, Algorithm 1.1](https://doi.org/10.1137/17M1140819)).
For each parity system the solver computes the initial unit doublets
$X_0$ with a float32 LU factorization. It forms the residual
$R=b_{64}-A_{64}X_0$ on the device from the original source sums,
body panels, ground images and wake strips. It solves for a correction
with the same float32 factors and all columns of $R$ together.
The solver adds the correction to $X_0$ in float64. It uses this sum
for the surface gradient because division by a short panel length
amplifies the rounding error in a doublet difference.
The pressure Kutta condition solves the same systems for the
sensitivities to the wake strip strengths. These solves get the same
refinement step, with the strip influences as right-hand sides.

The device stores the corrected unit doublets in float32. The dispatch
record gives the relative residual of each of these rounded columns
against the original float64 system. The correction and the check each
evaluate the doublet influence in blocks of rows. Neither needs a second
dense factorization or a stored float64 matrix. For $N$ panels and $K$
right-hand sides (unit onsets or wake strips), each pass costs $O(N^2)$
influence evaluations and $O(N^2 K)$ arithmetic operations. The
$O(N^3)$ work stays in float32.
One correction does not guarantee convergence for an ill-conditioned
system. A small residual alone does not bound the pressure error.

A manual selection of the optional Tenuon GPU kernels changes the dense
solve of the float64 path. For a system of 256 rows or more, the Tenuon
`DenseLU` operator factorizes the matrix in float32 and refines the
solution: it computes the residual and the update in float64 and repeats
the step until the residual of each column passes a test at the float64
round-off level. This is the mixed-precision iterative refinement of
Julie Langou, Julien Langou, P. Luszczek, J. Kurzak, A. Buttari and
J. Dongarra (*Exploiting the performance of 32 bit floating point
arithmetic in obtaining 64 bit accuracy*, Proc. SC 2006, also
[technical report UT-CS-06-574](https://library.eecs.utk.edu/files/ut-cs-06-574.pdf));
see also Higham (2002, chapter 12). The $O(N^3)$ work stays in float32.
The refinement gives the accuracy of a float64 LU for a matrix that is not
too badly conditioned. The residual test bounds the backward error, so the
error of the solution can grow with the condition number of the system. If
the refinement does not converge, Tenuon solves the system with a float64
LU. The dispatch record gives the largest number of refinement steps and
tells if this fallback ran. The GPU time march uses the same operator for
its systems.

#### Round-off in independent float64 solves

The CPU and GPU can round a doublet influence differently near a thin
trailing edge. The local coordinates and the terms of the solid angle
enter sums that nearly cancel. A fused multiply-add can change the last
digits. The source sums also depend on the order of addition.
The two factorizations can therefore start with slightly different
matrices and right-hand sides.

Consider one unit onset or one wake strip. Let $A$ include the wake
columns and let $b$ include the sign of the right-hand side. For a
reference solution $x$ and a second solution $\hat x$, define
$r=b-Ax$, $\hat r=\hat b-\hat A\hat x$, $\Delta b=\hat b-b$ and
$\Delta A=\hat A-A$. Subtraction gives

$$
A(\hat x-x)=\Delta b-\Delta A\hat x+r-\hat r.
$$

For a nonsingular matrix, $\|A^{-1}\|_2=1/\sigma_{\min}(A)$.
Thus the measured perturbations give the following bound
(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
2002, chapters 7 and 9).

$$
\|\hat x-x\|_2 \le
\frac{\|\Delta b\|_2+\|\Delta A\hat x\|_2+\|r\|_2+\|\hat r\|_2}
     {\sigma_{\min}(A)}.
$$

The bound applies to the doublets. On panels without the pressure
Kutta edge correction, the change in surface velocity is
$-\mathbf G\,\Delta\boldsymbol\mu$ for the same onset flow.
A row of $\mathbf G$ divides differences by a local length.
Short panels can thus amplify the error again. Without body rates,
the pressure change is $-(\hat{\mathbf V}+\mathbf V)\cdot\Delta\mathbf V/V_\infty^2$.

On the swept wings of `test_wide_root_pressure_solve` (symmetry, pressure
Kutta condition), the float64 Numba and Warp pressures differ by much more
than the doublets. The bound above covers the doublet difference. When only
the body doublet matrix differs between the backends, the pressure
difference stays the same size. When only the LU factorization and solve
differ, it is much smaller. The roll damping derivative $C_{l_p}$ of a
rectangular NACA 0006 wing shows the same behaviour.

The tests in `tests/test_panel3d_float64_parity.py` check each stage to
$10^{-12}$ relative to the largest entry: the assembly against NumPy, the
LU factors with the returned pivots against their input matrix, and the
residuals of the solves. They also require that the bound above stays at
the round-off scale $n\epsilon\,\kappa_2(A)\,\|x\|_2$ times a fixed factor.
They also check roll damping with the same doublets on both backends.

The strict $10^{-12}$ pressure comparison remains an expected failure.
The regression check for pressure and velocity uses
$n\epsilon\,\kappa_2(A)$, where $n$ is the system size and $\epsilon$
is the float64 machine epsilon. This scale allows $n\epsilon/2$ for
each solve and uses $\kappa_2(A)=\|A\|_2/\sigma_{\min}(A)$ for
amplification. It gives no guarantee for the surface gradient or the
nonlinear pressure iteration.

## Root Section of a Symmetric Surface with Dihedral

The mesh builder (`ventorum.panel3d.mesh`) puts each section in the plane of the local chord direction and the local normal of the lattice surface, so the section thickness follows the dihedral. At the root of a symmetric surface the vortex lattice twists the section about the $y$ axis, so the root section lies in the plane $y = 0$ with the normal $z$: it is the cut of the two half wings at the plane of symmetry (a miter joint). The local surface of the first panel row has the normal $(0, -\sin\Gamma, \cos\Gamma)$, with $\Gamma$ the dihedral of that row. A thickness $t$ along $z$ is therefore only $t\cos\Gamma$ normal to the surface, and the half wing loses volume in its first panel row.

The option `scale_root_thickness` of `mesh_lifting_surface` and `mesh_aircraft` (setting `panel_scale_root_thickness`, default True, an owner decision) corrects this. It writes the root section as camber line plus offsets, $z_{u,l} = z_c \pm h$, and multiplies the offsets by $1/\cos\Gamma$:

$$z_{u,l}' = z_c \pm \frac{h}{\cos\Gamma},$$

with $\Gamma = \operatorname{atan2}(\Delta z, \Delta y)$ of the reference line from the root station to the next station. The thickness normal to the local surface then equals the section thickness. The camber line does not move, so the leading-edge and trailing-edge nodes stay on the lattice points.

Properties of the scaled root section:

* Symmetric section, no root twist: a root node at the offset $h$ is at the normal offset $h$ and at the span coordinate $h\tan\Gamma$ of the first panel row. The ruled panels of the row are parallel to the span axis, and the row is a prism cut by the plane $y = 0$. The volume of the half wing equals the volume of the same wing with zero dihedral to round-off (`tests/test_panel3d_mesh.py`). Without the option, a 30 deg half wing has less volume; the loss is in the first panel row, so it depends on the spanwise panel count.
* Cambered section: the miter plane cuts the cambered slab at an angle. The volume difference to the zero-dihedral wing is $-\left(\sin\Gamma + \tfrac{1}{2}\tan\Gamma\,(1 - \cos\Gamma)\right) Q$, with $Q = \int t\,z_c\,\mathrm{d}x$ the first moment of the section area about the chord line (in chord units, times the chord cubed for a volume). This is the geometry of a miter of a cambered surface, not a mesh error: an exact miter, which also scales the camber line, gives $-\tan\Gamma\,Q$. A test checks the formula on a NACA 2412 half wing.
* Root twist $\theta$: before the scaling, the thickness normal to the surface is $t\cos\Gamma/\sqrt{1 - \sin^2\theta\,\sin^2\Gamma}$. The factor $1/\cos\Gamma$ leaves an error of second order in $\theta$.
* No effect: a surface with zero dihedral at the root (the mesh stays bit for bit the same), a one-sided surface (its root section is normal to its span axis, for example a vertical fin with $\Gamma = 90$ deg) and a symmetric surface whose first panel row is vertical (the two halves coincide and there is no miter).
* A deflected control surface at the root deflects the scaled section: the hinge point at half the local thickness does not move.
* Steep first panel row: the factor $1/\cos\Gamma$ is not capped (an owner decision). Above $\Gamma = 60$ deg (`ROOT_SCALE_WARN_DIHEDRAL_DEG`, a factor above 2) the builder applies it and issues a `UserWarning`: the root section is strongly scaled and the result needs a spanwise convergence study. A comparison with `scale_root_thickness=False` is not a check there, because the unscaled root pressure is singular at 60 deg and above. The root thickness scaling is not verified above 75 deg dihedral (lift can change by more than 10 %).
* Without the option (`scale_root_thickness=False`), a steep first panel row can make the two halves of the surface pass through each other near the root (see the self-intersection check below). The solver refuses such a mesh.
* Steep root without the option: at a first-row dihedral of 60 deg or more (`STEEP_ROOT_DIHEDRAL_DEG`, a code setting, not a calibrated value) and `scale_root_thickness=False`, the root section is too thin normal to the surface and the pressure coefficient at the root is singular. `check_mesh` accepts such a mesh when the two halves do not cross, and the lift can then still change erratically with the spanwise panel count (the two halves come near contact). The builder therefore issues a `RuntimeWarning`, and the trust score of a 3D panel solve gets a warning that names the singular root pressure, with the cap penalty `PANEL3D_PENALTY_STEEP_ROOT_UNSCALED` (0.40, factor `mesh_adequacy`, in `ventorum.core.trust`; a choice, not a calibrated value). Alone it gives the rating LOW.
* Steep root with the option (the default): at a first-row dihedral of 60 deg or more the mesh is valid, but the lift converges slowly with the spanwise panel count. The trust score of a 3D panel solve gets a note (without a penalty) that the result needs a spanwise convergence study: solve with at least two spanwise panel counts and compare the lift.

### Fold guard

Two neighbour section planes that are not parallel cross on a line parallel to $x$. The root plane $y = 0$ and the next plane (normal to the span) cross at about $d / \tan\Gamma$ from the reference line, with $d$ the width of the root strip. When the section reaches past that line ($t > d / \tan\Gamma$, with $t$ the largest offset of the section from the chord line), the nodes of the second station lie beyond the root plane and the root strip folds: the surface passes through itself. The cosine spanwise spacing makes the root strip narrow, so a wing with a few degrees of dihedral folds on fine spanwise meshes (and the first panel row of the scaled root section is then no prism either). The same can happen at a dihedral break.

The fold guard of the mesh builder (`fold_guard=True`, default) processes the stations from the root outward. The plane of station $j$ (normal: its span axis $\mathbf{a}_j$ in the y-z plane, through its quarter-chord point $\mathbf{q}_j$) must keep every node of station $j - 1$ on its inboard side, and the plane of station $j - 1$ every node of station $j$ on its outboard side, each by at least `FOLD_MARGIN` (0.05, a method choice) times the station spacing $d_j$. A node of station $j$ at the offset $s$ along $\mathbf{m}_j = \hat{\mathbf{x}} \times \mathbf{a}_j$ (with the twist $T$, $s = c\,(z \cos T - (x - 0.25)\sin T)$) has the distance

$$(\mathbf{q}_j - \mathbf{q}_{j-1}) \cdot \mathbf{a}_{j-1} + s \, \mathbf{m}_j \cdot \mathbf{a}_{j-1}$$

from the plane of station $j - 1$. When the condition fails, the axis angle of station $j$ moves toward the angle of station $j - 1$ by the largest fraction that passes (bisection). The guarded station keeps its leading- and trailing-edge nodes (the lattice points); only its thickness direction turns. With `scale_root_thickness` its offsets from the camber line grow by $1/\cos B$, with $B$ the angle between the guarded plane and the plane normal to the span, as at the root. A station that does not fold keeps its plane bit for bit, so coarse meshes do not change.

`check_mesh` detects a fold from the same station planes: for each pair of neighbour station rows (`node_station`) with different planes, a node of the outboard row on the inboard side of the inboard plane (or the reverse) marks the panels at that node as folded (`folded`, `n_folded`). Folded panels count in `n_nonconvex` and make `valid_panels` False, so the trust score reports them as folded panels. Two rows in one plane (a control gap) are skipped.

### Self-intersection check

The fold test compares a station row only with its neighbour row. It does not see a surface that passes through itself further away, for example through the plane of symmetry. Without `scale_root_thickness`, at steep dihedral the fold guard tilts only the stations next to a fold; a station that is not tilted puts its upper nodes below $y = 0$ when its span distance $s$ from the root is less than $h\tan\Gamma$, with $h$ the half thickness of the section. The two halves of the symmetric surface then pass through each other. For $t/c = 0.12$ this limit is about $0.10\,c$ at 60 deg and $0.34\,c$ at 80 deg. The influence matrix of such a mesh is not valid, and the lift does not converge with the spanwise panel count.

`check_mesh` therefore also counts self-intersections (`n_self_intersections`, and the component indices in `self_intersecting_components`). Each quadrilateral panel gives the two triangles (0, 1, 2) and (0, 2, 3). The count is the number of pairs (panel edge, triangle) of one component where the edge crosses or touches the triangle and shares no node with the panel of the triangle. The segment-triangle test is the ray-triangle test of Moller and Trumbore (1997), limited to the segment. Its bounds are inclusive (tolerance $10^{-9}$ on the barycentric coordinates and the edge parameter), because the two halves of a symmetric mesh cross exactly on panel edges in $y = 0$. An edge nearly parallel to the triangle plane does not count (triple product below $10^{-6}$ times the product of the three lengths), so coplanar triangles of a tip cap do not count. A half mesh is tested together with its mirror image in $y = 0$; the nodes on $y = 0$ are shared by the two halves. Two different components are not tested against each other: the contact check of distinct closed surfaces does that.

A prefilter keeps the cost low. Each edge and each triangle has its axis-aligned bounding box. A uniform grid (spatial hash) with the median triangle box size as cell size gives the pairs that share a cell; the cell size doubles while a few large boxes (tip caps) fill too many cells. Only the pairs whose boxes overlap go to the exact test. The cost grows about linearly with the panel count; on a desktop CPU a wing of about 10 000 panels takes less than one second (a half mesh twice the time of a full mesh with the same panel count, because of its mirror image). This is the largest part of the mesh check. A private loop over all pairs stays as the reference of the parity tests.

The 3D panel solver runs the count only when `panel_scale_root_thickness` is False. With the root thickness scaling (the default) no test mesh had a self-intersection, so a default geometry build does not pay the cost, and its mesh statistics do not have the keys `n_self_intersections` and `self_intersecting_components`. A direct call of `check_mesh` is an explicit check and always counts.

A count above zero makes `valid_panels` False, and the trust score gives the same penalty as for folded panels. When it runs the count, the 3D panel solver refuses such a mesh with a `ValueError` before the solve. The message names the surface and advises `panel_scale_root_thickness=True` (the default), or a different spanwise panel count or dihedral.

## Solver Family Interface

Ventorum-3DP connects to the solver architecture of Ventorum through the class `PanelMethodSolver` in `ventorum.solvers.panel3d`. Users and automated tools can select it through the factory with `solver="panel3d"`.

### Inputs

The solver takes three standard input objects:
* `Aircraft`: One or more lifting surfaces. Each surface definition contains wing sections. The optional field `WingSection.shape` specifies the airfoil geometry (NACA designation, point array, or `AirfoilShape`). When `shape` is None, the solver defaults to NACA 0012 and reports a warning in the result notes. The functions `aircraft_to_json` and `aircraft_from_json` serialize and restore this field. The mesh fits the section in chord units. See [Section resampling](#section-resampling). A finer mesh resolves the fitted curve. A finer input can still change its curvature.
* Reference values: `ventorum.solvers.panel3d` passes the reference values of the `Aircraft`. A `PanelSolver` made without `S_ref` uses the area of the panels projected on the x-y plane (the panels that face up). If that area is zero (for example a vertical fin alone), it uses pi/4 times the y extent times the x extent of the mesh, the area of an elliptic planform with that span and root chord. This fallback is a code setting, not from a source.
* `FlightCondition`: Free-stream velocity $V_{\infty}$, angles $\alpha$ and $\beta$, density $\rho$, optional ground height $h$, bank angle $\phi$, and angular rates $p, q, r$. The solver also accepts a sequence of flight conditions to execute batch evaluations and sweeps. The keyword `ground` (a `GroundPlane`) replaces `condition.h` for all conditions.
* `SolverSettings`: `n_panels` (spanwise panels per semi-span, as the lattice), `n_chord` (chordwise panels per surface, at least 2, 40 when None), and the panel fields `panel_kutta` ("morino" or "pressure"), `panel_backend` ("auto", "numpy", "numba", "tenuon" or "gpu"), `panel_wake_length` (m; None gives 50 largest chords), `panel_chord_spacing` ("cosine", the default, or "uniform"), `panel_estimate_mesh_error` (False by default), `panel_scale_root_thickness` (True by default; see the root section above), `panel_ground_solver` ("auto", the default, "direct" or "krylov"; see the ground effect section above) and `panel_cache` (True by default; keeps the mesh, the solver and its factorized systems of the last solves). The other solvers ignore the panel fields.

Symmetry plane folding and ground images are used automatically when the geometry and the flight conditions allow them (no sideslip, roll or yaw rate, bank, or deflected antisymmetric control).

Backend "auto" follows the device and precision selection of `ventorum.gpu`, as the lattice solvers do: the device setting "cpu" keeps the solve on the CPU, a CPU worker thread stays on the CPU, and otherwise `ventorum.gpu.use_gpu` decides with the work of the dense systems ($N^2$ influence evaluations per configuration, twice in ground effect). The panel method uses its own rule: the panel cost model of the machine profile when it has one (the GPU is chosen only when it passes the gain margin of the profile), else a default crossover in the panel count (see `ventorum.gpu`). On the GPU the precision is `ventorum.gpu.get_precision()`; on the CPU the compiled Numba kernels are used (they agree with the numpy reference kernels to round-off), or the numpy reference kernels when Numba is not installed.

### Results

The solve returns a standard `SolverResult`:
* `totals`: Integrated aerodynamic coefficients ($C_L, C_D, C_Y, C_l, C_m, C_n$). The reported induced drag $C_{Di}$ comes from the far-field Trefftz plane. The surface force integration provides near-field pressure drag as $C_{Di,\text{nearfield}}$. The near-field pressure drag converges to $C_{Di}$ slowly with the chordwise panel count, most slowly on symmetric sections and in ground effect. Below `PANEL3D_CD_PRESSURE_MIN_N_CHORD` chordwise panels (in `ventorum.core.trust`, with the measured values in its comment) the two drags can differ by more than 5 %, and the trust score gives a note that names the Trefftz $C_{Di}$ as the value to use.
* `spanwise`: Spanwise distributions on each lifting surface. Sectional coefficients ($C_l, C_{d,\text{pressure}}, C_m$) are computed by strip integration of panel pressure forces at the lattice strip stations. Each panel belongs to the lattice strip whose station planes (normal to the span in the y-z plane) enclose its centroid; a mesh with controls (extra stations at the ends of the side-edge transitions, or side closures) maps every panel once. When the mesh carries the strip index of the mesh builder and its strips are the lattice strips, the map uses it. The strip lifts sum to aircraft lift when all strip lift directions coincide with the aircraft lift direction.
* `details["cp"]`: The surface pressure coefficients of the solved mesh panels.
* `details["panel"]`: The panel options used (Kutta option, chordwise spacing and count, wake length in m, half mesh, root-thickness scaling, and the mesh choices `trailing_edge`, `control_edge` and `fold_guard`).
* `totals.trust`: The physical validity trust score. For the 3D panel method, the score evaluates the mesh (`ventorum.core.trust.panel3d_mesh_checks`) and the ground clearance (also the rule for chordwise panels longer than the ground gap). The factor `mesh_resolution` gives the discretization error from the difference of the near-field pressure drag and the far-field Trefftz induced drag (the chordwise panel count `n_chord` is rated by the calibrated error model, factor `error_model`, see the trust score chapter): a warning for a probable error above 2 % in CL or 4 % in CDi, a strong warning above 5 % in CL or 10 % in CDi. The factor `mesh_adequacy` gives the panel shape and validity from `check_mesh`: a percentile of the panel aspect ratio and skew, the warp, the closure, and folded (non-convex) panels. A mesh-error study of the method calibrated the thresholds; the [trust score chapter](trust_score.md) (section *3D panel method*) gives the method and the limits. With `panel_estimate_mesh_error`, the notes add the mesh error estimate of the given mesh (see the mesh convergence section of the Ventorum-3DP chapter).
* `details["dispatch"]`: The execution dispatch record: the selected backend, device, arithmetic precision, the reason of the selection, and the counted number of factorizations.

## Published Sources

1. Morino, L. and Kuo, C. C., 1974, "Subsonic potential aerodynamics for complex configurations: A general theory", AIAA Journal, Vol. 12, No. 2, pp. 191-197.
2. Maskew, B., 1987, "Program VSAERO Theory Document: A Computer Program for Calculating the Non-Linear Aerodynamic Characteristics of Arbitrary Configurations", NASA Contractor Report 4023.
3. Katz, J. and Plotkin, A., 2001, "Low-Speed Aerodynamics", 2nd ed., Cambridge University Press, Section 9.4 and Chapter 12.
4. Wieselsberger, C., 1921, "Ueber den Fluegelwiderstand in der Naehe des Bodens", Zeitschrift fuer Flugtechnik und Motorluftschiffahrt, Vol. 12, No. 10; English translation: "Wing resistance near the ground", NACA TM 77, 1922.
5. Drela, M., 2014, "Flight Vehicle Aerodynamics", MIT Press, Chapter 5.
6. Stevens, B. L., Lewis, F. L., and Johnson, E. N., 2016, "Aircraft Control and Simulation", 3rd ed., Wiley, Chapter 2.
7. Kinnas, S. A. and Hsin, C. Y., 1992, "Boundary element method for the analysis of the unsteady flow around extreme propeller geometries", AIAA Journal, Vol. 30, No. 3 (iterative pressure Kutta).
8. Shepard, D., 1968, "A two-dimensional interpolation function for irregularly-spaced data", Proceedings of the 23rd ACM National Conference, pp. 517-524 (inverse distance weights).
9. Blazek, J., 2015, "Computational Fluid Dynamics: Principles and Applications", 3rd ed., Butterworth-Heinemann, Chapter 5 (least-squares reconstruction and Green-Gauss gradient).
10. Ladson, C. L., Brooks, C. W., Hill, A. S. and Sproles, D. W., 1996, "Computer Program To Obtain Ordinates for NACA Airfoils", NASA TM-4741 (closed trailing edge of the NACA 4-digit thickness law).
11. Drela, M., 1989, "XFOIL: An analysis and design system for low Reynolds number airfoils", Lecture Notes in Engineering 54, Springer, pp. 1-12 (trailing-edge gap panel of the two-dimensional method).
12. Jackson, J. D., 1999, "Classical Electrodynamics", 3rd ed., John Wiley & Sons, Section 4.1 (Cartesian multipole expansion of the far-field influence).
13. Moller, T. and Trumbore, B., 1997, "Fast, minimum storage ray-triangle intersection", Journal of Graphics Tools, Vol. 2, No. 1, pp. 21-28 (segment-triangle test of the self-intersection check).
14. Bose, N., 1994, [Explicit Kutta condition for an unsteady two-dimensional constant potential panel method](https://doi.org/10.2514/3.12097), AIAA Journal, Vol. 32, No. 5, pp. 1078-1080.
15. Chouliaras, S. P., Kaklis, P. D., Kostas, K. V., Ginnis, A. I. and Politis, C. G., 2021, [An Isogeometric Boundary Element Method for 3D lifting flows using T-splines](https://doi.org/10.1016/j.cma.2020.113556), Computer Methods in Applied Mechanics and Engineering, Vol. 373, article 113556 (tip singularity, section 4.2 not verified).
16. Hoerner, S. F., 1965, "Fluid-Dynamic Drag", published by the author (empirical base drag of bodies with a blunt base).
17. Diebler, C. and Smith, M., 2002, [A Ground-Based Research Vehicle for Base Studies at Subsonic Speeds](https://ntrs.nasa.gov/citations/20030003914), NASA/TM-2002-210737 (Hoerner's base drag relations and their range).
18. Sigurdson, L. W., 1986, [The Structure and Control of a Turbulent Reattaching Flow](https://doi.org/10.7907/prfm-x404), PhD thesis, California Institute of Technology (the separation bubble behind the sharp-edged blunt face of a circular cylinder in axial flow).
19. Pitts, W. C., Nielsen, J. N. and Kaattari, G. E., 1957, [Lift and Center of Pressure of Wing-Body-Tail Combinations at Subsonic, Transonic, and Supersonic Speeds](https://ntrs.nasa.gov/citations/19930091008), NACA Report 1307 (slender-body lift factors of a wing on a body).
20. Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H. and Raad, P. E., 2008, [Procedure for estimation and reporting of uncertainty due to discretization in CFD applications](https://doi.org/10.1115/1.2960953), Journal of Fluids Engineering, Vol. 130, No. 7, 078001 (observed order, extrapolated value and convergence index).
