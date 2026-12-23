# Viscous coupling and parasite drag

## Model

Choose one coupling for the lifting surfaces.

* The default (V1) changes the strip incidence to match section polars.
  It applies to the vortex lattice, linear Lanchester–Prandtl lifting-line
  theory and thick panels.
* Experimental [strip displacement feedback](#strip-displacement-feedback) (V2) uses
  a boundary layer on each thick panel section. The displacement changes
  the pressure on the whole wing.

The separate parasite-drag method estimates skin friction and form drag
on non-lifting bodies. For a wing it gives an independent check. Adding
it to the same wing's profile drag would count the loss twice.

## Viscous alpha-correction coupling

### Physical model and coupling overview

Linear potential-flow methods predict linear lift curves and neglect boundary-layer thickening, separation and stall. The viscous alpha-correction method (V1) couples the vortex-lattice method, the linear lifting line or the 3D panel method (`model="panel3d"`, which matches the pressure-integrated lift of each strip; see the detailed page, section *Thick-surface panel coupling*) with tabulated or analytical 2D section polars (Tseng and Lan, 1988; van Dam, Vander Kam and Paris, 2001; Gallay and Laurendeau, 2015; Mukherjee and Gopalarathnam, 2006). The detailed page is [Viscous alpha-correction coupling](viscous_alpha_correction.md); this section gives the model.

By default, each spanwise strip $j$ gets one correction angle $\delta_j$ [rad].
The correction changes only the right-hand side of the strip through a
uniform change of its angle of attack. The influence matrix stays fixed.

### Inviscid strip response

The circulation $\boldsymbol{\Gamma}$ satisfies

```{math}
A \boldsymbol{\Gamma} = \mathbf{b}(\alpha, \boldsymbol{\delta}).
```

A correction $\delta_k$ lowers the section angle of strip $k$: the onset of its boundary conditions turns by $-\delta_k$ about the span axis of the strip, in its section plane. For a planar strip this turns the onset direction from $\mathbf{d}(\alpha)$ to $\mathbf{d}(\alpha - \delta_k)$. The strip lift coefficient $C_{l,\text{inv},j} = 2\Gamma_j / (V_\infty c_j)$ is linear in the corrections:

```{math}
\mathbf{C}_{l,\text{inv}}(\boldsymbol{\delta}) = \mathbf{C}_{l,\text{inv}}(\mathbf{0}) - D \boldsymbol{\delta},
```

where column $k$ of $D \in \mathbb{R}^{N_s \times N_s}$ comes from one back-substitution with the LU factors of $A$. A positive correction lowers the lift of the strip.

### Effective angle and viscous section matching

Each strip behaves like a 2D section of the lattice model, $C_l = a_j(\alpha_e - \alpha_{0,j})$. For the vortex-lattice method, $a_j$ [1/rad] and $\alpha_{0,j}$ [rad] come from the lattice itself: the chordwise vortices, control points and boundary normals of the strip (camber and flap panels) form a 2D discrete-vortex section, and two right-hand sides with one factorization give its slope and zero-lift angle (thin-airfoil theory; Katz and Plotkin, 2001). For the lifting line they are the $a_0$ and $\alpha_{L0}$ of the strip airfoil (with the Glauert flap shift on a deflected strip). The effective angle and the viscous section angle are

```{math}
\alpha_{e, j} = \alpha_{0,j} + \frac{C_{l,\text{inv}, j}}{a_j}, \qquad
\alpha_{v, j} = \alpha_{e, j} + \delta_j .
```

The polar of the strip (the flapped polar on a strip with a deflected control) supplies $C_{l,\text{visc}, j}(\alpha_{v, j}, Re_j)$ and $C_{d,\text{visc}, j}(\alpha_{v, j}, Re_j)$ at the strip Reynolds number

```{math}
Re_j = \frac{\rho V_\infty c_j}{\mu},
```

with the density $\rho$ and the speed $V_\infty$ of the flight condition and the ISA sea-level dynamic viscosity $\mu$ of the code (`MU_SL` in `ventorum.aero.parasite`, ISO 2533). Because $\alpha_{0,j}$ comes from the lattice, the inviscid flap effect is counted once: polars that follow thin-airfoil theory give the inviscid result. When the polar holds the ground height, the 2D section of a vortex-lattice strip also has its image vortices in the ground.

The residual of strip $j$ is

```{math}
r_j(\boldsymbol{\delta}) = C_{l,\text{inv}, j}(\boldsymbol{\delta}) - C_{l,\text{visc}, j}(\alpha_{v, j}, Re_j) + a_j\left(\alpha_{0,j} - \alpha_{0,\text{TA},j}\right).
```

The last term is the constant flap offset of a vortex-lattice strip with a deflected control, with $\alpha_{0,\text{TA},j}$ the zero-lift angle of the thin-airfoil model of the strip. It is zero on every other strip and does not change the Jacobian (see [Viscous alpha-correction coupling](viscous_alpha_correction.md)).

### Newton-Raphson Jacobian

With $\partial \alpha_{v,j}/\partial \delta_k = -D_{jk}/a_j + \delta_{jk}$, the local polar slope $m_j = \mathrm{d}C_{l,\text{visc}, j}/\mathrm{d}\alpha$ at $\alpha_{v, j}$ and $M = \operatorname{diag}(m_1, \dots, m_{N_s})$, the Jacobian is

```{math}
J = \frac{\partial \mathbf{r}}{\partial \boldsymbol{\delta}} = -\left(I - M \operatorname{diag}(a)^{-1}\right) D - M.
```

### Two-variable vortex-lattice coupling

With at least two panels along the chord and moment data on every
strip, `decambering="two_variable"` adds a linear change of camber
slope to the uniform turn. Both changes enter the section angle.
Mukherjee and Gopalarathnam (2006) match a lift and a moment for
each strip. A free tip must unload. A constant 2D moment imposed
directly on the 3D tip strip can require a turn that grows with
mesh refinement.

Ventorum uses the moment correction of Stadlberger (2016) with its
own lift-equivalent section angle. It adds the wing moment minus the
expected 2D moment to the polar target. This gives the simultaneous
residuals

$$r_l=C_{l,\mathrm{wing}}-C_{l,\mathrm{target}},\qquad
r_m=C_{m,\mathrm{expected}}-C_{m,\mathrm{target}}.$$

The expected moment comes from the same 2D discrete section at the
wing strip lift and the current camber. The targets include the mesh
flap offsets. Both equations apply through the last strip. The wing
moment comes from the vortex forces alone. See
[Finite-wing moment and free tips](viscous_alpha_correction.md#finite-wing-moment-and-free-tips)
for the Jacobian, result fields and limits.

### Numerical safeguards and continuation

1. Line search and under-relaxation: the Newton step has an under-relaxation factor (input `relaxation`, default 1) and a backtracking line search on $\frac{1}{2}\|\mathbf{r}\|_2^2$; a damped fixed-point step follows when no Newton step lowers the residual.
2. Factorization reuse: within one condition, $D$, the iteration and the branch search use one factorization. Between the conditions of a sweep the factors are used again when the matrix does not change (for example `wake_alignment="body"` out of ground effect). With the default free-stream wake the matrix depends on the angle of attack, so a sweep factorizes once per condition. The result reports the real count.
3. Angle continuation: a sweep runs from the angle nearest to zero upward and from there downward; each condition starts from the corrections of its converged neighbour.

### Post-stall branches and trust reporting

In post-stall conditions the local section slope is not positive ($m_j \le 0$), and the coupled equations can have more than one solution:
- Strip stall detection: a strip with $m_j \le 0$ at a converged solution gets the flag "post-stall, non-unique". A strip whose angle is outside its polar table, and that did not pass an interior Cl maximum (or minimum) of the table, gets the flag "outside polar table" instead: the zero slope there comes from the end values of the table, not from a stall. An end maximum of a table is not a stall and does not set the branch starts.
- Branch search: the solver also runs from a stalled start and from an attached start. Every other converged solution whose CL differs by more than $10^{-3}$ is reported as a branch.
- Trust penalty: a result with more than one branch gets the trust penalty `POST_STALL_BRANCH_PENALTY`.
- Convergence status: when the iteration reaches `max_iter` without the tolerance, the result has `converged=False`, a warning and no branch verdict. A final state with a correction of 90 deg or more on a strip has the same status, also when its residual is below the tolerance. In the two-variable mode this correction is the largest turn on the chord. An attached wing with a polar table that is too short is the exception: it keeps `converged=True` with the rating UNRELIABLE (see [the limit of the correction](viscous_alpha_correction.md#limit-of-the-correction)).

### Drag summation

The coupled solver reports two drag components:
1. Induced drag ($C_{D_i}$): from the converged circulation in the Trefftz plane.
2. Profile drag ($C_{D_p}$): from the 2D section polars at the solved angles $\alpha_{v, j}$ and Reynolds numbers $Re_j$:

```{math}
C_{D_p} = \frac{1}{S_{\text{ref}}} \sum_{j=1}^{N_s} C_{d,\text{visc}, j}(\alpha_{v, j}, Re_j) \, c_j \Delta y_j.
```

The total drag is the sum:

```{math}
C_D = C_{D_i} + C_{D_p}.
```

## Strip displacement feedback

This experimental option couples the [3D panel method](panel3d.md) to the
[Ventorum-2D integral boundary layer](panel2d_viscous.md). Kjelgaard
and Thomas (1979) describe streamwise strips on thick panel wings.
Here the interaction includes the viscous wake. The potential field
couples all strips. Each boundary layer transports momentum along its
own section only.

### Section geometry

Cut the same mesh in the same clean section frame as in
[V1](viscous_alpha_correction.md#thick-surface-panel-coupling).
Follow the contour from the upper trailing edge through the nose to
the lower trailing edge. Project the panel velocity onto the **negative**
contour tangent. Keep the sign through the nose. The zero of this
velocity locates stagnation on either side of the geometric nose.

### Transfer to layer stations

Coarse chord grids can miss the velocity changes near the nose and
within a transition interval. For $N$ skin panels per side, split each
panel into $k=\lceil 40/N\rceil$ equal intervals on the same straight
edge. This numerical setting uses the default chord count as a lower
bound on the layer resolution. It leaves every panel vertex in place.
Interpolate the signed velocity in arc length from the panel centres
to the interval centres. Hold the nearest sample outside the centre
range. Refining this grid cannot recover a missing pressure peak.

Apply one pass of the three-point filter of Shapiro (1970) before
forming the velocity differences in the layer equations. Leave the
two end samples unchanged. For an interior sample $g_i$ with distances
$a,b$ [m] to its neighbours, use the following extension to unequal
spacing.

```{math}
\tilde g_i=\frac12 g_i+\frac{b g_{i-1}+a g_{i+1}}{2(a+b)}.
```

This is the mean of the sample and the linear interpolant through its
neighbours. It preserves a linear profile. On an equal grid the weights
are $(1,2,1)/4$, which remove an alternating component. Linear interpolation
gives $|\tilde g_i-g_i|\le ab\max |g''|/4$ for smooth data. The change
therefore tends to zero under refinement. The interval derivative changes
by at most order $h$ on a grid with bounded spacing ratios and maximum
spacing $h$ [m]. This bound concerns the filter alone.

Interpolate the filtered samples to the nodes in arc length. Apply the
same linear map to the panel field and its Newton response. Averages
of neighbouring speeds can hide a short change in displacement near
transition. Retain the local effect of a source jump with the
[logarithmic mean used in the sharp wake](panel2d_viscous.md#stations-and-edge-velocity).
Let $q_i$ be the change in volume defect per unit width divided by
interval length and free-stream speed. At interior node $i$, the
singular part of the source velocity along the contour is
$-(q_{i-1}-q_i)\log(|s|/c)/(2\pi)$ at distance $|s|$ [m]
(Katz and Plotkin, 2001, chapter 10). The mean of $-\log(|s|/c)$
from the node to a midpoint exceeds the midpoint value by one.
The signed velocity points against the contour. Thus add
$(q_i-q_{i-1})/(2\pi)$ to the signed nodal speed ratio. This local
straight-strip approximation estimates the direct source contribution
in two dimensions. It vanishes for constant sources and tends to zero
for smooth source densities as the spacing decreases. A jump within
one panel can disappear from its average. The three-dimensional
doublet response stays at panel resolution. Use the original panel
field for pressure.

### Layer equations

On each downstream path let $s$ [m] measure distance from stagnation.
Let $u=U_e/V_\infty$ be the downstream edge speed ratio, $\theta$ [m]
the momentum thickness and $\delta^*$ [m] the displacement thickness.
Use the chord Reynolds number $Re_c=\rho V_\infty c/\mu$ with local
chord $c$ [m] and dynamic viscosity `MU_SL` [Pa s]. The incompressible
equations of Drela and Giles (1987) are

```{math}
\frac{d\theta}{ds}+(2+H)\frac{\theta}{u}\frac{du}{ds}=\frac{C_f}{2},
\qquad
\theta\frac{dH^*}{ds}+H^*(1-H)\frac{\theta}{u}\frac{du}{ds}
=2C_{\mathrm{diss}}-H^*\frac{C_f}{2}.
```

Here $H=\delta^*/\theta$ and $H^*$ are the shape factors. The local
skin friction $C_f$ and dissipation $C_{\mathrm{diss}}$ use the
[2D closures](ibl2d_closure.md). The [2D station equations](ibl2d_march.md)
advance the amplification exponent $N$ in laminar flow and the shear
variable $\sqrt{C_\tau}$ in turbulent flow and the wake. Transition
occurs at the earlier of $N=n_{\rm crit}$ and the specified trip.

### Wall and wake sources

The volume defect per unit width is $M=V_\infty u\delta^*$ [m²/s].
For a strip with no lateral transport, the equivalent outward normal
speed is $w=dM/ds$ [m/s] (Lighthill, 1958). On a skin panel of area
$A_i$ [m²] in a strip of width $b_j$ [m], set
$A_i w_i=b_j(M_{\rm out}-M_{\rm in})$. Both ends of an interval
that contains stagnation are exits. Their contributions add. The
surface sum equals the defect that leaves the trailing edge times
the strip width. Sum the flux changes of all subintervals of a panel
before dividing by its area. Equivalently, use the mean of their
source densities on equal subintervals. In the wake, apply the same area rule. The area
equals the streamwise interval length [m] times the width of the
shedding edge projected onto the $y,z$ plane [m]. Twist can make
this width different from $b_j$.

Let $g_u,g_l$ be the signed projections at the last upper and lower
panel centres, divided by $V_\infty$. The downstream values are
$g_u$ and $-g_l$. Fit a common edge speed ratio
$u_{\rm TE}=(g_u-g_l)/2$ to both. Retain their original difference
$g_u+g_l$ as `te_speed_jump`. This reconstruction is an approximation
for the layer. The 3D panel pressures keep the original velocities.

Require the same positive speed at the two endpoints and the first
wake station. Subscripts $u,l$ denote the upper and lower layers.
The join uses the shear stress rule of Drela (1989, eq. 29).

```{math}
\theta_w=\theta_u+\theta_l,\qquad
\delta^*_w=\delta^*_u+\delta^*_l,\qquad
C_{\tau,w}=\frac{\theta_u C_{\tau,u}+\theta_l C_{\tau,l}}{\theta_w}.
```

Thus $M_w=M_u+M_l$. Downstream the wake has zero skin friction.
Summing the wall and wake defect changes gives the defect at the
last station. `flux_error` is the difference from this balance
divided by $V_\infty c$. The short source sheet extends one chord
along the body $+x$ axis in 30 intervals. It shares the shedding edge
with the long lifting wake. The latter carries the Morino doublet jump.
The fixed direction and one-chord cut limit the estimate. The sheet
cannot follow a deflected streamline or resolve further wake growth.

Use the displacement sources of Maskew (1987, eq. 12) with the
Ventorum normalization. The kernels include $1/(4\pi)$.
Let $A$ include the lifting wake in the body doublet matrix. Let $B_b$
and $B_w$ map body and wake sources to potential. With outward normal
$\mathbf n$ and body doublets $\boldsymbol\mu_b$ [m²/s], the system of
Morino and Kuo (1974) becomes

```{math}
\sigma_b=-\mathbf n\cdot\mathbf V_\infty+w_b,\qquad
A\boldsymbol\mu_b=-B_b\boldsymbol\sigma_b-B_w\mathbf w_w,\qquad
\mathbf V_t=\mathbf V_{\infty,t}-\nabla_s\mu_b.
```

In the viscous wake, evaluate the axial velocity from the onset, the
body and wake doublets and both source sheets. The normal jump across
the sheet has zero axial component. The [sharp-edge wake rule](panel2d_viscous.md#stations-and-edge-velocity)
maps midpoint speeds to stations. The 3D pressure uses the full
tangential velocity, $C_p=1-|\mathbf V_t|^2/V_\infty^2$. The equivalent
normal speed enters the boundary condition only. A common endpoint
speed for the boundary layer does not enforce equal panel pressures.

### Interaction and loads

Write $E_j(\mathbf w)$ for the filtered edge speed ratios of strip $j$
from the full field of panel sources. Let $R_j$ map the strip interval
sources $\mathbf q_j$ to panel sources $\mathbf w_j$. Let $J_j$ give
the local wall and wake source jump terms. At iteration $r$ the section
Newton solve uses $L_j=\partial E_j/\partial\mathbf w_j$.

```{math}
\mathbf u_j=E_j(\mathbf w^r)
       +L_j(R_j\mathbf q_j-\mathbf w_j^r)+J_j\mathbf q_j.
```

The second term accounts for a change in the strip's own sources
during the solve (Veldman, 2005, eq. 9). At a fixed point this term
vanishes. The local jump term stays in the station equations.
Recompute the field with the new sources of **all** strips
to test convergence. Require unchanged station structure and check
the station residuals again in this field. The largest residual and
the largest change in the edge speed ratios from the other strips
must both be below `tol`.

Use vector Aitken relaxation (Irons and Tuck, 1969) on the source
correction $r_k$ of sweep $k$. With $d_k=r_k-r_{k-1}$, the candidate
factor is $-\omega_{k-1} r_{k-1}^T d_k/(d_k^T d_k)$. Keep the previous
factor when the correction does not change. The input `relaxation`
sets the initial factor and its upper bound. The lower bound is the
smaller of that input and the free-flight solver's lower limit of 0.05.
If a source update prevents a strip solve, halve the update down to
this limit and retry from the last complete state.

### Pressure Kutta condition

The Morino condition sets each wake strip strength from the doublet jump at
the trailing edge. A thick or blunt trailing edge then keeps a pressure jump
between the upper and the lower trailing-edge panels. The pressure Kutta
condition instead requires equal pressure there and adjusts the wake strip
strengths (Kinnas and Hsin, 1992; Katz and Plotkin, 2001, section 12.4).

Ventorum uses the edge potential of Bose (1994) to reconstruct the
trailing-edge velocity from the two adjacent panels. It fits the transverse
derivative on the side with the larger attainable pressure and keeps the
choice fixed during the Newton solve. On a half mesh with a symmetric flow,
one correction per right strip also applies to its mirror strip. The strip
sources change the body doublets and the surface velocity, so the Kutta
equations depend on the boundary-layer solution. With $\mathbf w$ the strip
sources and $\boldsymbol\delta$ [m²/s] the wake corrections, write

```{math}
\mathbf R_K(\mathbf w,\boldsymbol\delta)=0,\qquad
\mathbf R_S(\mathbf w,\boldsymbol\delta)=0,
```

with $\mathbf R_S$ the strip station equations and the wake join. V2 solves
this system by an outer fixed point. One strip sweep solves
$\mathbf R_S=0$ at fixed $\boldsymbol\delta$. One Newton solve then closes
$\mathbf R_K=0$ at fixed $\mathbf w$, with the exact Jacobian of the pressure
rows from the linear wake response $Z$ of the body doublets,
$\boldsymbol\mu=\boldsymbol\mu_0+Z\boldsymbol\delta$ (one triangular solve
per wake strip, with the body factorization reused). The strip field of the
next sweep includes the corrected body doublets and the corrected wake
strengths. The convergence test adds the largest trailing-edge pressure jump
to the strip residual. Aitken relaxation applies to the source vector only.
The pressure path lets its factor exceed the requested one up to 5, because
the Kutta Newton solve is exact. On a case matrix with bounds 1, 2, 3 and 5
(cambered wing 0 to 8 deg, ground, rates, swept tapered wing, sideslip) the
bound 5 took no more sweeps than 3 in any case and nine fewer on the
cambered wing at 8 deg (25 against 34), with the same converged loads. Measured on the
rectangular AR 4 wing with 2 spanwise and 20 chordwise panels, the coupled
iteration converged in 7 to 8 sweeps in free air, in ground effect, with
body rates and with sideslip. The pressure jump at the last sweep was below
$10^{-12}$ in all measured cases (0 to $7\times10^{-13}$).

With zero transpiration the iteration is the pressure Kutta solve of the
steady panel solver. Its doublets, wake strengths and pressures agree to
round-off ([V2 user guide](../user/how_to_panel3d.md#use-strip-boundary-layers)).
On the cambered NACA 2412 wing at 0, 4 and 8 deg, the pressure condition
changed $C_L$ by at most $5.4\times10^{-3}$, $C_m$ by at most
$2.9\times10^{-3}$ and $C_{D_p}$ by at most $2.9\times10^{-5}$ against V2 with
the Morino condition. Its wake correction removes the trailing-edge pressure
jump of the Morino solution (from $3.1\times10^{-3}$ to $1.9\times10^{-2}$ on
that mesh) and keeps the same boundary-layer model.

### Start a swept strip

After a failed cold start, try a direct transfer from the nearest
converged strip with the same number of stations. Measure distance
by strip index. For a tie, take the first strip in index order.
This transfer can cross the centreline. For a swept strip, try an
infinite swept wing if the transfer fails or no such strip exists.
Use the independence principle of Jones (1947) and Cooke (1969,
appendix 3) for this **initial estimate only**.

Let $\mathbf a$ be the unit vector along the local quarter chord,
$\mathbf n$ the section normal and $\mathbf t$ the chord direction.
The unit chord direction in the normal plane is
$\mathbf p=\mathbf a\times\mathbf n$. The component
$V_\parallel=\mathbf V_\infty\cdot\mathbf a$ [m/s] is constant on
the infinite wing. The two-dimensional panel solve uses only the
remaining components $u=\mathbf V_\infty\cdot\mathbf p$ and
$w=\mathbf V_\infty\cdot\mathbf n$ [m/s]. For $u>0$, set

```{math}
c_\perp=c\,\mathbf t\cdot\mathbf p,\qquad
\alpha_\perp=\operatorname{atan2}(w,u),\qquad
Re_\perp=\frac{\rho c_\perp\sqrt{u^2+w^2}}{\mu}.
```

Scale the section abscissae by $c_\perp/c$ and retain the ordinates.
For a flat wing at zero incidence and sideslip, the chord and speed
each have the factor $\cos\Lambda$ for sweep $\Lambda$. Keep the
specified transition inputs. If the normal solve fails, try once
at half the aircraft incidence. Transfer thicknesses and the
transition state to the original strip. Recompute the volume defect
and the stagnation position in its own field.

Near a root or tip, a single transfer can cross a large change in
edge velocity. Coenen, Veldman and Patrianakos (2000) use a zero
spanwise gradient at the symmetry plane and at an outflow tip.
Here the neighbouring state supplies this estimate only at the start.
If the direct and normal starts fail, select the nearest converged
strip with the same station count on the same half of the same
surface. If such a strip exists, continue from it to the target
strip. In the quasi-simultaneous law of Veldman
(2009, eq. 13), write the local relation as $g=b+Kq$ for the
edge speed ratios and the strip sources. In each intermediate solve,
linearly interpolate both $b$ and $K$ for the skin and wake. Keep
the target geometry, Reynolds number, trips and amplification limit.
Use equal steps up to the Ventorum-2D subdivision limit. This
continuation is a numerical choice in Ventorum.

Require a single signed crossing, a converged layer and a valid wake
join along the path. Only the unmodified target equations can supply
the strip sources. Check the full wing residual as above. The
independence principle does not justify a turbulent drag correction
or a crossflow transition prediction on a finite wing.

### Wing loads

Integrate the final pressure over the whole body, including tip caps,
for lift and moments. Use the final doublet jumps for Trefftz drag.
With $e$ the last viscous wake station, $S_j$ [m²] the planform area
of strip $j$ and $u_e$ the wake-end edge speed divided by $V_\infty$,
the Squire and Young (1938, eq. 18) estimate in the local stream of the
strip gives

```{math}
s_j=\frac{|\mathbf V_{\rm loc,plane}|}{V_\infty},\qquad
c_{d,j}=\frac{2\theta_e}{c_j}\,s_j^2\left(\frac{u_{e}}{s_j}\right)^{(H_e+5)/2},\qquad
C_{D_p}=\frac{\sum_j S_j c_{d,j}}{S_{\rm ref}},\qquad
C_D=C_{D_i}^{\rm Trefftz}+C_{D_p},
```

with $|\mathbf V_{\rm loc,plane}|$ [m/s] the onset speed in the section
plane of the strip: the projection of the free stream without body
rates, and of the local onset with them. Without body rates $s_j=1$ on a
planar strip at zero sideslip, $s_j=\cos\beta$ on a planar strip at
sideslip $\beta$, and $s_j<1$ at incidence on a strip with dihedral or on
a fin. The factor $s_j^2$ refers the drag to the free-stream dynamic
pressure and the edge speed ratio is the local one. The estimate assumes
that each strip wake recovers independently to its in-plane stream. It
includes the loss from skin friction. Keep the friction and near-field
pressure drag as separate diagnostics.

The profile-drag force of each strip acts at its quarter chord along the
local onset (the free stream without body rates), with coefficient
$c_{d,j}$ on the free-stream dynamic pressure. Its moment about the
reference point is added to the pressure moments $C_l$, $C_m$ and $C_n$
with the AVL convention (Katz and Plotkin, 2001, chapter 12, as in the V1
panel coupling). The same rule applies with and without body rates, so
the loads are continuous at zero rate. Without body rates the force is
along the drag axis and enters $C_{D_p}$ only. With body rates its
projection on the free-stream drag
axis gives $C_{D_p}$ (see {math}`C_{D_p}` above), and its lift and side
components enter $C_L$ and $C_Y$. To transfer the moments to another
reference point, use the pressure force and the profile-drag force at the
strip quarter chords.

### Separation and reattachment on a strip

V2 checks the skin-friction coefficient $C_f$ from the
[closures of M. Drela and M. B. Giles (1987)](ibl2d_closure.md).
It uses the change in sign of wall shear to identify reattachment
(S. Hosseinverdi and H. F. Fasel, 2019, section 3.2). On each side
of the strip, the check follows the active surface stations from
stagnation to the trailing edge. It excludes the wake and any
stagnation node that the solver dropped.

A station with $C_f<0$ indicates local reversal. A later station
with $C_f>0$ on the same side indicates a closed separation bubble.
A zero value alone gives no evidence of recovery. If the last
negative value has no later positive value, the separation stays
open. Thus a side can have both a closed bubble near transition
and open separation farther downstream. These station checks
affect the notes and trust only. They leave the loads unchanged.

### Ground effect, blunt edges and body rates

Ground effect. The steady panel solver places the ground plane with the
normal $\mathbf k$ [m/m] and offset $o$ [m] of the condition height. In the
section plane of a strip with chord direction $\mathbf e_c$ and normal
$\mathbf e_n$, the ground line is

```{math}
\mathbf n_s\cdot\mathbf x=o_s,\qquad
\mathbf n_s=\frac{[\,\mathbf k\cdot\mathbf e_c,\ \mathbf k\cdot\mathbf e_n\,]}
{|\cdot|},\qquad
o_s=\frac{o-\mathbf k\cdot\mathbf x_0}{c\,|\cdot|},
```

with $c$ [m] the strip chord and $\mathbf x_0$ [m] the origin of the clean
section frame. A section plane parallel to the ground (for example a
vertical fin or an end plate) has no ground line; the strip keeps no line
and the layer receives the ground through the 3D response. The ground line
sets the direction of the section wake in ground effect (the projected free
stream, see Body rates) and the clearance of the swept normal-section
start. A strip without a line keeps the free-air wake rule: the body x axis
projected on the section plane, with and without body rates. The wake direction sets only the reported
wake coordinates of the layer; the wake lengths and the strip source
response do not depend on it. The distance of a point to this
line is its true distance to the ground plane divided by $\cos\gamma_g$,
where $\gamma_g$ is the angle between the span axis and the ground plane.
The body and the wake operators
use the ground images of the steady path: equal source and doublet
strengths on reflected panels, with the images of the mirror panels on a
half mesh. The wake follows the free stream on the ground, and the axial
wake speed is its projection on that direction. The layer sees the edge
velocity of the ground solution. A ground strike is refused as in the
steady solve. The image plane models a slip wall, not a floor boundary
layer.

Blunt trailing edge. The section cut can have a gap $g$ [m] at the
trailing edge. The layout then adds one gap panel, the two trailing-edge
nodes are separate stations, and the wake start takes the gap mass
(Katz and Plotkin, 2001). The gap panel carries no viscous source. The
node speeds at the two corners come from their own panels. The gap is the
projection of the corner vector on the normal of the edge bisector. The
internal option `base_drag` of `solve_strip_ibl` adds the base loss of
Hoerner (1965), as applied by Grasso (2014, eq. 1),

```{math}
c_{d,\text{base}}=0.135\left(\frac{g}{c}\right)^{4/3}c_{d,\text{wake}}^{-1/3},
```

adds to the Squire-Young drag of each strip. The relation is local, as
the Squire-Young drag is: it takes the wake drag of the strip in its
in-plane stream, $c_{d,j}/s_j^2$, and its result gets the factor
$s_j^2$ on the free-stream dynamic pressure. It changes only the reported
drag and the moment of the profile-drag force, not the solution. It is
off by default.

Body rates. The onset at a point $\mathbf x$ [m] is
$\mathbf V=\mathbf V_\infty-\boldsymbol\Omega\times(\mathbf x-\mathbf x_{\rm ref})$
[m/s] (quasi-steady), with $\mathbf x_{\rm ref}$ [m] the moment reference
point. The section incidence and the normal start use the projection of
$\mathbf V$ on the section plane. The layer uses the chord Reynolds
number of $V_\infty$, $\rho V_\infty c/\mu$; the local onset speed enters
through the strip edge speeds, which are divided by $V_\infty$ (see
{math}`s_j` above). The profile-drag force and moment follow the local
onset (see [Wing loads](#wing-loads)). The body rates do not turn the
section wake: in free air it follows the body x axis, where the panel
solver puts the wake sources, and in ground effect the free-stream
direction of the steady wake. With zero rates the result is
bit for bit the unrated result.

Form drag in the moments. The pressure moments come from a field with the
displacement sources. They thus already hold part of the profile drag as
form drag, while the added profile-drag force holds the full Squire-Young
drag (friction and form drag). The profile-drag moments can count that
part twice. On the AR 4 closed NACA 0012 wing (2 x 20 panels, 4 deg,
$Re=10^6$) the near-field pressure drag of V2 exceeds the Trefftz drag by
$6.57\times10^{-4}$, against $-1.26\times10^{-4}$ for the inviscid solve
on the same mesh: about $7.8\times10^{-4}$, or 11.7 % of $C_{D_p}$, is
form drag in the pressure field. The pressure part of the yaw damping
$\partial C_n/\partial r$ moves from $+6.1\times10^{-6}$ (inviscid) to
$-5.9\times10^{-6}$ per rad/s, against the total $-2.0\times10^{-4}$. The
double count is thus about 6 to 12 % of $C_{n_r}$ on that wing: 5.9 % from
the change of the pressure part, and 11.3 % from the form-drag fraction of
the profile-force part. The
same rule adds the profile-drag moments without rates (for example the
profile part of $C_n$ in sideslip), so these moments can count the same
part twice. A V2 result carries a note that states this when it has body
rates, or when the profile-drag force gives a rolling or yawing moment
(sideslip or an asymmetric aircraft). A later refinement can add only the drag in excess of the
strip near-field pressure drag.

## Parasite-drag build-up

### Component build-up method

The parasite drag of components not covered by lifting-surface models (fuselages, nacelles, hulls, and struts) is estimated using the component build-up method of Raymer (2018, section 12.5). Each component contributes its flat-plate skin friction multiplied by a form factor and an interference factor:

```{math}
C_{D0, i} = C_{f, i} \, FF_i \, Q_i \, \frac{S_{\text{wet}, i}}{S_{\text{ref}}}, \qquad
C_{D0} = \sum_i C_{D0, i},
```

where $C_{f, i}$ is the skin-friction coefficient, $FF_i$ is the form factor, $Q_i$ is the interference factor, $S_{\text{wet}, i}$ is the wetted area [m^2], and $S_{\text{ref}}$ is the reference wing area [m^2].

### Skin friction relations

The Reynolds number is $Re = \rho V_\infty L / \mu$, with reference length $L$ and the ISA sea-level dynamic viscosity of the code, $\mu = 1.789 \times 10^{-5}$ Pa s (`MU_SL`, ISO 2533):
- Laminar flow uses the Blasius (1908) flat-plate solution:

```{math}
C_{f, \text{lam}} = \frac{1.328}{\sqrt{Re}}.
```

- Fully turbulent flow uses the Prandtl-Schlichting relation (Schlichting, 2017):

```{math}
C_{f, \text{turb}} = \frac{0.455}{(\log_{10} Re)^{2.58}}.
```

- Mixed laminar-turbulent flow with transition at fraction $x_{\text{tr}} \in [0, 1]$ uses the Schlichting composite rule ($Re_{\text{tr}} = x_{\text{tr}} Re$):

```{math}
C_f = C_{f, \text{turb}}(Re) - x_{\text{tr}} \left[C_{f, \text{turb}}(Re_{\text{tr}}) - C_{f, \text{lam}}(Re_{\text{tr}})\right].
```

- Surface roughness cutoff uses the Raymer (2018) cutoff Reynolds number based on equivalent sand grain roughness $k$ [m]:

```{math}
Re_{\text{co}} = 38.21 \left(\frac{L}{k}\right)^{1.053}.
```

Raymer evaluates the turbulent skin friction at $\min(Re, Re_{\text{co}})$. The cutoff acts on the turbulent part only; the laminar part keeps its value. For mixed flow the module adds the roughness increment of the turbulent law, weighted by the turbulent fraction of the length (an approximation of this module):

```{math}
C_f = C_{f,\text{smooth}}(Re, x_{\text{tr}}) + (1 - x_{\text{tr}}) \left[C_{f,\text{turb}}(\min(Re, Re_{\text{co}})) - C_{f,\text{turb}}(Re)\right].
```

The increment is zero below the cutoff, so $C_f$ is continuous across the cutoff. A fully laminar plate keeps $C_{f,\text{lam}}(Re)$ (see [Parasite drag](parasite_drag.md)).

### Form factors

1. Lifting surfaces:
The default wing form factor follows Raymer (2018, section 12.5) for incompressible flow (Mach below 0.3). With thickness ratio $t/c$, chordwise position of maximum thickness $x_t$, and sweep of the maximum-thickness line $\Lambda$:

```{math}
FF = \left[1 + \frac{0.6}{x_t}\left(\frac{t}{c}\right) + 100 \left(\frac{t}{c}\right)^4\right] (\cos\Lambda)^{0.28}.
```

An alternative wing form factor follows Torenbeek (1982, appendix F), evaluated on the streamwise thickness ratio $t/c$:

```{math}
FF = 1 + 2.7 \frac{t}{c} + 100 \left(\frac{t}{c}\right)^4.
```

This form has no sweep term.

2. Fuselages and streamlined bodies:
The default body form factor follows Raymer (2018) with fineness ratio $f = l/d$:

```{math}
FF = 1 + \frac{60}{f^3} + \frac{f}{400}.
```

An alternative streamlined-body form factor follows Hoerner (1965, chapter 6):

```{math}
FF = 1 + 1.5 \left(\frac{d}{l}\right)^{3/2} + 7 \left(\frac{d}{l}\right)^3.
```

### Wetted area and interference factors

Lifting surface wetted area comes from the exposed planform area $S_{\text{exposed}}$:

```{math}
S_{\text{wet}} = 2 S_{\text{exposed}} \left(1 + 0.2 \frac{t}{c}\right).
```

The factor 2 counts the upper and the lower surface. The term $0.2\,t/c$ is an approximation of the thickness factor between the planform and the wetted area of a section (see [Parasite drag](parasite_drag.md)).

The interference factor $Q$ accounts for junction interference drag. It is an input of each component (default 1, no interference), never a hidden constant; typical values for a wing-body junction are 1.0 to 1.3 (Raymer, 2018, section 12.5).

### Uncertainty and trust

Each component carries a relative uncertainty $\epsilon_i$ (an input, default 0.10). The total absolute uncertainty is the root sum square of independent component uncertainties:

```{math}
u_{\text{total}} = \sqrt{\sum_i u_i^2}, \qquad u_i = \epsilon_i \, C_{D0, i}.
```

This estimate provides conceptual design drag levels and cross-checks profile-drag polar predictions.

## Assumptions

- Decambering acts as a local modification of the potential boundary condition without altering the 3D potential influence matrix.
- Section polars represent quasi-steady, two-dimensional section aerodynamics at local strip Reynolds numbers.
- Slender non-lifting bodies without large-scale separated base flows.
- Subsonic incompressible flow (Mach below 0.3).

## Envelope

- V1 follows the section polars up to moderate angles of attack.
  More than one post-stall branch lowers trust.
- Use V2 for attached, incompressible flow. It omits crossflow
  transition, spanwise transport and mixing between wakes. Sweep, tips
  and separation can invalidate the strip approximation. It accepts ground
  effect and body rates, and the section cut can have a blunt base. V2
  refuses an untwisted quarter-chord segment with signed sweep outside -5 to 20 deg.
  This is a refusal threshold, not an operating envelope. A two-mesh
  convergence screen on a swept rectangular wing at 2 deg incidence
  only set it. It does not bound the errors on a finite wing.
  Convergence can fail inside it. In particular, laminar separation
  and large changes in the edge velocity near an end can prevent
  convergence even with a unique stagnation point.
  A closed separation bubble gives a note with the strip index.
  Open separation on either side of any strip triggers one
  `strip_separation` penalty on the wing. It uses the magnitude of the viscous branch
  penalty, without asserting stall or multiple solutions. A stricter
  mesh cap still applies. If the iteration fails, every wing load is
  invalid and the solver returns NaN for each of them. See the
  [V2 user guide](../user/how_to_panel3d.md#use-strip-boundary-layers).
- Streamlined bodies with fineness ratios $f \ge 3$.
- Clean and conventional aircraft geometries.

## Implementation

- Alpha-correction coupling: `ventorum.viscous.alpha_correction.solve_viscous`, `strip_reynolds_number`.
- Parasite-drag build-up: `ventorum.aero.parasite.parasite_drag`, `DragComponent`, `flat_plate_cf`, `form_factor_lifting`, `form_factor_body`, `wetted_area_lifting_surface`.
- V1 can solve the influence systems on the CPU or GPU. The CPU reads the section polars and solves the strip equations. See [V1 precision and refinement](viscous_alpha_correction.md#hardware).
- V2 runs the strip equations on the host in float64. The panel responses use the selected device: CPU float64, or the GPU (float64 LU factors, or float32 factors with one float64 refinement step). The automatic choice keeps the CPU, because the host strip work outweighs the device solve at the measured sizes (see the user guide). An explicit global `gpu` device setting (`ventorum.gpu.set_device("gpu")`) runs the panel responses on the GPU, as the steady panel solve does.

## Verification

The methods in this chapter are verified by tests in the test suite:
- Alpha-correction coupling (inviscid limit, lifting-line slope, flaps, branches, factorization count, profile drag): `tests/test_alpha_correction.py`.
- `tests/test_viscous_decambering.py` checks the two moment definitions, free-tip unloading and spanwise mesh convergence.
- `tests/test_strip_panel.py` checks the response to individual source
  panels, zero displacement and mirror symmetry. `tests/test_strip_ibl.py`
  checks the two-dimensional lift decrement, trip positions, drag
  accounting, chord and span refinement, the filter error, panel
  source balance, the Aitken step, sweep, separation, load invariance
  and failure handling.
  `tests/test_strip_ibl_swept.py` checks the normal section, the transfer
  at the tip, closed and open separation at the swept root on two grids
  and the rejection of failed starts.
- Parasite drag relations and form factors: `tests/test_parasite_drag.py`.

## References

- R. T. Jones, [Effects of Sweepback on Boundary Layer and Separation](https://ntrs.nasa.gov/citations/19930080788), NACA TN 1402, 1947.
- J. C. Cooke, [The Drag of Infinite Swept Wings with an Addendum](https://reports.aerade.cranfield.ac.uk/handle/1826.2/1053), ARC CP 1040, 1969, section 1 and appendix 3.
- E. G. M. Coenen, A. E. P. Veldman and G. Patrianakos, [Quasi-Simultaneous Viscous-Inviscid Interaction for Three-Dimensional Turbulent Wing Flow](https://www.math.rug.nl/~veldman/preprints/ICAS-CPV.pdf), ICAS 2000, paper 731.
- A. E. P. Veldman, [A simple interaction law for viscous–inviscid interaction](https://doi.org/10.1007/s10665-009-9320-0), *Journal of Engineering Mathematics* 65, 2009, pp. 367-383.
- M. Drela and M. B. Giles, [Viscous-Inviscid Analysis of Transonic and Low Reynolds Number Airfoils](https://doi.org/10.2514/3.9789), *AIAA Journal* 25, 1987, pp. 1347-1355.
- S. Hosseinverdi and H. F. Fasel, [Numerical investigation of laminar–turbulent transition in laminar separation bubbles: the effect of free-stream turbulence](https://doi.org/10.1017/jfm.2018.809), *Journal of Fluid Mechanics* 858, 2019, pp. 714-759, section 3.2.
- M. Drela, [XFOIL, an Analysis and Design System for Low Reynolds Number Airfoils](https://doi.org/10.1007/978-3-642-84010-4_1), *Lecture Notes in Engineering* 54, 1989, pp. 1-12.
- S. O. Kjelgaard and J. L. Thomas, [Comparison of Three-Dimensional Panel Methods with Strip Boundary-Layer Simulations to Experiment](https://ntrs.nasa.gov/citations/19790022971), NASA TM-80088, 1979.
- M. J. Lighthill, [On displacement thickness](https://doi.org/10.1017/S0022112058000525), *Journal of Fluid Mechanics* 4, 1958, pp. 383-392.
- B. Maskew, [Program VSAERO Theory Document](https://ntrs.nasa.gov/citations/19900004884), NASA CR-4023, 1987, eq. (12).
- N. Bose, Explicit Kutta condition for an unsteady two-dimensional constant potential panel method, *AIAA Journal* 32(5), 1994, pp. 1078-1080, DOI 10.2514/3.12097.
- S. A. Kinnas and C. Y. Hsin, Boundary element method for the analysis of the unsteady flow around extreme propeller geometries, *AIAA Journal* 30(3), 1992.
- L. Morino and C. C. Kuo, "Subsonic potential aerodynamics for complex configurations: A general theory", *AIAA Journal* 12, 1974, pp. 191-197.
- H. B. Squire and A. D. Young, [The Calculation of the Profile Drag of Aerofoils](https://aerade.cranfield.ac.uk/handle/1826.2/1429), ARC R&M 1838, eq. (18).
- A. E. P. Veldman, [Quasi-Simultaneous Viscous-Inviscid Interaction for Transonic Airfoil Flow](https://www.math.rug.nl/~veldman/preprints/AIAA2005-4801.pdf), AIAA 2005-4801.
- R. Shapiro, [Smoothing, filtering, and boundary effects](https://doi.org/10.1029/RG008i002p00359), *Reviews of Geophysics* 8, 1970, pp. 359-387.

- H. Blasius, "Grenzschichten in Fluessigkeiten mit kleiner Reibung", *Zeitschrift fuer Mathematik und Physik*, Vol. 56, 1908, pp. 1-37.
- S. Gallay and E. Laurendeau, "Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre/Poststall Flows", *AIAA Journal*, Vol. 53, No. 7, 2015, pp. 1784-1792.
- H. Glauert, "Theoretical Relationships for an Aerofoil with Hinged Flap", ARC R&M 1095, 1927.
- B. M. Irons and R. C. Tuck, "A version of the Aitken accelerator for computer iteration", *International Journal for Numerical Methods in Engineering* 1, 1969, pp. 275-277.
- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001.
- ISO 2533:1975, Standard Atmosphere.
- S. F. Hoerner, *Fluid-Dynamic Drag: Practical Information on Aerodynamic Drag and Hydrodynamic Resistance*, Published by the Author, Midland Park, NJ, 1965.
- R. Mukherjee and A. Gopalarathnam, "Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach", *Journal of Aircraft*, Vol. 43, No. 3, 2006, pp. 660-668.
- D. P. Raymer, *Aircraft Design: A Conceptual Approach*, 6th ed., AIAA Education Series, Reston, VA, 2018.
- H. Schlichting and K. Gersten, *Boundary-Layer Theory*, 9th ed., Springer-Verlag, Berlin, 2017.
- K. F. Stadlberger, [Modelling and Performance Aspects of Coanda Flap Systems](https://mediatum.ub.tum.de/?id=1307255), doctoral dissertation, Technical University of Munich, 2016, mediaTUM 1307255, Sec. 3.5.2.
- E. Torenbeek, *Synthesis of Subsonic Airplane Design*, Delft University Press, Kluwer Academic Publishers, Dordrecht, 1982.
- J. B. Tseng and C. E. Lan, NASA TP-2828, 1988 (alpha-reduction coupling of a vortex lattice with section data).
- E. O. Tuck, [Some accurate solutions of the lifting surface integral equation](https://doi.org/10.1017/S0334270000009097), *J. Austral. Math. Soc. Ser. B* 35, 1993, pp. 127-144.
- C. P. van Dam, J. C. Vander Kam and P. C. Paris, "Design-Oriented High-Lift Methodology for General Aviation and Civil Transport Aircraft", *Journal of Aircraft*, Vol. 38, No. 6, 2001, pp. 1076-1084.
