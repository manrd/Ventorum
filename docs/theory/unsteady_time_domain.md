# Time-domain unsteady vortex-ring lattice

For `solver_type="panel3d"`, see the [source-doublet march](ventorum_3dp.md#time-march-in-free-air-or-over-flat-ground).
Both methods use the rigid-body equations below. The surface loads,
wake representation, time step and device rules differ.

## Model

The time-domain vortex-ring lattice solver (`ventorum.unsteady.timedomain._solve_time_rings`, exposed through `ventorum.time_response`, `ventorum.indicial_response` and, coupled to the rigid-body equations of motion, `ventorum.free_flight`) marches a lifting surface or aircraft along a prescribed six-axis rigid-body path with optional moving control surfaces and arbitrary convected gust or wind-shear velocity fields, in free air or over a flat ground plane. At each time step, the solver builds the instantaneous wing and flap geometry, enforces impermeability at every panel collocation point, sheds one row of quadrilateral wake rings behind the trailing edge with the trailing-edge circulation of the previous step, convects existing wake nodes with the local air velocity without induced deformation, and evaluates unsteady Kutta-Joukowski, apparent-mass and trailing-edge boundary loads.

## Equations

### Time march and wake shedding

A vortex-lattice mesh (`collocation="vlm"`) with $n_s$ spanwise strips and $n_c$ chordwise panels per strip maps to $N = n_s n_c$ quadrilateral vortex rings (`ventorum.unsteady.rings.build_ring_lattice`; Katz and Plotkin 2001, chapter 13). All strips share one default convective time step [s]:

```{math}
\Delta x_{\text{TE,mean}} = \frac{\sum_{s=1}^{n_s} w_s\,\Delta x_{\text{TE},s}}{\sum_{s=1}^{n_s} w_s}, \qquad
\Delta t_{\text{default}} = \frac{\Delta x_{\text{TE,mean}}}{V_\infty}, \qquad
\Delta x_w = V_\infty \Delta t.
```

Time instants are $t_n = n \Delta t$ [s] for $n = 0, 1, \dots, n_\text{steps}$, and nondimensional distance travelled in semichords is $s_n = 2 V_\infty t_n / c_\text{ref}$ [-]. By default (`initial_wake="impulsive"`), the run starts impulsively with zero wake rows at $n = 0$ (Katz and Plotkin 2001, section 13.11). At every step $n \ge 1$, one new wake row leaves the instantaneous trailing-edge closure with circulation equal to the trailing-edge bound ring strength of step $n - 1$ (unsteady Kutta condition; Katz and Plotkin 2001, section 13.8):

```{math}
\Gamma_{w,s}^{(n,1)} = \Gamma_{\text{TE},s}^{(n-1)}.
```

#### Optional steady starting wake

With `initial_wake="steady"` on `ventorum.time_response` and `ventorum.free_flight`, the wake buffer holds $N_0$ steady initial rows before step 1 (`ventorum.indicial_response` always keeps the impulsive start):

```{math}
L_0 = \max(20\,c_\text{ref},\, 5\,b_\text{ref}), \qquad
N_0 = \left\lceil \frac{L_0}{\Delta x_w} \right\rceil,
```

where $L_0$ [m] can be overridden with `initial_wake_length` [m] (finite and positive; allowed only with `initial_wake="steady"`). The $N_0$ rows sit at the positions that $N_0$ steps of steady flight at the mean pose produce (convected along the base wake direction with no gust, using the control deflections at $t = 0$). In ground effect, the initial rows and their mirror images follow the same reflection rules as the marched rows.

The bound circulations $\boldsymbol\Gamma^{(0)}$ and uniform initial wake strengths $\Gamma_{w,s}^{(0,j)} = \Gamma_{\text{TE},s}^{(0)}$ ($j = 1, \dots, N_0$) solve the steady discrete system of the bound rings plus these $N_0$ wake rows:

```{math}
\left(\mathbf A_{bb} - \mathbf A_{bb,\text{img}}\right)\boldsymbol\Gamma^{(0)}
+ \left(\sum_{j=1}^{N_0}\bigl(\mathbf A_{bw}^{(j)} - \mathbf A_{bw,\text{img}}^{(j)}\bigr)\right)\boldsymbol\Gamma_\text{TE}^{(0)}
= -\mathbf V_0 \cdot \mathbf n_{bc}.
```

A march at the fixed mean pose then stays steady up to the finite-wake end effect of the far row at distance $L_0$. At step $n \ge 0$, the active wake holds $N_0 + n$ rows, so moving flaps and convected gusts start from the steady state at $t = 0$. The trust record and `notes` state the start type.

The persistent wake buffers have a memory limit of 1 GiB per device (`_MAX_WAKE_BYTES`). The estimate counts both corner arrays, circulation and, for a gust, both node arrays, using float64 bytes also for GPU runs. A larger request raises `InputError` before allocation and states `dt`, the row count and the byte count. Influence caches have separate limits.

Numba and Warp ring kernels read repeated wake core radii by strip. The
PyTorch backend squares and casts the strip cores before expansion. All
backends keep per-target cores for interactions between different surfaces.
The NumPy reference expands the radii and keeps its segment law.

### Six-axis rigid-body kinematics

Geometry axes are $x$ aft, $y$ right and $z$ up. The mean free stream is $\mathbf V_0 = V_\infty \mathbf d_0$ [m/s]. Translations $(x, y, z)$ [m] move the reference point $\mathbf x_{\text{ref},0}$ along the mean-flight basis $(\mathbf e_x, \mathbf e_y, \mathbf e_z)$, where $\mathbf e_x = \mathbf d_0$, $\mathbf e_z$ is `lift_direction(alpha)` in free air or `ground.normal` in ground effect, and $\mathbf e_y = \mathbf e_z \times \mathbf e_x$ (unit vector pointing right).

Rotations $(\phi, \theta, \psi)$ (`roll`, `pitch`, `yaw` [rad]) about the reference point follow the intrinsic 3-2-1 sequence of flight mechanics (yaw about $-z$, pitch about rotated $+y$, roll about rotated $-x$; Etkin and Reid 1996, chapter 4) with AVL signs (`roll > 0` right wing down, `pitch > 0` nose up, `yaw > 0` nose right). With body-to-reference rotation matrix $\mathbf R(t)$, each body point $\mathbf p_b$ moves to $\mathbf p(t) = \mathbf x_\text{ref}(t) + \mathbf R(t)(\mathbf p_b - \mathbf x_{\text{ref},0})$ with rigid-body velocity [m/s]:

```{math}
\mathbf v_\text{body}(\mathbf p, t) = \mathbf v_\text{trans}(t) + \boldsymbol\omega(t) \times \bigl(\mathbf p - \mathbf x_\text{ref}(t)\bigr),
```

where $\boldsymbol\omega(t)$ [rad/s] comes from the 3-2-1 Euler-angle rates (Etkin and Reid 1996, chapter 4).

#### Input rates

The rate of an array input comes from second-order finite differences on the time grid (one-sided at the two ends). The rate of a callable input comes from a central difference of the callable with the step $h = 10^{-7}\,\Delta t$ (second-order one-sided at both ends). The solver does not sample the callable beyond the run interval. Errors from a motion or control callable become `InputError` with the input name and sample time. A jump in a callable has no finite rate, so the solver tests the samples. With the sampled values $v_i$, the rates $\dot v_i$ and $\Delta v_i = |v_i - v_{i-1}|$:

1. A rate is too large at $t_i$ when $|\dot v_i|\,\Delta t > 100 \max(\Delta v_i, \Delta v_{i+1})$ (a jump at $t_i$; a smooth or kinked input gives a ratio near 1, a jump about $5 \times 10^6$). The samples $i-1$, $i$ and $i+1$ are marked.
2. A change is too large on $[t_{i-1}, t_i]$ when $\Delta v_i > 2\,\Delta t \max(|\dot v_{i-1}|, |\dot v_i|)$ (a jump between the two samples; a resolved smooth input gives about $1 + (\omega \Delta t)^2/8$, a kink at most 1). The samples $i-1$ and $i$ are marked.

Both tests have a round-off floor of $10^{-9} \max_i |v_i|$. A marked sample takes the grid rate of the array rule, so near a jump a callable gives the rates of its sampled array, the trapezoidal integral of the rate equals the jump, and a note gives the times. Resolved smooth inputs and continuous inputs with a kink pass both tests and keep their rates.

### Moving control surfaces

Time-varying control deflections $\delta(t)$ [rad] rotate the vortex-ring corners, collocation points, boundary normals, side polylines and physical trailing edges aft of the hinge line about each strip hinge axis by $\Delta\delta(t) = \delta(t) - \delta_0$, using Rodrigues' rotation formula and the sealed hinge geometry of `ventorum.geometry.lattice`. Points on the moving flap add the hinge rotation velocity $\mathbf v_\text{flap} = \boldsymbol\omega_\text{hinge} \times (\mathbf p - \mathbf H)$ [m/s] (rotated into mean-flight axes).

At a transition between controls with different hinges, each edge uses its own hinge fraction and the far neighbour hinge of the lattice builder. Bound points, collocation points and normals use the same selection rules as a built deflection. A constant command therefore reproduces the built geometry to round-off.

When a hinge moves a chordwise node, adjacent panels can have different
vortex core radii. On strips without a leg chain, write the bound ring as
the difference of two closed paths to the wake origin (Katz and Plotkin
2001, chapters 12 and 13). Let $H_j(r)$ denote the path from bound
segment $j$ through its hinge and trailing-edge nodes with core radius
$r$ [m]. At a sealed control transition, the time and harmonic solvers
add $H_{j+1}(r_j)-H_{j+1}(r_{j+1})$ to the influence of ring $j$.
Both copies of the return leg then have the same core at the control
points and the load points. This leaves the wake location unchanged.

In free air with rigid-body motion only, the real bound influence matrix $\mathbf A_{bb}$ is invariant and LU-factorised once. When a control surface deflects, only the columns of rings whose corners move and the rows of moved flap collocation points are recomputed in $\mathbf A_{bb}$ before refactorisation. In ground effect, the mirror image of the moved wing, flaps and wake updates at every step where the pose or flap deflections change.

### Gust onset and prescribed wake convection

A gust field supplies an air velocity $\mathbf v_g(\mathbf p, t)$ [m/s] in geometry axes added to the mean free stream $\mathbf V_0$:

```{math}
\mathbf V_\text{onset}(\mathbf p, t) = \mathbf V_0 + \mathbf v_g(\mathbf p, t).
```

This local onset enters three places at every step:

1. **Impermeability boundary condition** at moved collocation points $\mathbf p_c$:

```{math}
\left(\mathbf A_{bb} - \mathbf A_{bb,\text{img}}\right)\boldsymbol\Gamma^{(n)}
= \left(\mathbf v_\text{surf} - \mathbf V_\text{onset} - \mathbf v_\text{wake}\right) \cdot \mathbf n_{bc}.
```

2. **Kutta-Joukowski loads** at bound spanwise segments and chordwise legs, using $\mathbf V_\text{tot} = \mathbf V_\text{onset} - \mathbf v_\text{surf} + \mathbf v_\text{ind}$.
3. **Trailing-edge boundary load correction** at the moved physical trailing edge for $n \ge 1$, with $\Delta\gamma_{\text{TE},s} = f_{\text{TE},s}(\Gamma_{w,s}^{(n,1)} - \Gamma_{\text{TE},s}^{(n)})$ and $f_{\text{TE},s} = \Delta x_{\text{TE},s} / (2(\Delta x_{\text{TE},s} + \Delta x_w))$.

Apparent-mass loads add $\rho\,(\mathrm d\Gamma_p / \mathrm dt)\,\mathbf A_p$ over each physical ring area vector $\mathbf A_p$ [m$^2$], using a second-order backward difference for $n \ge 2$ and a first-order backward difference at $n = 1$ (zero at $n = 0$; Katz and Plotkin 2001, chapter 13). Force coefficients $(C_L, C_D, C_Y)$ project onto mean wind axes and moment coefficients $(C_l, C_m, C_n)$ use body axes of the mean state about $\mathbf x_\text{ref}(t)$, all normalised by the nominal $V_\infty$ and $\rho$ of the mean condition.

Strips without a geometric mean line also add the polar section moment, as in the steady loads (Katz and Plotkin 2001): $q_s c_s^2 w_s C_{m,s}$ [N m] about the unit axis $\mathbf n_{L,s}\times\mathbf d_s$. Here $\mathbf d_s$ is the local relative onset direction at the moved quarter chord, $q_s=\rho |\mathbf U_s|^2/2$, and $\mathbf n_{L,s}$ is the unit vector along $\mathbf d_s\times\mathbf l_s$. A linear polar uses `Cm0`; a table uses $C_m(\alpha_\text{eff})$ with $\alpha_\text{eff}=\alpha_{L0}+2\Gamma_{\text{TE}}/(|\mathbf U_s|c_s a_0)$. The onset includes rigid-body velocity and gust velocity. Geometric camber supplies its moment through the vortex loads and receives no additional polar moment. This rule also applies on the GPU and in free flight.

#### Optional profile drag

Set `profile_drag=True` to add a quasi-steady force on each physical
strip, including strips with geometric camber. The default is off.
[S. Düssler and R. Palacios (2024), equations 9 to 15](https://doi.org/10.2514/1.J063174)
add polar drag to the vortex loads and include its quarter-chord moment.
[A. Li, M. Gaunaa, G. R. Pirrung, A. Meyer Forsting and S. González Horcas (2022), sections 2.2.4 and 2.3](https://doi.org/10.5194/wes-7-1341-2022)
explain the choice of quarter-chord direction for rotating sections.

Ventorum uses the same local onset and circulation-based effective angle
as for the section couple. This differs in detail from Düssler and Palacios,
who take the incidence from the total section lift with a $2\pi$ slope and an
averaged section velocity: Ventorum uses the circulatory lift, without the
added-mass part, at the quarter chord, so that the steady VLM and the march
agree. Let $\mathbf r_s$ [m] be the rotated arm from
the moving reference to the strip quarter-chord midpoint. With reference
velocity $\dot{\mathbf x}_\text{ref}$ [m/s] and angular velocity
$\boldsymbol\omega$ [rad/s], the onset [m/s] is

```{math}
\mathbf U_s = \mathbf V_0 + \mathbf v_g(\mathbf x_\text{ref}+\mathbf r_s,t)
 - \dot{\mathbf x}_\text{ref} - \boldsymbol\omega\times\mathbf r_s.
```

Use `Cd0` for a linear section or interpolate the table at
$\alpha_\text{eff}$ [rad]. The strip force [N] and moment [N m] are

```{math}
\mathbf F_{p,s} = \tfrac12\rho\,(\kappa_s |\mathbf U_s|)^2 c_s w_s C_{d,s}(\alpha_\text{eff})\,
\frac{\mathbf U_s}{|\mathbf U_s|}, \qquad
\mathbf M_{p,s} = \mathbf r_s\times\mathbf F_{p,s}.
```

The factor $\kappa_s=|\mathbf W|/|\mathbf U|$ [-] is the ratio of the local speed
of the strip to its onset speed in the steady solve at the mean pose, as the
steady loads take it ([Speed of the profile
drag](forces_and_moments.md#speed-of-the-profile-drag)). The march keeps it
during the motion, so it agrees with the steady solve. A change of the
circulation or of the height during the motion does not change $\kappa_s$. The
steady ratio is meant for small motions about the mean pose near the ground.

Zero local speed gives zero force. Induced velocity affects the polar angle
through circulation, and the speed through $\kappa_s$. It does not enter the onset a second time. The
projection on the mean lift axis also enters `strip_cl`. The CPU and GPU
march use the same host polar lookup. The force changes free motion but
leaves circulation unchanged at a prescribed pose and wake.

Ground images change the circulation, as in the mirror model of
[W. F. Phillips and D. F. Hunsaker (2013), Fig. 1](https://doi.org/10.2514/1.C032152).
Only the real wing receives drag. The polar has no extra height correction
or dynamic stall model. The ring drag is a near-field force. Even in
steady flow, the finite wake and the difference between near-field and
Trefftz drag can leave a difference from the steady solver's `CD_total`.

With `wake_alignment="body"` in free air, the harmonic pitch response is not in general the periodic limit of this march. The harmonic pitch geometry keeps the steady wake aligned with the body, but the march convects shed rows in a direction fixed in space. Use `wake_alignment="freestream"` for a periodic comparison of pitch or plunge motions.

Without a gust, wake nodes convect with the uniform base wake velocity $V_\infty \hat{\mathbf d}_s$ [m/s]. When a gust is given, the stationary wake-row cache is turned off and existing wake node lines advect from $t_{n-1}$ to $t_n$ by classical fourth-order Runge-Kutta (RK4) integration of:

```{math}
\frac{\mathrm d\mathbf p}{\mathrm dt} = V_\infty \hat{\mathbf d}_s + \mathbf v_{g,\text{conv}}(\mathbf p, t),
```

where $\mathbf v_{g,\text{conv}} = \mathbf v_g$ in free air and $\mathbf v_{g,\text{conv}} = \mathbf v_g - (\mathbf v_g \cdot \mathbf n_g)\mathbf n_g$ in ground effect so that wake nodes stay above and parallel to the ground plane.

The built-in gust fields (`ventorum.unsteady.gusts`) use streamwise distance behind the gust front $\xi(\mathbf p, t) = x_\text{front} + V_\infty t - \mathbf p \cdot \mathbf d_0$ [m]:

- **Sharp-edged gust** (`sharp_edged`): $\mathbf v_g = A\,\hat{\mathbf u}$ for $\xi \ge 0$ and $\mathbf 0$ for $\xi < 0$ (Bisplinghoff, Ashley and Halfman 1955, chapter 5).
- **1-cosine discrete gust** (`one_minus_cosine`): $\mathbf v_g = \tfrac{1}{2}A\bigl(1 - \cos(2\pi\xi / L)\bigr)\hat{\mathbf u}$ for $0 \le \xi \le L$ and $\mathbf 0$ outside (Hoblit 1988, chapter 2).
- **Horizontal wind shear** (`wind_shear`): $\mathbf v_g = f(t)\,U(h)\,\hat{\mathbf u}$ where $h$ is height above the ground (`ground.height`) or, in free air, the coordinate $h = \mathbf p \cdot \mathbf e_z$ along the mean-flight vertical $\mathbf e_z$ = `lift_direction(alpha)` from the geometry origin (so points on one line along the mean flight path see one wind speed; $h = z$ at $\alpha = 0$; the bank angle does not tilt this axis in free air, as it does not tilt the free-air mean-flight frame). Built-in profiles are `linear_shear` ($U(h) = u_0 + (\mathrm du/\mathrm dz)(h - z_\text{ref})$) and `logarithmic_shear` for the neutral atmospheric surface layer (Stull 1988, chapter 9; Garratt 1992, chapter 3):

```{math}
U(h) = U_\text{ref}\,\frac{\ln(h / z_0)}{\ln(z_\text{ref} / z_0)} \quad (h > z_0), \qquad
U(h) = 0 \quad (h \le z_0).
```

### Viscous strip coupling

With `polars`, solve the [V1 section equations](viscous_alpha_correction.md)
inside each step. Use only the circulatory part of lift in this solve.
For the known wake, let $A$ be the bound influence matrix [1/m] and $b$
the uncorrected right-hand side [m/s]. A positive strip turn $\delta$
[rad] reduces the incidence. The correction columns $B$ [m/s/rad]
project the local onset derivative onto the panel normals. Thus

$$
\Gamma = A^{-1}b + G\delta,\qquad G=A^{-1}B,\qquad
C_{l,j}=\frac{2\Gamma_{\mathrm{TE},j}}{U_j c_j}.
$$

Here $U_j$ [m/s] is the quarter-chord onset speed and $c_j$ [m] is
the strip chord. The last ring strength [m²/s] equals the sum of
the bound horseshoe strengths on that strip. Cache the response to
the two in-plane onset components with the bound factorization.
Rotate and scale those responses for the current onset. Use the
corrected strengths for all forces, the time derivative of circulation
and the next wake row. The steady initial wake uses the same residual
with its wake influence added to $A$.

With section slope $a$ [1/rad], zero-lift angle $\alpha_0$ [rad]
and thin-airfoil zero-lift angle $\alpha_{0t}$ [rad], the lift equation is

$$
\alpha_v=\alpha_0+C_l/a+\delta_1+s_2\delta_2,\qquad
R_l=C_l-C_{l,\mathrm{target}}(\alpha_v)+a(\alpha_0-\alpha_{0t})=0.
$$

Use the second mode $x/c-1/2$ only with at least two chordwise panels
and moment data on all strips. The coefficient $s_2$ is the discrete
section lift response to that mode divided by the response to a uniform
turn. Match the equivalent section moment $m_0+m_l C_l+m_2\delta_2$
to the polar moment with the V1 flap offset. This follows Mukherjee
and Gopalarathnam (2006) with the section correction of Stadlberger
(2016, section 3.5.2). Otherwise set $\delta_2=0$ and add the available
moment difference as a quarter-chord couple. The polar drag acts
along the local onset. The static parts of drag and moment use the
polar at $\alpha_v$. The pressure lag below remains a diagnostic.

#### Goman-Khrabrov separation state

Without lag, the target is the static polar. For dynamic separation,
Goman and Khrabrov (1994) use the attached chord fraction $X$ [-].
With time constants $T_1,T_2$ [s] the equation is

$$
T_1\dot X+X=X_0(\alpha_v-T_2\dot\alpha),\qquad
T_i=\mathrm{tau}_i\,c/(2U).
$$

The default NACA 0015 ramp values are $T_1=0.52c/U$ and $T_2=4.5c/U$.
Use the kinematic onset angle at the three-quarter chord for the rate
[rad/s]. Use a backward difference on the first interval and a
second-order backward difference thereafter. This keeps the rate
independent of the trial circulation. Start at static equilibrium.

Let $L=a_p(\alpha-\alpha_{0p})$ denote the linear fit of the section
polar. Use circulation lift where the polar supplies it. Invert the
static Kirchhoff law of Leishman and Beddoes (1989) on its physical
branch. At zero linear lift take $X_0=1$.

$$
F(X)=\frac{(1+\sqrt X)^2}{4},\qquad
X_0=\left(2\sqrt{\operatorname{clip}(C_{l,s}/L,1/4,1)}-1\right)^2,
$$
$$
C_{l,\mathrm{target}}=C_{l,s}+L[F(X)-F(X_0)].
$$

The difference form retains the static polar even when the inversion
clips. It adds no second attached-flow wake lag or apparent mass.
For $r=\Delta t/T_1$, $w=1-\exp(-r)$ and delayed angle $d$, integrate
the exponential kernel with four-point Gauss-Legendre quadrature in
its cumulative weight. Interpolate $d$ between the two step endpoints.

$$
X_n=(1-w)X_{n-1}+w\int_0^1 X_0\left(d_{n-1}+
\left[1+\frac{\log(1-u w)}{r}\right](d_n-d_{n-1})\right)\,du .
$$

For $T_1=0$, use $X_0(d_n)$ directly. Newton iteration differentiates
the update with respect to the trial angle and starts from the last
accepted turns. A backtracking line search accepts a step only if it
decreases the squared residual. The iteration stops when the largest
residual is below $10^{-12}$.

The section tables are piecewise cubic, so the residual has continuous
slopes but can have a local minimum near a sharp lift peak. There the
line search can stop with a nonzero residual. In that case, restart
Newton once. For each tabulated strip with a residual of at least half
the largest residual, move the trial angle to its mirror image across
the nearest table knot. Use the local derivative of the angle with
respect to the strip turn for this move. Keep the restart result only
if its largest residual is smaller. If the largest residual stays at
or above $10^{-12}$, the result gives the warning "The strip Newton
solve did not converge" with the peak residual. The trust score then
gets the numerical penalty of a steady viscous coupling that did not
converge, once per result. Free-flight subiterations restore the stored turns,
attachment, delayed angle and rate history. The reported overshoot is
the largest positive difference $C_{l,\mathrm{target}}-C_{l,s}$ across
strips and steps. The stalled strip count uses the static slope at
$\alpha_v$ and excludes a clamped endpoint without an interior peak.

The GPU holds the packed section cubics, Newton matrices and attachment
history. V1 resolves the tables, section geometry and source calls on
the CPU. The quarter-chord force calculation also uses host arrays.
The Goman-Khrabrov model has no leading-edge vortex state, spanwise
boundary-layer transport or ground correction to the lag constants.

(leading-edge-vortex-model)=
#### Leading-edge vortex

The optional Sheng-Galbraith-Coton model adds a leading-edge vortex
to the same circulation solve. Sheng, Galbraith and Coton (2007, 2008)
give a low-speed onset criterion and explicit vortex loads. The
incompressible reduction of Hansen, Gaunaa and Aagaard Madsen (2004,
p. 7) omits unsteady leading-edge separation. The lattice already
supplies the attached-flow wake and apparent mass. This implementation
uses only the separation and vortex parts of the low-speed model.

Let $h=2U\Delta t/c$ be the step in semichord times and $r$ the
kinematic angle change per semichord time [rad]. Use the same
three-quarter-chord rate estimate as for Goman-Khrabrov. For the
angle lag in Eq. 7 of Sheng et al. (2008), integrate a linear change
in $\alpha_v$ [rad] exactly. With $q=h/T_\alpha$ and $w=1-e^{-q}$,

$$
\alpha'_n=\alpha'_{n-1}+w(\alpha_{v,n-1}-\alpha'_{n-1})
+(1-w/q)(\alpha_{v,n}-\alpha_{v,n-1}).
$$

On the outward stroke, use the shift in Eqs. 12 to 14. On the return
stroke set the shift to zero. Use the signed extension about the polar
zero-lift angle $\alpha_{0p}$ [rad].

$$
d=\alpha'-\operatorname{sign}(r)
(\alpha_{\rm ds0}-\alpha_{\rm ss})\min(|r|/r_0,1),\qquad
|d-\alpha_{0p}|\geq\alpha_{\rm ss}.
$$

At the end of a step, store the sign of the side that meets this
criterion. Require an interior static lift extremum on that side.
Use the stored flag for the next step. This freezes onset through
Newton iterations and free-flight retries, even when the section
table changes. Start the clock $\tau$ at onset and advance it by $h$.
Keep the side fixed during the pulse. Wait for the angle to return
below the threshold before another pulse. Initialise the lag and
attachment at equilibrium. An initially stalled strip starts with
a spent pulse. The step size limits the resolution of onset.

Use the inverse Kirchhoff law above for $f=X_0(\alpha_v)$ and
$f'=X_0(d)$. This substitutes the supplied static polar for the
two exponential fits in Eq. 9 of Sheng et al. (2008).
The boundary layer also takes time to respond to the change in $f'$.
Dyachuk and Goude (2015), Eqs. 10 to 12, use the dynamic separation
point $f''$ in the force law even before vortex onset. While the
trigger is armed, use their update with $T_f=3$ semichord times by
default. Let $D_n=f'_n-X_n$ and initialise $D_0=0$.

$$
D_n=e^{-h/T_f}D_{n-1}+e^{-h/(2T_f)}(f'_n-f'_{n-1}),\qquad
X_n=f''_n=f'_n-D_n .
$$

Store the accepted $f'_{n-1}$ because the polar can change between
steps. With $p=e^{-h/(2T_f)}$, the weights of $X_{n-1}$, $f'_{n-1}$
and $f'_n$ are $p^2$, $p(1-p)$ and $1-p$. They keep $X_n$ in $[0,1]$.
The Newton derivative is $(1-p)\,\partial f'_n/\partial\alpha_{v,n}$.
In fully attached flow both static fractions stay at unity. The lift
correction then vanishes. For a smooth polar the correction also
tends to zero as the pitch rate tends to zero.

After onset, keep the loss scale of Sheng et al. (2008), Eq. 15,
and the return scale from their ramp-down fit, Eqs. 18 and 19.
Hold the target over the step and use

$$
X_n=X_{n-1}+(1-e^{-h/T})(f'-X_{n-1}),\qquad
T=T_v\ \text{for loss},\quad T=T_r\ \text{for recovery}.
$$

Use $X_n$ in the lift difference above in both phases. Use $T_f$
again when the trigger rearms. The exponential recovery approximates
the return process. It omits the constant-gradient convection interval
of Sheng et al. The angle lag and the separation lag both act on the
return stroke. This can delay reattachment.

For the additional loads in Eqs. 16 and 17, stop the pulse at the
first zero of the decay. Sheng et al. use $f'-f$ in Eq. 17a.
Ventorum uses $X_n-f$ as in $C_N^v=B_1(f''-f)V_x$ of Dyachuk and
Goude (2015), Eq. 13. With side $\sigma=\pm1$, use only excess
attachment on that side.

$$
V_x=\begin{cases}
\sin^{3/2}(\pi\tau/(2T_v)) & 0<\tau<T_v,\\
\cos^2(\pi(\tau-T_v)/T_{vl}) & T_v\le\tau<T_v+T_{vl}/2,\\
0 & \text{otherwise},
\end{cases}
$$
$$
\Delta C_N=\sigma B_1\max(X_n-f,0)V_x,\qquad
\Delta C_m=B_2[1-\cos(\pi\min(\tau,T_v)/T_v)]\Delta C_N .
$$

The cosine in Eq. 17b of Sheng et al. uses the vortex travel time
$T_v$. Ventorum limits this phase with the centre of pressure law of
Leishman and Beddoes (1989), $x_{cp}=K_v[1-\cos(\pi\tau/T_{vl})]$ and
$C_m^v=-x_{cp}C_N^v$, as given by Bangga, Lutz and Arnold (2020),
Eqs. 26 and 27. There the phase stays in $[0,\pi]$ while the vortex
crosses the chord. Here the pulse peaks at $T_v$, when the vortex
reaches the trailing edge. Thus the arm grows to $2B_2$ at $T_v$ and
holds until the pulse ends. The centre of pressure moves only aft.

Set the feed to zero if the incidence crosses zero lift. Add
$\Delta C_N\cos\alpha_v$ to the lift target and
$\Delta C_N\sin\alpha_v$ to profile drag. Add $\Delta C_m$ to
the second mode or the quarter-chord couple. Differentiate both
targets with respect to the trial incidence. The stored state and
its restore operation include the effective angle, lag, separation
target, side and age on the CPU and GPU.

The angle and recovery defaults come from the NACA 0012 row of
Sheng et al. (2008), Table 1. The force gain comes from Dyachuk
(2015), Table 3.1.

Ventorum borrows the numerical defaults for the two vortex times
from Melani et al. (2024), Table 5. In their Beddoes-Leishman model,
$T_{v0}=6$ sets the baseline decay rate of vortex lift and
$T_{vl}=7.5$ is the time for the vortex to cross the chord.
Their Eq. A.37 uses the convection time in the moment phase and
gives the signed arm factor $-0.25$. In Ventorum, $T_v=6$ sets the
time to the peak of $V_x$, the arm phase and the time scale for loss
of attachment. Here $T_{vl}=7.5$ sets the scale of the squared cosine
decay. The decay lasts $T_{vl}/2$. All times use local semichord
travel times.

These empirical inputs do not give a calibration for another airfoil, Reynolds
number or ground clearance. The strips have no
spanwise transport of separated flow. The vortex changes the shed
circulation through the strip solve. It has no separate wake grid.

The trust notes warn when the peak local Mach number of the march is
above 0.3, because the constants are for low Mach numbers. This
warning also applies the compressibility penalty of the steady
local-Mach envelope rule to the trust score. The trust notes also
warn when $\alpha_{\rm ss}$ is more than 1 deg above the static lift
peak of the supplied polar, because the onset can then be late. This
warning does not change the trust score.

Known limits. The earlier comparisons with published NACA 0012
oscillating-airfoil data predate the separation lag before onset.
The attached-flow and slow-ramp
checks do not validate the loads in dynamic stall. Keep these limits
in mind when you interpret a result.

- The model can underestimate the magnitude of the nose-down moment
  peak in deep stall.
- The two lags on the return stroke can delay reattachment.
- The light-stall phase and the light-stall reattachment are not
  verified, because no resolved reattachment marker was available for
  those cases.
- On a finite wing the model captures the unloading from midspan to
  the tip, but the section lift near a round tip can be too low.

### Pressure lag for the stall check

The CPU and GPU use the leading-edge pressure criterion of J. G. Leishman
and T. S. Beddoes (1989). For one strip, let $U_n$ [m/s] be the magnitude of
the relative onset velocity at the moved quarter chord. Let $c$ and $w$
be the strip chord and width [m]. Project the Kutta-Joukowski force,
the trailing-edge correction and the apparent-mass force [N] on the
strip normal in the current pose. Exclude profile drag. The potential
normal-force coefficient and the distance in semichords are

```{math}
C^P_{N,n} = \frac{\mathbf n_n\cdot(\mathbf F_{KJ,n}+\mathbf F_{TE,n}
+\mathbf F_{AM,n})}{\tfrac12\rho U_n^2 c w},
\qquad \Delta s_n = \frac{(U_{n-1}+U_n)\Delta t}{c}.
```

The first sample has zero pressure deficiency. At each subsequent step,
apply the change in potential load at the midpoint of the interval.

```{math}
D_0=0,\qquad
D_n=e^{-\Delta s_n/T_p}D_{n-1}
+e^{-\Delta s_n/(2T_p)}(C^P_{N,n}-C^P_{N,n-1}),
\qquad C'_{N,n}=C^P_{N,n}-D_n.
```

The module constant `_PRESSURE_LAG_TP` gives $T_p=1.7$ semichord times,
the NACA 0012 value. Other sections can have different time constants.
At zero local speed the input coefficient is set to zero. Each free-flight
iteration starts from the last accepted sample. Only the accepted load
enters the next step. The [trust score](trust_score.md#stall-in-unsteady-load-histories)
compares $C'_{N,n}$ with the static section limits. The lag can reduce
the effect of a brief impulse. Local pressure accounts for a steady
headwind. This diagnostic does not model separated flow or change the
forces, moments or reported `strip_cl`.

### Indicial response definitions

On a loaded wing the solver subtracts two marches and divides the difference by the step amplitude. With profile drag on, the baseline includes drag even at zero lift. The steady incidence derivative uses the same option for the projected near-field force and moment. Its profile drag includes the change of the strip speed with the incidence, which is not zero near the ground. The march keeps $\kappa_s$ of the mean state. This division amplifies round-off. The float32 result notes give the expected size of this effect at the default amplitude. The usual dispatch rules apply.

`ventorum.indicial_response` computes unit-step responses per unit step amplitude (subtracting the zero-perturbation baseline transient when the mean state carries lift) as functions of $s = 2 V_\infty t / c_\text{ref}$ [-]:

- `kind="alpha"` (**Wagner**, Wagner 1925): uniform gust $\mathbf{w}_g = V_\infty \cos\beta \, \hat{\mathbf{k}}(\alpha) \, \Delta\alpha$ [m/s] over the whole wing at $t = 0$, where $\hat{\mathbf{k}}(\alpha)$ is the lift direction (`lift_direction(alpha)`): the change of the free-stream vector for a step $\Delta\alpha$. With no sideslip it is the vertical gust $V_\infty \Delta\alpha$ normal to the free stream. Reference 2D approximation (Jones 1940, NACA Report 681):

```{math}
\Phi(s) \approx 1 - 0.165\,e^{-0.0455 s} - 0.335\,e^{-0.300 s}.
```

- `kind="gust"` (**Kussner**, Kussner 1936): sharp-edged vertical gust $w_g = V_\infty \Delta\alpha_g$ [m/s] with $x_\text{front}$ at the foremost leading-edge point along $\mathbf d_0$ at $t = 0$. Reference 2D two-exponential approximation (Sears and Sparks 1941; Bisplinghoff, Ashley and Halfman 1955, chapter 5):

```{math}
\psi(s) \approx 1 - 0.500\,e^{-0.130 s} - 0.500\,e^{-1.000 s}.
```

- `kind="control"`: step deflection $\Delta\delta$ [rad] of a named control surface at $t = 0$ with zero hinge rate for $t \ge 0^+$.

### Gust front sampling

On a fixed wing the sharp front switches the gust velocity at a
collocation point when the front reaches that point. During one step
the front travels $V_\infty\Delta t$ [m]. With strong taper this distance
can span several local panels near the tip and less than one near the
root. Some strips then get no new gust input while others get several
new points in the same step. The apparent-mass force depends on the
backward difference of circulation. It can amplify these jumps and give
a sawtooth in the early lift history. The difference at the next step
still uses the last change after the front clears the wing.

Check the first few semichords when you refine the mesh. Reducing
$\Delta t$ alone can increase the jumps in the circulation derivative.
If the physical gust has a finite rise, use a gust callable in
`time_response` to prescribe that rise. Thormann, Bekemeyer and Timme
(2016, section 3.2) used a linear ramp in a CFD study. A ramp of length
$L$ [m] multiplies the final velocity by
$\min(1,\max(0,\xi/L))$. It spreads the onset over several samples
when $L > V_\infty\Delta t$ and delays the lift response.
`indicial_response(kind="gust")` retains the sharp step.

### Free-body flight coupling

`ventorum.free_flight` replaces the prescribed pose of the selected degrees of freedom with the rigid-body equations of motion (`ventorum.unsteady.freeflight`). The inertial frame is the mean-flight frame $(\mathbf e_x, \mathbf e_y, \mathbf e_z)$ above; it translates at $\mathbf V_0$ [m/s]. Gravity acts along $-\mathbf e_z$ with $g$ [m/s^2]. The loads on the body are the aerodynamic force and moment of the step (from the coefficients with the nominal $q_\infty S_\text{ref}$, moved from the reference point to the centre of gravity), the weight, and the thrust force $\mathbf F_T$ [N] and moment $\mathbf M_T$ [N m] in body axes at the point $\mathbf r_T$ [m].

With the centre of gravity at the body offset $\mathbf r$ [m] from the reference point, the generalised coordinates are the pose rates $\mathbf u = [\dot{\mathbf p}, \dot{\boldsymbol\eta}]$, with $\mathbf p = (x, y, z)$ and $\boldsymbol\eta = (\phi, \theta, \psi)$. The body angular velocity is $\boldsymbol\omega_b = \mathbf S(\phi, \theta)\,\dot{\boldsymbol\eta}$ and the centre-of-gravity velocity is $\mathbf v_{cg} = \dot{\mathbf p} + \mathbf J \dot{\boldsymbol\eta}$, with $\mathbf J = -\mathbf E^T \mathbf R [\mathbf r]_\times \mathbf S$. The Newton and Euler equations about the centre of gravity (Etkin and Reid 1996, chapter 4; Stevens and Lewis 2003, chapter 1), projected on the partial velocities (Kane and Levinson 1985), give

```{math}
\mathbf G^T
\begin{bmatrix} m\mathbf I & 0 \\ 0 & \mathbf I_b \end{bmatrix}
\mathbf G\,\dot{\mathbf u}
= \mathbf G^T
\begin{bmatrix}
\mathbf F_{\text{net},I} - m\,\mathbf a_\text{vel} \\
\mathbf M_{cg,b} - \boldsymbol\omega_b \times \mathbf I_b \boldsymbol\omega_b - \mathbf I_b \dot{\mathbf S}\dot{\boldsymbol\eta}
\end{bmatrix},
\qquad
\mathbf G = \begin{bmatrix} \mathbf I & \mathbf J \\ 0 & \mathbf S \end{bmatrix},
```

where $\mathbf a_\text{vel} = \mathbf E^T \mathbf R\bigl((\dot{\mathbf S}\dot{\boldsymbol\eta}) \times \mathbf r + \boldsymbol\omega_b \times (\boldsymbol\omega_b \times \mathbf r)\bigr)$ is the velocity-dependent part of the centre-of-gravity acceleration. Only the rows of the free degrees of freedom are solved; the prescribed degrees of freedom enter with their accelerations on the right-hand side. The 3-2-1 kinematics are singular at $|\theta| = 90$ deg, and pitch angles of 89 deg or more are refused.

Each step couples the loads and the motion implicitly. The free state at step $n + 1$ is predicted by second-order extrapolation, the loads of step $n + 1$ are computed from the restored solver state, and the equations of motion are integrated from $n$ to $n + 1$ with the trapezoidal rule. The sub-iterations repeat with Aitken dynamic relaxation (Irons and Tuck 1969; Kuttler and Wall 2008) until the relative change of the state is below `coupling_tol` (default $10^{-10}$), with at most `max_subiterations` (default 20) per step. The apparent-mass load makes the plain fixed-point iteration slow or unstable for light bodies; the relaxation removes most of this effect.

The steady imbalance is the steady aerodynamic load plus weight, without
thrust, about the centre of gravity. A constant thrust force and moment
equal to minus this imbalance trim the mean state. Both starts retain the
section pitching couples.

With `initial_wake="impulsive"` the initial load differs from the steady
load. The steady VLM supplies the trim load at the initial control settings.
By default the force uses induced drag and the moment excludes profile
drag at every reference. With `profile_drag=True` the force uses
$C_{D_i}+C_{D_p}$. In both modes the solver transfers the full steady
moment to the centre of gravity with the near-field force that produced it
(with profile drag only when `profile_drag=True`). Thus the difference between Trefftz and near-field induced
drag has no moment arm about the centre of gravity. Moving the reference
does not change the trim at a fixed centre of gravity and ground plane.

With `initial_wake="steady"` the march supplies its own trim load at the
mean pose and zero rates with the initial control deflections and no
gust. This trims the discrete march exactly at $t=0$ in undisturbed flow.
The far end of the finite starting wake moves aft during the march and
leaves a small drift that decreases with starting-wake length $L_0$.
In ground effect, the run stops when a wing or flap node reaches the
ground, and the result holds the valid steps.

### Case batching

`ventorum.time_response_batch` and `ventorum.free_flight_batch` run many time-domain cases of one aircraft in one call. The shared inputs (`geometry`, `condition`, `settings`, `t_end` or `n_steps`, `dt`, `store`, and for free flight `mass`, `inertia`, `cg`, `gravity`, `coupling_tol`, `max_subiterations`) are validated once, and the vortex lattice and steady mean-state base solve are built once. Each case then runs the exact single-call solver path with its own per-case inputs (`motion`, `controls`, `gust`, `profile_drag`, `initial_wake`, `initial_wake_length`, and for free flight `dofs`, `initial_state`, `thrust`, `thrust_point`), so every result equals the single call bit for bit in case order.

On the CPU, the cases run across worker threads with the two-level parallel plan of `ventorum.utils.parallel` (cases in parallel, kernel threads per case from the plan, controlled by `n_jobs`). Because the workers are threads, Python callables in a case work without pickling. When the GPU device is selected (`"gpu"`, or `"auto"` at or above `GPU_MIN_BOUND_RINGS` bound rings), the cases run one after another on the GPU.

## Assumptions

- Incompressible potential flow (Mach $\le 0.3$) with optional section polar corrections.
- Thin lifting surfaces represented by quadrilateral vortex rings.
- Prescribed wake without induced wake roll-up or vortex-sheet stretching.
- In ground effect, the gust field is applied as given (not mirror-reflected); a gust with a ground-normal component does not satisfy ground impermeability by itself, and wake convection uses only the ground-parallel gust component.
- Wind shear is rotational flow. The potential-flow solver neglects background vorticity transport and feels shear only as a spatially varying onset velocity at the wing and wake nodes.

## Envelope

- **Solver scope.** Select `solver_type="vlm"` or `"auto"` for this lattice model. The time functions refuse lifting-line and Fourier solvers.
- **Compressibility.** Mach numbers above `MACH_LIMIT_INCOMPRESSIBLE` ($0.3$) raise `InputError`. A stated Mach number up to this limit gives no correction: the march and its steady metadata solves (base state, free-flight steady imbalance, indicial steady limits) use the same incompressible model, also in ground effect. The trust checks use the stated Mach number.
- **Ground clearance.** A mean geometry at or below the ground raises `GroundStrikeError`. A wing, deflected flap or vortex ring node (ring corners and side nodes; the ring lattice extends aft of the trailing edge) reaching or crossing the plane during prescribed motion raises `InputError`; `free_flight` stops with a note instead.
- **Device and precision.** Time-domain marching runs on the CPU (float64) or on a CUDA GPU (`float64` or `float32`, via `ventorum.gpu.set_device` and `ventorum.gpu.set_precision`). With `"auto"`, the march runs on the GPU (with the precision of `ventorum.gpu`) when it has at least `GPU_MIN_BOUND_RINGS` = 256 bound rings, and on the CPU in float64 below. A GPU step has a fixed cost (kernel launches and host synchronisations) that a smaller lattice does not recover at any step count, so the step count and the ground do not change the choice. Requesting `"gpu"` without CUDA, or two GPU out-of-memory errors, falls back to the CPU in float64 with a note in `notes` and `trust.warnings`.
- **Chordwise resolution.** `n_chord < 8` adds a trust warning while keeping the steady trust score and rating of the mean state.
- **Wake step.** A strip with `dx_TE/dx_w` outside `[0.8, 1.25]` adds the ratio range to `trust.warnings` and `trust_notes`. This warning does not change the score or rating.

## Implementation

See [Estimate unsteady work and follow progress](../user/unsteady_work.md)
for the wake row count, step count and work of one or two marches.

- `ventorum.unsteady.timedomain`: `_TimeDomainStepper`, `_solve_time_rings`, `_TimeDomainResponse`, `_select_time_device`, 3-2-1 kinematics, moving control rig, RK4 gust wake convection. On the GPU, `_TimeDomainStepper` uses `ring_velocity_gpu`, `ring_velocity_sum_gpu` and `ring_normal_influence_gpu` (`ventorum.gpu.ring_kernels`) in the selected precision (`float64` or `float32`); `ring_velocity_sum_gpu` adds the circulation-weighted velocities of the wake and bound rings at the load points in float64 inside the kernel, so the march makes no full velocity tensor for these sums. It solves the bound system with PyTorch LU (`torch.linalg.lu_factor` and `torch.linalg.lu_solve`, factorised once when the matrix does not change), keeps the wake corner and circulation buffers on the device (so `save_state` and `restore_state` copy device buffers without host round trips), evaluates Python gust callables on the host per step and copies the velocities to the device, and releases its registered device buffers (`register_device_holder` and `release_gpu`) when the run ends.
- `ventorum.unsteady.gusts`: `sharp_edged`, `one_minus_cosine`, `wind_shear`, `linear_shear`, `logarithmic_shear`.
- `ventorum.unsteady.response`: `time_response`, `time_response_batch`, `TimeResponseResult`, `indicial_response`, `IndicialResult`, `_device_execution_notes` (records `device`, `precision` and execution or fallback notes).
- `ventorum.unsteady.freeflight`: the implicit free-body coupling (`_solve_free_flight`) and `FlightState`.
- `ventorum.unsteady.flight`: `free_flight`, `free_flight_batch` and `FreeFlightResult`.
- `ventorum.agent.tools`, `ventorum.agent.schemas`, `ventorum.agent.dispatcher`: `ventorum_time_response`, `ventorum_time_response_batch`, `ventorum_indicial_response`, `ventorum_free_flight` and `ventorum_free_flight_batch` tools.

## Verification

- `tests/test_unsteady_timedomain.py`: steady limit against `ventorum.analyze`; AR 40 Wagner build-up against Jones (1940); small-amplitude periodic limit against `_solve_harmonic_rings` in free air and ground effect; second-order time-step convergence; moving-flap and six-axis ground-image parity against explicit two-wing models; NumPy vs Numba backend parity.
- `tests/test_time_response.py`: round-off parity between `time_response` and `_solve_time_rings` with six-axis motion and moving flaps; zero-gust parity; uniform time-varying head-wind gust equivalence with `x_dot = -g` (free air and $h/c = 0.5$) and vertical gust equivalence with `z_dot = -w` (free air) to round-off; AR 40 Wagner (`kind="alpha"`) and Kussner (`kind="gust"`) verification against Jones (1940), Sears and Sparks (1941) / Bisplinghoff et al. (1955) and the exact 2D Kussner Fourier integral; 1-cosine gust agreement with Duhamel superposition of the solver's sharp-edged response; steady linear horizontal shear long-time limit against a direct steady ring solve; ground-effect horizontal gust mirror parity and vertical gust wake clearance; control-step limit against `ventorum.control_derivatives`; JSON serialisation, `store` options, trust and input checks.
- `tests/test_agent_time_response.py`: agent dispatcher and MCP server parity, waveform and gust parsers, work budget refusal and input checks.
- `tests/test_unsteady_freeflight.py`: all degrees of freedom frozen equals `_solve_time_rings` to round-off (free air and $h/c = 0.5$, with a moving flap and a gust); free fall, constant thrust and an offset centre of gravity without aerodynamics against the exact paths; torque-free rotation with energy and angular momentum conserved at second order in $\Delta t$; the large-mass limit; trimmed short-period frequency and damping against the linear model from `dynamic_derivatives`, in free air and at $h/c = 0.5$; second-order time-step convergence; a pitch damper against the linear model with the control derivatives; thrust callables; ground contact; input checks.
- `tests/test_free_flight.py` and `tests/test_agent_free_flight.py`: the public function and the agent tool equal the private coupling to round-off; steady-imbalance trim; the coupling options; JSON output, notes, ground contact and input checks.
- `tests/test_callable_jumps.py`: smooth, kinked and constant callables keep their rates bit for bit; a step at a sample time and between samples gives the rates of the sampled array and a note; `time_response` and `free_flight` with a step callable equal the run with its sampled array (the free-flight case diverged before); the agent step waveform on a sample time.
- `tests/test_gpu_time_march.py`: float64 (1e-11 relative) and float32 (float32 floor) GPU against CPU parity for `time_response`, `indicial_response` (`kind="alpha"`) and `free_flight` in free air and at $h/c = 0.5$ with six-axis motion, moving flaps, 1-cosine gusts, cambered rings and stationary ground caches; device-memory release; GPU out-of-memory and CUDA-hidden subprocess fallbacks; CPU device notes and automatic work selection.
- `tests/test_gpu_error_bars_and_indicial.py` checks the float32 notes and the gust and control steps on a loaded wing against CPU histories.
- `tests/test_steady_initial_wake.py`: bit-for-bit parity of the default `"impulsive"` start; `"steady"` start at the fixed mean pose against a direct steady ring solve to round-off and constant loads in free air and at $h/c = 0.5$; `"steady"` $C_L$ at $t = 0$ against `ventorum.analyze`; trimmed `free_flight` drift comparison; moving flaps and gusts from the steady state; `initial_wake_length` scaling and validation; agent tool schema, parity and work-budget checks; and GPU against CPU parity in float64 and float32.
- `tests/test_time_domain_batch.py`: bit-for-bit parity of 3-case `time_response_batch` (with `n_jobs=1` and `n_jobs=2`) and `free_flight_batch` against single calls; input validation (empty list, unknown key, shared key in a case, failed case index); `ventorum_time_response_batch` and `ventorum_free_flight_batch` parity, MCP, Gemini JSON-text controls and summed work-budget refusal; sequential GPU dispatch and GPU batch parity.

## References

- W. Sheng, R. A. McD. Galbraith and F. N. Coton, [Improved Dynamic-Stall-Onset Criterion at Low Mach Numbers](https://doi.org/10.2514/1.29163), *Journal of Aircraft* 44(3), 2007, pp. 1049-1052.
- W. Sheng, R. A. McD. Galbraith and F. N. Coton, [A Modified Dynamic Stall Model for Low Mach Numbers](https://doi.org/10.1115/1.2931509), *Journal of Solar Energy Engineering* 130(3), 2008, 031013.
- M. H. Hansen, M. Gaunaa and H. Aagaard Madsen, [A Beddoes-Leishman Type Dynamic Stall Model in State-Space and Indicial Formulations](https://backend.orbit.dtu.dk/ws/portalfiles/portal/7711084/ris_r_1354.pdf), Risø-R-1354(EN), 2004.
- E. Dyachuk and A. Goude, [Simulating Dynamic Stall Effects for Vertical Axis Wind Turbines Applying a Double Multiple Streamtube Model](https://doi.org/10.3390/en8021353), *Energies* 8(2), 2015, pp. 1353-1372.
- G. Bangga, T. Lutz and M. Arnold, [An improved second order dynamic stall model for wind turbine airfoils](https://doi.org/10.5194/wes-2020-75), *Wind Energy Science Discussions*, 2020, wes-2020-75.
- E. Dyachuk, [Aerodynamics of Vertical Axis Wind Turbines](https://uu.diva-portal.org/smash/get/diva2%3A847672/FULLTEXT01.pdf), Uppsala University, 2015, p. 31.
- P. F. Melani, N. Aryan, L. Greco and A. Bianchini, [The Beddoes-Leishman dynamic stall model](https://doi.org/10.1016/j.rser.2024.114677), *Renewable and Sustainable Energy Reviews* 202, 2024, 114677.
- M. Goman and A. Khrabrov, [State-Space Representation of Aerodynamic Characteristics of an Aircraft at High Angles of Attack](https://doi.org/10.2514/3.46618), *Journal of Aircraft* 31(5), 1994, pp. 1109-1115.
- R. Mukherjee and A. Gopalarathnam, [Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach](https://doi.org/10.2514/1.15149), *Journal of Aircraft* 43(3), 2006, pp. 660-668.
- K. F. Stadlberger, [Modelling and Performance Aspects of Coanda Flap Systems](https://mediatum.ub.tum.de/?id=1307255), Technical University of Munich, 2016, section 3.5.2.

- J. G. Leishman and T. S. Beddoes, [A Semi-Empirical Model for Dynamic Stall](https://doi.org/10.4050/JAHS.34.3.3), *Journal of the American Helicopter Society* 34(3), 1989, pp. 3-17.

- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001, chapter 13 (time-domain vortex-ring lattice, impulsive start, unsteady Kutta condition, unsteady Bernoulli loads and method of images).
- B. Etkin and L. D. Reid, *Dynamics of Flight: Stability and Control*, 3rd ed., Wiley, 1996, chapter 4 (3-2-1 Euler rotation sequence and angular-velocity kinematics, rigid-body equations of motion).
- B. L. Stevens and F. L. Lewis, *Aircraft Control and Simulation*, 2nd ed., Wiley, 2003, chapter 1 (rigid-body equations and Euler-angle kinematics).
- T. R. Kane and D. A. Levinson, *Dynamics: Theory and Applications*, McGraw-Hill, 1985 (partial velocities and the generalised equations of motion).
- B. M. Irons and R. C. Tuck, "A version of the Aitken accelerator for computer iteration", *International Journal for Numerical Methods in Engineering* 1, 1969, pp. 275-277.
- U. Kuttler and W. A. Wall, "Fixed-point fluid-structure interaction solvers with dynamic relaxation", *Computational Mechanics* 43, 2008, pp. 61-72.
- H. Wagner, "Uber die Entstehung des dynamischen Auftriebes von Tragflugeln", *ZAMM* 5(1), 1925, pp. 17-35 (indicial lift after an incidence step).
- H. G. Kussner, "Zusammenfassender Bericht uber den instationaren Auftrieb von Flugeln", *Luftfahrtforschung* 13(12), 1936, pp. 410-424 (sharp-edged gust penetration).
- R. T. Jones, "The Unsteady Lift of a Wing of Finite Aspect Ratio", NACA Report 681, 1940 (two-exponential Wagner approximation and finite-span tip relief).
- W. R. Sears and B. O. Sparks, "On the Reaction of an Elastic Wing to Vertical Gusts", *Journal of the Aeronautical Sciences* 9(2), 1941, pp. 64-67 (two-exponential Kussner approximation).
- R. L. Bisplinghoff, H. Ashley and R. L. Halfman, *Aeroelasticity*, Addison-Wesley, 1955, chapter 5 (Wagner, Kussner and discrete gust response).
- F. M. Hoblit, *Gust Loads on Aircraft: Concepts and Applications*, AIAA, 1988, chapter 2 (1-cosine discrete gust profile).
- R. Thormann, P. Bekemeyer and S. Timme, [Reduced Order Modelling of Gust Analysis Using Computational Fluid Dynamics](https://files.eccomasproceedia.org/papers/eccomas-congress-2016/5441.pdf?mtime=20170308164805#page=9), ECCOMAS Congress, 2016, section 3.2 (linear gust ramp).
- R. B. Stull, *An Introduction to Boundary Layer Meteorology*, Kluwer Academic Publishers, 1988, chapter 9 (logarithmic wind profile of the neutral atmospheric surface layer).
- J. R. Garratt, *The Atmospheric Boundary Layer*, Cambridge University Press, 1992, chapter 3 (atmospheric surface-layer logarithmic wind profile).
