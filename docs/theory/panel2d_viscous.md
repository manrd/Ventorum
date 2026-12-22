# 2D viscous-inviscid solver (Ventorum-2D)

## Model

`solve_viscous` (`ventorum/panel2d/viscous.py`) couples the panel method of [](panel2d.md) with the integral boundary layer of [](ibl2d_march.md) on the upper surface, the lower surface and the wake. The boundary layer acts on the outer flow by wall and wake transpiration (Lighthill 1958): a source sheet of strength $\sigma = dm/d\xi$, $m = u_e\delta^*$ the mass defect. The whole system is solved by one global Newton iteration with the edge velocity eliminated (fully simultaneous coupling; Drela and Giles 1987; Drela 1989, the papers only). The engine is `ventorum/panel2d/vii.py`; the inviscid data are built in `ventorum/panel2d/coupling.py`.

## Local curvature errors in the input

A single displaced ordinate can give a large acceleration followed by
a large deceleration in the inviscid edge speed. The direct boundary-layer
march can then fail near the nose. The march holds the shape factor
constant after a failed station. This can put the first estimate of
transition far from its final position. A unique zero of the signed
speed does not exclude this failure.

Before the first march, the sequential and batch viscous solvers check
the coordinates once per sweep. They use a local least-squares polynomial
fit for surface smoothing (R. L. Campbell, [NASA TP-3260](https://ntrs.nasa.gov/citations/19930003133),
1992). They use $t=\sqrt{x/c}$ on each surface to remove the infinite
slope of a round nose (A. Heletkanycz, J. Coder and C. Thurman,
[Airfoil Parameterization using an Improved Class-Shape Transformation
and Chebyshev Polynomials](https://ntrs.nasa.gov/citations/20250003963),
2025, eq. 10). The two surfaces have separate fits. The test for an
outlier is the studentized deleted residual of the local least-squares
fit (D. A. Belsley, E. Kuh and R. E. Welsch, *Regression Diagnostics:
Identifying Influential Data and Sources of Collinearity*, Wiley, 1980,
chapter 2; R. D. Cook and S. Weisberg, *Residuals and Influence in
Regression*, Chapman and Hall, 1982). For a fit without the suspect
point, the test statistic is

$$
t_i = \frac{y_i - \hat y_{(i)}}{s_{(i)}\sqrt{1 + h_i}},
$$

where $\hat y_{(i)}$ is the prediction of the fit without point $i$,
$s_{(i)}$ is the residual standard deviation of that fit and $h_i$ is
the leverage of the point,
$h_i = x_i^T (X_{(i)}^T X_{(i)})^{-1} x_i$. With normal errors,
$t_i$ follows the Student t distribution with $n - p - 1$ degrees of
freedom. Here $n - 1 = 8$ points fit $p = 5$ coefficients, so the
statistic has three degrees of freedom. All other selection rules,
the significance level and the limits below are Ventorum screening
settings. They are not taken from a published method.

1. Use the chord from the leading edge to the trailing-edge midpoint.
   Require at least eight panels on each side. Skip a section with a
   stored reference to protect flap corners.
2. On a surface with strictly increasing $x/c$, compare each ordinate
   with linear interpolation in $t$ between its neighbours. In the front
   half of the section, look for an error above $10^{-4}$ chord in
   magnitude that changes sign at an adjacent station. A candidate peak
   is such a point where the error magnitude is a local maximum. One
   displaced point gives one peak. If a surface has more than two
   candidate peaks, the contour is broadly irregular. The local check
   leaves the coordinates unchanged.
3. Fit a polynomial of degree four to the other eight points of a
   nine-point window. Centre the window on the suspect node where
   possible. Predict its ordinate without that node.
   Also check for a point inserted on a straight panel in the first
   five percent of the chord. The shorter interval must occupy at most
   a quarter of the pair. Put the point midway in $t$ and use the fit
   for its ordinate. Require a fit residual below $10^{-4}$ chord and
   an abscissa change above $10^{-4}$ chord.
4. A spline through a kink can spread the error over several panels.
   For a sharp turn above 25 deg with a turn below -2 deg, fit $x/c$
   as a function of $y/c$ across the nose. Require eight stations on
   each side within the first five percent of the chord and a strictly
   decreasing ordinate through this region. Use stations five to eight
   on both sides to predict the central nine abscissas. Redistribute
   these points at equal arc lengths along the fit. Approximate the
   arc length with 100 segments at equal increments in $y/c$.
   For a sharp turn with an isolated reversal at station two, first
   fit $t$ as a function of $y/c$ without this station. Retain its
   ordinate if the new abscissa lies between the adjacent stations.
   For other reversals at station two or a first abscissa below five
   percent of the third, use stations three to six to predict the
   central five abscissas. Keep the original ordinates in this case.
5. Except for a split panel, require the predicted shift of the
   suspect coordinate to exceed $10^{-4}$ chord, and require
   $|t_i|$ to exceed the two-sided critical value of the Student t
   distribution at the significance level 0.01 (5.84 for three degrees
   of freedom). For the reversed station, compute $t_i$ in the
   coordinate $t$. For the fit across the nose, compute $t_i$ for each
   predicted abscissa and require that at least one exceeds the
   critical value, and use the largest abscissa shift before
   redistribution for the $10^{-4}$ limit. Limit the total
   displacement of each point to 0.0025 chord. Reject a correction if
   either polygon intersects itself.
6. Use the signed curvature of the circle through three points
   (see {doc}`airfoil_geometry`). Form second differences of this
   curvature at consecutive nodes. Compare the Euclidean norms of the
   differences that use a moved point. Require a reduction by more
   than half. This check protects smooth cambered sections where the
   stored nose point is offset from the vertical tangent.

The solver uses the same corrected section for the inviscid solution,
both boundary-layer starts, every Newton step and the reported loads.
It keeps the original chord, pivot, moment reference and transition
reference. The correction changes the modelled geometry. It can remove
an intentional local feature. Inspect the warning and the returned
coordinates before using the result. See
{doc}`/user/how_to_check_airfoil`. The separate inviscid solver and
the panel redistribution do not apply this correction. Set
`check_input=False` in `solve_viscous` or in a `ViscousCase` to solve
the section as given.

The check covers a narrow class of errors: one displaced point near
the nose, a local defect of the nose abscissas, or a point inserted on
a straight panel near the nose. Many other errors are not corrected,
for example an error larger than 0.0025 chord, an error at the third
station of some sections, or a displaced point on one side away from
the nose.

On a cambered section, the fit across the nose can also move correct
nose points. For NACA 2412 with 161 points and one nose ordinate
displaced by up to 0.002 chord, a test requires that the corrected nose
points stay within $1.5 \times 10^{-4}$ chord of the exact surface,
and that each correction at least halves the largest distance from the
exact surface.

If a warm start on a corrected section fails across more than 2 deg,
try equal angle steps in order before the usual step halving. Use the
number of steps needed to keep each step at or below 1 deg, up to the
eight subdivisions of the halving rule. Each step can use the remaining
levels of step halving. These solutions give intermediate estimates of
transition. The same angle budget includes these solves.
The tolerance and the convergence tests do not change.

## Solve mesh for sparse sections

Large intervals on either side of stagnation can put the first
boundary-layer stations at very different distances from it. The
velocity change in one interval can then span much of the acceleration
around the nose. At the other end, the lengths of the last two surface
panels also set the first wake interval. A denser mesh alone does not
ensure a good start or a converged transition position.

After the local check, `solve_viscous` checks sections with fewer than
120 panels and at least eight panels on each side. It skips a section
with a stored reference. At the input point farthest from the
trailing-edge midpoint, compare the two adjacent panel lengths.
Redistribute only if their ratio (longer over shorter) exceeds 1.5,
the adjacent length limit of the airfoil panel generator. This test
keeps balanced coarse noses and dense inputs on their given grids.
Reject redistribution if either polygon intersects itself or the
spline fit cannot locate a nose.

Use the cumulative length $s$ [m] of the input segments, from the
upper trailing edge to the lower trailing edge. Fit the two coordinates
as cubic splines of $s$ with not-a-knot end conditions (C. de Boor,
*A Practical Guide to Splines*, 1978, chapter IV). The splines pass
through the points. They can still overshoot between points.

J. A. Mackenzie, M. Nolan, C. F. Rowlatt and R. H. Insall
([2019, section 2](https://doi.org/10.1137/18M1211969)) derive a
node density proportional to the square root of the curvature
magnitude from the local error of a straight segment. They add a
floor to resolve flat regions. Here the spline parameter approximates
arc length. Sample $\sqrt{|\kappa|}$ on a uniform grid of 4096
intervals. Apply a Gaussian filter with standard deviation $0.004L$
to this density only, where $L$ [m] is the total input length.
Divide the filtered values by their mean to obtain $q(s)$ [-].
Use the dimensionless weight

$$
w(s) = 1 + a q(s) + \exp[-(\min(s,L-s)/(0.03L))^2].
$$

Start with 160 panels and $a=1$. Split the integral of $w$ at the
spline nose. Give each side a share of the panels in proportion to
its integral. On each side, use equal increments of the integral.
Keep the two trailing-edge points.

Check the magnitude of the turn between consecutive panels. The
target is at least eight intervals per half turn. If a turn exceeds
$\pi/8$ rad, sample the same spline once more with 200 panels and
$a=2$. This gives more stations to regions of high curvature. The
target is a refinement trigger. The final mesh can still have larger
turns. The screen, resolutions, filter and density weights are Ventorum
settings. The spline geometry determines which resolution to use.
The choice uses neither a flow solution nor the number of input
points after the screen.

Use this one mesh for the entire sweep. Keep the reference chord,
pivot, moment point and transition axis of the original input. In
ground effect, check both sets of points for contact. After all
restarts, interpolate each surface distribution linearly in $s$ at
the original stations of the locally checked section. The two ends
have distinct parameters even at a closed trailing edge. A missing
station leaves the adjacent interpolation intervals undefined.
Failed angles keep their NaNs. The loads, transition positions,
separation flags, wake and work counts are those of the solve.
`return_solve_mesh=True` omits the interpolation.
`check_input=False` bypasses both input checks.

### Uncertainty of the fixed internal mesh

The internal mesh has a fixed resolution. A review study refined this
mesh on the same spline on two public sparse sections, from fewer
panels than the default to several times the default count. On the
thinner section, the loads changed little with refinement. On the
section with a cusped trailing edge and high aft camber, lift and
pitching moment changed in one direction as the mesh became finer.
At the default resolution, the lift difference was larger than most
differences to an independent panel code. Convergence of a given angle
also changed with the panel count, on finer and on coarser meshes. The
default resolution is thus not mesh-converged, and the convergence of
an angle on it does not show that the angle converges on all meshes.

To show this uncertainty for each result, the solver solves the sweep
again on a second internal mesh. This mesh uses the same spline, the
same weight $w(s)$ and 1.6 times the selected panel count. It does not
change the reported loads or distributions. `details["internal_mesh"]`
gives both node counts and the differences of Cl, Cd and Cm (second
mesh minus solve mesh). The reason of each converged angle gives the
absolute differences. If the second mesh does not converge at an
angle, the reason says that the uncertainty is unknown. The second
sweep approximately doubles the cost of a sparse section. The
difference of two meshes is an estimate, not a bound: the study above
shows changes beyond the second mesh. Check important results with an
explicit `repanel()` at several panel counts and with
`return_solve_mesh=True`. `tests/test_panel2d_sparse_input.py` checks
the second mesh and the reported differences.

## Inviscid data of a case

For each angle (and height) the inviscid matrix is factorized once. The solver forms:

- the inviscid nodal $\gamma_{inv}$;
- the wake line: it starts at the trailing edge (the midpoint of a blunt edge) along the bisector of the two trailing-edge panels, then follows the inviscid streamline by Heun predictor-corrector steps along the unit velocity, with panel lengths that grow geometrically from the mean length of the two trailing-edge panels to the wake length (default one chord, 30 panels); in ground effect the velocity includes the mirror images, and a wake line that reaches the ground stops the case with a reason;
- the source sensitivities: $\partial\gamma/\partial\sigma$ at the nodes for every airfoil and wake source panel (one solve with many right-hand sides, the factorization reused), and the tangential velocity at the wake panel midpoints per unit source strength (vortex and source velocity influences, with images in ground effect).

## Stations and edge velocity

The stagnation point lies on the panel where the total $\gamma$ changes sign.
The stations on each side run from this point to the trailing edge. The wake
stations continue downstream. Near stagnation the edge speed approaches
zero. The logarithmic differences in the next interval can then become
ill-conditioned. The station rule below omits a node too close to stagnation
and sets its mass defect to zero.

Use $u_e=\pm\gamma$ at the airfoil nodes, with the sign of the side.
The first wake station uses the upper trailing-edge speed. The Kutta
condition makes both outgoing speeds equal. At a closed edge, keep one
stream-function equation at the join. Replace its duplicate by the
extrapolation of the mean outgoing speed (M. Drela, 1989 and
W. Oosthuizen, 2023, eq. 2.48). For unequal panels, Ventorum uses
the length ratios in [](panel2d.md). The two thickness sums at the
join then conserve the mass defect.

The standalone and coupled solvers use the same matrix. The free
stream and each body and wake source satisfy the same edge conditions
(K. J. Fidkowski, 2022, section III). To check the final coupled state,
use the final boundary-layer stations. Set the mass defect to zero
at each omitted station. Compute the body sources from the surface
mass defects. Use them in the standalone solve. Add the response
to the wake sources computed
from the wake mass defects. The magnitude of this sum must give the
coupled speed at each body node. At both ends it must also give the
speed at the first wake station. This check tests consistency. It
cannot distinguish two solutions of the same discrete equations.
See [Branch ambiguity at a closed sharp trailing edge](#branch-ambiguity-at-a-closed-sharp-trailing-edge)
for a comparison of two starts on the same mesh.

At an interior wake node $j$, interpolate the regular velocity between
the adjacent panel midpoints. The two distances are $L_{j-1}/2$ and
$L_j/2$ [m]. With midpoint speeds $q$ relative to the free stream,
the initial estimate is

```{math}
\bar q_j = \frac{L_j}{L_{j-1} + L_j}\,q_{j-1} + \frac{L_{j-1}}{L_{j-1} + L_j}\,q_j .
```

For a blunt edge set $u_{e,j}=\bar q_j$. For a sharp edge account
also for the velocity singularity at each source jump. K. J. Fidkowski
(2022, sections II and III) uses continuous half-panel sources to avoid
singular nodal velocities. Ventorum retains constant sources and uses
the following local integral of the source kernel of J. Katz and
A. Plotkin (2001, chapter 10).

In the local tangent approximation, let $s$ be distance [m] from the
node along the wake. The two adjacent logarithms have the common term
$-(\sigma_{j-1}-\sigma_j)\log(|s|/c)/(2\pi)$, with chord $c$ [m].
For either midpoint distance $a$ [m], the mean of $-\log(s/c)$ on
$(0,a)$ is $1-\log(a/c)$. Replace the midpoint sample of this term by
its mean on each half interval. Both samples need the same addition.
The weights sum to one, so

$$
u_{e,j}=\bar q_j+\frac{\sigma_{j-1}-\sigma_j}{2\pi}.
$$

This is a Ventorum approximation for a smooth wake line. The addition
vanishes for constant source strength.

The same logarithmic singularity occurs behind a blunt edge. The
discretizations still differ. The blunt edge uses midpoint interpolation.
The local mean is an approximation to the singular term. It is not a
condition on the total mass flux. Applying it at open edges gave mixed
changes in pressure recovery, separation and drag in comparisons with
data. For a sharp edge, apply it to the sensitivities before the Newton
solve, including the first interior node. The
initial wake direction, geometric spacing and edge speed at the join
stay the same. At the wake end use the last two midpoints and set
$u_e=(1+f)q_{last}-f q_{prev}$ with
$f=L_{last}/(L_{last}+L_{prev})$.

On an airfoil panel $\sigma L$ is the outgoing mass defect minus the
incoming mass defect. Both ends of the stagnation panel are exits.
On a wake panel $\sigma L=m_{down}-m_{up}$. The gap panel of a blunt
edge carries no viscous source. The edge velocity is

```{math}
u_e = u_{e,inv} + D\,m, \qquad D = P\,S\,B,
```

with $P$ the station-velocity map, $S$ the source sensitivities and $B$ the source matrix of the current structure.

## Variables and equations

Per station: $\theta$, the mass defect $m$ and $c$ ($N$ laminar, $\sqrt{C_\tau}$ turbulent and wake). At the first station of each side the second variable is $\delta^*$ instead of $m$ (there $u_e$ is small and $\delta^* = m/u_e$ would be ill-conditioned); $u_e$ then solves $(I - D\,\mathrm{diag}(\delta^*_S))\,u_e = u_{e,inv} + D\,m_N$. Equations per station:

- first station of each side: the stagnation-point similarity equations of [](ibl2d_march.md) with the velocity gradient $a = (u_{e,upper} + u_{e,lower})/\Delta s$ of the stagnation panel (when a node is dropped, $a = u_e/\xi$ of the first station), and $N = 0$;
- every other airfoil station: the three equations of the interval that ends at it (laminar, transition, post-transition or turbulent);
- first wake station: $\theta_w = \theta_u + \theta_l$, $\delta^*_w = \delta^*_u + \delta^*_l + h_{TE}$ ($h_{TE}$ the trailing-edge gap normal to the bisector; Drela 1989), and $C_{\tau,w}$ the $\theta$-weighted mean of the two sides (a side that is still laminar at the trailing edge enters with $0.7\,C_{\tau,EQ}$); the weighted mean is eq. (29) of Drela (1989);
- other wake stations: the wake interval equations (no skin friction, doubled dissipation).

The Jacobian is exact: forward-mode derivatives of the station equations with respect to $(\theta, \delta^*, c, u_e)$, then the chain rule through $\delta^* = m/u_e$ and $u_e(m)$. Only the second variable has dense columns.

## Station elimination

Above the low-Reynolds-number warning boundary, the compiled float64
CPU solver eliminates two increments per station
before the global solve (M. Drela 1989, section 3.3). Let $z$ contain
the increments of the second variable, including $\delta^*$ at the two
first stations. Let $y_g=(\Delta\theta_g,\Delta c_g)^T$. The three
linearized equations at station $g$ have the form

```{math}
A_g y_g + B_g z + \sum_{u \in U_g} C_{gu} y_u = -R_g .
```

Process each surface from stagnation to the trailing edge, then the wake.
The set $U_g$ includes the extra upstream station after transition and
both trailing edges at the wake start. Substitute the known relations
$y_u=b_u-F_u z$. Pivot on the two columns of $A_g$ in the three local
rows. The first two rows give $y_g=b_g-F_g z$. The third gives one row
of the dense system for $z$. A dropped node keeps its identity rows.
This procedure takes quadratic work before the dense factorization.
For $n$ stations the leading LU term falls from $2(3n)^3/3$ to $2n^3/3$.

Local pivoting cannot bound error growth along a side. Check the step
against every original equation. With $d=3n$, accept the linear solve
only when each absolute residual is at most
$8(d+1)\epsilon (|J|\,|\Delta x|+|R|)$ in that row. The scale includes
the terms of the dot product and the right side. The factor allows for
round-off in elimination and substitution. If the check fails, solve
once for the defect and check the corrected step (iterative refinement,
Golub and Van Loan 2013). A failed check or singular elimination sends
only that case to the original full LU. The damping step always uses the
original Jacobian on one BLAS thread. The work counter counts a Newton
direction once, including refinement and a possible full LU retry.
Each Levenberg-Marquardt trial adds one. To compare full and reduced
solves at the default tolerance, check the convergence flags first.
For joint successes, require absolute differences of at most $10^{-6}$
in each of $C_l$, $C_d$, $C_m$ and the two transition positions $x/c$.
This comparison tests agreement on the same sweep. Different start
paths can lead to different discrete solutions.

At and below the low-Reynolds-number warning boundary, the CPU solver
keeps the original full LU and the caller's torch thread count. A stalled
retry on a symmetric section at zero incidence can amplify a change of
pivot or summation order. Even a change of the LU thread count can move
the final lift by more than round-off. These sequences run outside the
tuned worker pool. The warning itself still applies strictly below the
boundary.

## Structure updates

All viscous entry points require an integer `n_wake` of at least two and a
positive, finite `wake_length`. The wake-end extrapolation needs two panels.
They refuse non-finite angles and heights before assembly. At a dropped
stagnation node, `theta`, `delta_star`, `H` and `Cf` are NaN: that node has no
solved boundary-layer station.

The stagnation point follows the zero of the total $\gamma$. The solver
interpolates this zero on the panel at each structure update. For a
fraction $w = \gamma_i/(\gamma_i-\gamma_{i+1})$ and a panel length $L$
[m], the distances to the two ends are $wL$ and $(1-w)L$ [m]. Divide
each distance by the length of the next interval on that side. Call the
smaller ratio $r$ and exclude the trailing-edge endpoints from this test.
The interpolation and the similarity limit $u_e \sim a \xi$ follow
Fidkowski (2022, section IV.C). Ventorum uses its own station rule.

Omit the node if $r$ is below `STAGNATION_DROP`. In a tie within
`STAGNATION_TIE` of the cutoff, omit it on either side. This small allowance
in the dimensionless distance keeps rounding at the nominal cutoff from
deciding the station set. During a Newton pass an omission on the same
panel is provisional. This prevents repeated changes while the zero
moves. Check the omission again before accepting a solution. A cold or
warm start keeps its station set. Only the comparison solve below sets
its station before its first iteration. A node can return on the same panel. The
solver transfers $\theta$, $\delta^*$ and $c$ at the common nodes.
A restored node starts with the thicknesses at the next station and
zero amplification. The solver updates the transition indices and the
mass defects. It builds the equations for the new station set before
the next Newton step. Convergence requires two unchanged structures.

The sources change when a node returns. Thus two solutions can each
pass the distance test at their own stagnation point. The solver
checks the final set with the total $\gamma$ used for the loads. If the
set fails the rule, the solver changes the set and continues at full
coupling. It checks the distance again on the resulting solution.
Within `STAGNATION_CHECK` of the cutoff it also solves the other set
with the remaining Newton iterations. The comparison fixes only the
node choice. It keeps the transition updates, precision, residual and
output tests. Both solves count against the same work budget.
If both sets pass the distance test, the solver omits the node to
avoid the smaller edge speed in the logarithmic differences. If the
comparison solve does not converge in the remaining iterations, a
solution whose own set passes the distance test stands, and the reason
states that the gap is unavailable. A solution whose set fails the
rule and has no valid replacement gives a failed result.

When the check changes the set, the next angle of a sweep starts from
the first-pass state. A start value need not pass the station rule,
because the solver checks every result. In the review grid a start from
the corrected state failed at four angles where the first-pass state
converged with a valid set.

The `reason` of a comparison identifies two admissible sets or a
constrained comparison. In the latter case only one set passes the
distance test for an accepted solution. The note gives the absolute differences in
$C_l$, $C_d$ and $C_m$ or states that the gap is unavailable.
Use the gap as an indicator of local discretization uncertainty.
Both solutions use the same mesh. A grid convergence index requires
a separate refinement study (Roache 1998). The comparison band limits
the search for a second station set. It cannot exclude other roots
of the nonlinear system.

### Transition intervals

Use the first interval where $N$ reaches $n_{crit}$ or a trip, whichever
comes first. When growth is inactive at the upstream station, test
whether it can start inside the interval. The interval search, Newton
residuals and reported position use the same downstream laminar
prediction from [](ibl2d_march.md). A turbulent endpoint can have a
shape factor below the onset threshold even when its laminar prediction
passes that threshold. Testing only the upstream growth rate can then
make the interval alternate at low $n_{crit}$.

The initial march uses the upstream estimate. A trial far from the
solution can put several stations above the critical amplification.
Do the onset search at full coupling when the previous residual falls
below the larger of `STRUCTURE_RESIDUAL` and the solve tolerance.
Start it earlier if the last four interval pairs alternate between two
values. If one step crosses both residual thresholds, check onset
before accepting convergence. Continue the search for the rest of
the solve. Neither interval is fixed by the history.
The choice of onset inside the interval belongs to the structure of
each side. Keep it fixed during the line search and rebuild the
equations if it changes.

When the point leaves its interval downstream, use the growth rate at
the last laminar station to estimate the new interval. If growth is
inactive there, advance one station. Recheck the interval at each Newton
iteration. The transition equations agree at a shared node ($w=1$ on
one interval and $w=0$ on the next). Retain the current interval while
$w \le 1+\epsilon_w$. Take an upstream interval only for
$w \le 1-\epsilon_w$, with $\epsilon_w=10^{-4}$ (`EPS_W`).
Convergence requires an unchanged structure. If the unclipped fraction
of a converged row is outside $[-\epsilon_w,1+\epsilon_w]$, the solver
adds a transition rule note to the reason and issues a warning.

### Panel spacing at transition

A converged Newton solution can still have too few stations to resolve
a laminar separation bubble. A large drop in shape factor or a rapid
change in edge speed can then affect drag. Mark Drela and Harold Youngren
give two spacing checks in the [XFOIL 6.9 User Primer](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt)
under *Numerical accuracy*, *Panel density requirements*. For incompressible
flow the kinematic shape factor $H_k$ equals $H$. For two successive
stations in the direction of flow, the guidance is

$$
H_i-H_{i+1} \leq 1, \qquad
\left| (U_e/V_\infty)_{i+1} - (U_e/V_\infty)_i \right| \leq 0.05.
$$

Ventorum starts with the interval that contains transition. A coarse
mesh can place most of the change in this interval. It checks each
surface separately up to the trailing edge, even if no station has
negative skin friction. A short bubble can lie between stations.
The check uses the final boundary-layer stations on the solve mesh.
It excludes the wake, any omitted stagnation node and sides that stay
laminar. It applies to free and forced transition.

Each converged result gives the largest $H$ drop and the largest
$U_e/V_\infty$ change of each side in the fields `transition_H_drop`
and `transition_ue_change` (NaN for a side that stays laminar and for an
angle that did not converge). If either limit is exceeded at one or more
angles, one `TransitionResolutionWarning` per call (per sequence in the
batch solver) lists these angles. For each side and check, it gives the
largest value above the limit, its angle and its $x/c$ interval. This
category, exported by `ventorum.panel2d`, lets callers collect spacing
notes separately from convergence warnings and floating-point errors.
The check leaves the solution and its convergence status unchanged.
On the default mesh, many angles of a typical polar exceed the guidance.
Increase the panel count or place more nodes around the reported
intervals. Compare $C_d$, $C_l$ and both transition positions on
successive meshes. A transition point can move when the mesh changes.
In the tests of this check, a finer mesh of a NACA 0015 section cleared
the warning at two angles, and $C_d$ changed less between the two finer
meshes than between the two coarser meshes at one of them. These tests
do not show that refinement clears the warning for all sections.
Passing both checks alone does not establish mesh convergence.

## Newton step control

These rules change the path, not the converged solution:

- step limit: $\theta$, $m$ (or $\delta^*$) and $\sqrt{C_\tau}$ fall by at most 50 % and rise by at most 200 %, $H - 1$ falls by at most 50 %, $u_e$ stays positive;
- backtracking line search on the 2-norm of the residual (Armijo coefficient 1e-4);
- when the accepted step factor is below 1e-2 (near-singular Jacobian, for example at laminar separation), a Levenberg-Marquardt step with adaptive damping is taken instead (Levenberg 1944; Marquardt 1963): the damping $\mu$ of $(J^TJ + \mu\,\mathrm{diag}(J^TJ))\,\Delta x = -J^TR$ starts at its last value and grows by a factor 10 until the 2-norm of the residual falls, with at most 12 values of $\mu$ (one linear solve each); after a fallback step of the same Newton solve found no decrease, with at most `lm_trials` values (default 2, see the early stops below);
- a singular Newton matrix (its linear solve fails) gives no Newton step: the Levenberg-Marquardt step is tried instead, as after a failed line search;
- a cold start tries three first estimates in turn until one converges: (1) direct marches on the inviscid edge velocity ($H$ held past a separation point), with the coupling term scaled by $\omega = 1/64$; $\omega$ is doubled when the residual is below 0.1, or when the residual has not halved in 4 iterations (at small $\omega$ the problem is nearly the direct problem, which has no solution past a separation point); a negative edge velocity at the first station moves the stagnation point first; (2) up to `QS_SWEEPS` (6) sweeps of quasi-simultaneous marches, in which each station follows the local interaction law $u_e = u_{e,inv} + D\,m$ with the mass defects of the other stations held (Veldman 2009), with $\omega = 1$; the local law removes the singularity of the direct march at separation, which helps flapped sections; (3) the direct marches with $\omega = 1$. The sweeps of (2) are under-relaxed: from the third sweep on, the mass defects of the interaction law are $m_{k-1} + \beta\,(m_k - m_{k-1})$ with $\beta$ = `QS_RELAX` = 0.5, and the start is the sweep whose state has the smallest largest absolute residual at $\omega = 1$ (`start_residual`; a state with a non-finite residual gets one update of the stagnation point first, as at the start of the Newton solve). Reason: on flapped sections the plain sweeps oscillate with period two (the trailing-edge $u_e$ alternates between high and low values), the sign of a sweep map $g$ with a derivative near $-1$; the relaxed map has the derivative $1 - \beta(1 - g')$, which is zero for $g' = -1$ at $\beta = 0.5$ and below 1 in magnitude for every $g'$ in $(-3, 1)$. With $\beta = 0.5$ each sweep moves the mass defects by half of the plain update, so six sweeps move them by the same total amount as the three plain sweeps of before. Each sweep costs one march and one residual evaluation, much less than one Newton iteration. The plain sweeps kept the last sweep, also when it was the worst one (NACA 2412 with a 10 deg flap: $u_e < 0$ at the trailing edge after the third sweep);
- wake-weight continuation: when the attempts at an angle do not converge, the angle is solved again (the same attempts) with the plain mean of the two midpoint velocities at the first interior wake station, and that solution starts one more Newton solve with the length weights at $\omega = 1$. The result is always a solution with the length weights, and the reason of the angle names the continuation. The interior wake stations of the solver use the length weights; with them some flapped sections no longer converged from the start strategies, while the mean weight at the first interior station (only there) gave the convergence of the former plain mean. The continuation is a path step only: the final solve has the equations of the length weights. The quasi-simultaneous first estimate of the solves with the mean weight has the three plain sweeps of the former first estimate (`QS_PLAIN_SWEEPS`, no relaxation, the best of the three sweeps), not the relaxed sweeps. Reason (robustness set: NACA 2412 with 5, 10 and 15 deg flaps, NACA 4415 and the default 5 deg flap, each with the wake length 0.98, 1 and 1.02 and with 28, 30 and 32 wake panels, 25 runs): with the relaxed sweeps also in the mean-weight solves, 20 of 25 runs converged, and the 15 deg flap failed in all 5 variants, because the relaxed sweeps gave no usable start at its zero-lift angle (largest residuals of the sweeps inf, 27.4, 204 against inf, 27.4, 5.93 for the plain sweeps); with the plain sweeps in the mean-weight solves, all 25 runs converged (the 15 deg flap through the continuation, with 205 to 240 Newton iterations: near the work budget of 250 of one angle). The relaxed sweeps stay in the solves with the length weights: without them (the best of three plain sweeps everywhere, with the continuation) 23 of 25 runs converged, and in a sample of 360 angles the relaxed sweeps alone gave 131 converged angles against 96. Its solves count in the work and the budgets of the angle;
- alpha sweeps start each angle from the converged state of the previous angle; when that fails the angle step is halved up to three times; a cold start is made at the inviscid zero-lift angle and continued to the angle in steps of at most 2 deg. Before that continuation path, one Newton solve at the angle itself starts from the quasi-simultaneous first estimate (relaxed sweeps) at $\omega = 1$, without the retry after a residual-window stop (the angle probe); when it converges, the path is not used. Reason: with the relaxed sweeps the cold start at the zero-lift angle converges more often, a late continuation step can then stop, and the cold start at the angle converges after the failed path. On the ground grid of NACA 4412 (161 nodes, 4 deg, Re 1e6, h/c 0.3 to 3.0) this cost 115 to 360 Newton iterations per height (six heights above the work budget of 250); with the probe it costs 10 to 15. The probe gives another converged solution of the same equations where the path converged before ($|\Delta C_l|$ up to 7e-6 on that grid, and up to 1.4e-5 at 2 deg in a ground sample). The difference stays when both are solved to the tolerance 1e-10, so the two are neighbouring discrete solutions, not a tolerance effect; the upper transition point of the two differs by about 5e-6 chords. Measured on the robustness set (25 of 25 runs converge, 46 % of the Newton iterations) and on the stop-rule sample (the same 141 of 360 angles converge, $|\Delta C_l|$ at most 1.6e-7; 17 % fewer Newton iterations on the converged angles, 7 % more in total because a failed probe adds to a failed angle). In a ground sample of 152 angles (NACA 0012, 2412, 4412, 4415; h/c 0.3 to 3.0; single angles and sweeps; a 10 deg flap) 143 angles converge with and without the probe, with 52 % of the Newton iterations; one angle changes in each direction (NACA 4412, h/c 0.3, sweep, 2 deg: lost, because the warm start from the probe solution at 0 deg fails; NACA 2412 with the 10 deg flap, h/c 0.5, -2 deg: gained). The solves with the mean wake weights of the wake-weight continuation have no probe. When no sweep of the probe's first estimate has a finite residual, the probe runs up to `QS_EXTRA_SWEEPS` (6) more sweeps of the same sequence (`initial_state`); the other first estimates (cold start, restart) do not extend, because they have other attempts as fallback, and an extra sweep there changed the work counters of a case that converges (closed NACA 4412, 4 deg, parity test).

## Newton convergence

At full coupling ($\omega=1$), require two consecutive evaluations with
no change of structure. At the second evaluation, the largest absolute
residual must be below `tol` (default $10^{-6}$). The residuals use
logarithmic differences and ratios, except for the absolute residual
of the amplification equation in $N$.

A small residual can occur while the loads still change near stall.
Bavitz (1975, pp. 10-11) checked the change in lift between successive
viscous-inviscid iterations. The NPARC Alliance recommends monitoring
the quantities of interest because they can converge at different rates.
For the simultaneous Newton method of Drela and Giles (1987), Ventorum
uses the following additional test. Let
$q=(C_l,C_d,C_m,(x/c)_{tr,u},(x/c)_{tr,l})$. For the accepted step from
iterate $k-1$ to $k$, require finite outputs and

```{math}
s_k \max_j |q_{j,k} - q_{j,k-1}| < \mathtt{tol}.
```

The step scale $s_k$ is 1 for a full Newton step and $1/\lambda$ for a
Newton step damped by the factor $\lambda$. For a Levenberg-Marquardt
step, $s_k = \max(1, \|\Delta x_N\| / \|\Delta x\|)$, with the Newton
correction $\Delta x_N$ and the applied step $\Delta x$. The scale
extrapolates the change of a short step linearly to the full Newton
correction.

All five quantities are dimensionless. The absolute limit also applies
at zero lift and zero moment. Ventorum uses the requested tolerance
for both tests, with a floor in float32 (see the early stops below). The output test uses the same pressure integration,
wake drag and transition interpolation as the result. The solver checks
these values only after the residual and structure tests pass. A failed
step cannot confirm convergence. A damped or Levenberg-Marquardt step
moves the outputs by only a part of the correction, so its change is
scaled as above. A full Newton step alone would not do: in float32 on
a GPU, steps near the round-off level are often damped, and five of 18
cases of `test_batch_cuda` then did not converge. A small scaled change
measures the stability of the last step. It does not prove uniqueness or bound the error in
the physical model.

If no attempt meets the tests, the solver returns `converged=False`,
the reached residual, the work counters and a reason. It issues a warning.
The loads, transition positions and node and wake distributions are NaN.
The same rules apply to batches. A singular system gives a failure reason.

## Early stops (fail fast)

Without early stops, an angle that cannot converge runs every attempt of the chain above to `max_iter`: the warm start, the halved angle steps, the cold start at the zero-lift angle with its three first estimates, the continuation and the cold start at the angle. That is dozens of full Newton solves, many times the work of a converged angle. The rules below are method choices of Ventorum-2D. They change the work of a failed angle. They do not cut a solve that converges in the test sample: a converged angle is the end of a chain of converged Newton solves, and the rules only stop failed solves earlier, skip attempts that did not rescue an angle in the test sample, or reuse a result that is the same for every angle. But a rule can stop one start path of an angle that also converges on another path; then the angle converges on the other path, and the result is another converged solution of the same equations, equal to the Newton tolerance but not to the bit (NACA 4415, 120 panels, Re 1e6, alpha 0: the zero-lift start stops by stagnation with the rules, the cold start at the angle converges; $C_l$ differs by 3.0e-7 from the solve without the rules).

Rules of one Newton solve (`vii.newton_solve`):

- stagnation window: the solve stops when its smallest residual has not fallen by the factor `stall_factor` (default 0.5) in the last `stall_window` iterations (default 12). The window starts again when $\omega$ changes. At $\omega = 1$ it also starts again when the structure changes (stagnation panel or transition interval), because the residuals of two structures belong to two different discrete problems. Below $\omega = 1$ a structure change does not restart the window: there the transition intervals can alternate without end;
- stagnation (fixed point): at $\omega = 1$ the solve stops when the line search and the Levenberg-Marquardt fallback both fail twice in a row on the same state and structure. The next iterations would repeat the last one exactly, so this stop does not change the final iterate;
- floor: both stagnation stops apply only while the smallest residual is above 1000 times `tol` (constant `STALL_FLOOR`). Near the tolerance the residual can stall at the round-off level of the arithmetic (float32 on a GPU) for some iterations and still reach the tolerance; the failed solves of the test sample stall far above this level;
- float32 tolerance floor (owner's rule of 2026-10-10: a method must not force the CPU or float64 for precision): in float32 the tolerance of the stop tests is at least `FLOAT32_TOL_FLOOR` (`tol_eff = max(tol, floor)`, constant in `vii`). The residual of a float32 coupled state cannot fall below its round-off floor, so a smaller requested tolerance would make convergence depend on the host arithmetic. On the emulated CPU host the stalls of the 34-angle float32 test workload run from 5.9e-7 to 5.4e-6: 29 cases stop below 1e-3, and 23 of those 29 stalls are below the floor while 6 are above it (up to 5.4e-6). The floor therefore covers most, not all, of the measured stalls: it lets a solve stop at the accuracy of the arithmetic instead of iterating on round-off. The result reason names the floor when it applies. Float64 keeps the requested tolerance. At a closed sharp trailing edge the floor does not remove the branch ambiguity of float32: a sweep can follow the other solution and lose its two-solution flag. The solver does not force float64; use float64 (the precision of the V1 polars) for such polars;
- divergence: at $\omega = 1$ the solve stops when the residual is more than `divergence_factor` (default 1e4) times its smallest earlier value at $\omega = 1$; a non-finite residual stops the solve as before;
- Levenberg-Marquardt trials: after a fallback step of a Newton solve found no decrease of the residual while the residual was above the floor of the stagnation stops, the later fallback steps of that solve try at most `lm_trials` values of the damping (default 2; one linear solve each) instead of 12. In the test sample no Newton solve that converged in float64 had a failed fallback step, so the rule changes only failed solves. Near the tolerance a float32 solve can have failed fallback steps at the round-off level and still converge; below the floor a failed step therefore does not set the cap;
- singular: at $\omega = 1$, when the Newton matrix is singular and the Levenberg-Marquardt fallback fails, the solve stops at once with the status "singular" (the next iterations would repeat the last one exactly); below $\omega = 1$ this is a failed step. This stop does not depend on `stall_window`. A singular linear system at another place of the Newton solve (edge velocities, structure update) stops the unfinished cases of the solve with the status "singular", and one in the start values of an angle ends the chain of attempts of that angle; a first estimate of a cold start whose marches meet a singular system is skipped.

Rules of the chain of attempts of one angle (`viscous.py`):

- work budgets: the attempts at the angle itself (the warm start, the halved angle steps from a converged neighbour, the solve at the angle in the last continuation step and the cold start at the angle) use at most `work_budget` Newton iterations (default 250, `WORK_BUDGET`). The continuation path from the zero-lift angle has its own budgets: the cold start at the zero-lift angle at most `COLD_START_BUDGET` (200) and each continuation step, with its halved steps, at most `STEP_BUDGET` (300); `StopRules` holds them as `cold_start_budget` and `step_budget`. Each Newton solve gets the iterations that are left in its budget as its limit. When the budget of the angle is used up, the chain ends. When the budget of a stage of the path is used up, the path ends, the reason of a failed angle names the stage (for example "continuation path: continuation step 3 of 5, from -0.99 deg to 0.67 deg stopped: continuation-step budget of 300 Newton iterations used up"), and the cold start at the angle follows. A stage of the path that does not converge is named in the same way. Because each step has its own budget, the whole path is also capped at `PATH_STEP_ITERATIONS` (25) Newton iterations per step plus `PATH_ITERATIONS_BASE` (250) (`_cold_path`): a far angle could otherwise spend a new step budget on every step. The cap counts every stage solve of the angle, not one path: the cold start at the zero-lift angle, the steps, the sharp-edge retry and both wake-weight paths add to the same counter, which is not reset between them, so a heavy first path leaves less cap for the second (mean-weight) path. The cap is a code setting, far above the converging paths of the free-air sample. The work counters of the result include the work of the path;
- cold start: when the attempt from the quasi-simultaneous marches stops by stagnation, divergence or a non-finite residual with a residual above `COLD_SKIP_RESIDUAL` (1e-2), the third first estimate (direct marches with $\omega = 1$) is not tried. A failure of the first estimate does not end the cold start, because the quasi-simultaneous marches often rescue it;
- halved angle steps: when the solve at an intermediate angle stops by stagnation, that step is not halved again and the halving at that level ends. The second half-step (from the intermediate angle to the angle) is always halved again;
- The sweep keeps the inviscid zero-lift angle and one cold start there
  for each wake map. The cold-start limit is the same for every target.
- These limits apply at all distances from the zero-lift angle. The probe
  and the attempts at the target share the angle budget across both wake
  maps. The intermediate steps use their own budgets. The total work can
  therefore exceed `work_budget`. Even when the number of steps exceeds
  the remaining angle budget, the last solve can still converge within
  that budget. If the probe uses the full angle budget, the solver skips
  the path because it cannot run the last solve.
- At the same target angle the attempts share one coupling system.
  Each wake map has its own interpolation matrix. Direct starts use copies
  of the same march. The cold attempt reuses a failed probe only if
  it has enough iterations to reach the same stop and the residual
  window did not cause the stop. Otherwise it starts again from the
  saved estimate to keep the retry history. A reused solve reserves
  its former allowance, also in the total budget for flap deflection.
  The counters include only the work performed.

The reason for a failed angle names each early stop. Set `stall_window=0`
to disable the stagnation stops and the early end of the cold start.
Set `divergence_factor=0` to disable the divergence stop. Set `work_budget=0`
to disable the budgets. With these settings and `lm_trials=12`, all
fallback steps can try the full set of damping values. The reuse of
the zero-lift cold start and of a failed probe changes only the work
counters. The output convergence test still applies. A singular system
still gives a failure reason.

The result gives three work counters per angle. The `newton_iterations`
counter includes the Newton iterations of failed attempts. The
`linear_solves` counter includes each Newton direction and each damping
trial. The `newton_solves` counter gives the number of attempts, including
each solve with the other station set.
These counts are independent of the machine load.

How the defaults were chosen: a sample of NACA 0012, 2412 and 4415 sections, 120 and 160 panels, plain flaps of 0 to 20 deg at x/c 0.75, Reynolds numbers 1e6 and 3e6 and sweeps of alpha from -2 to 8 deg was solved with and without the rules. The window is the smallest one, plus a margin of two iterations, with which every converged Newton solve of the sample still converges; shorter windows stopped slow but sure solves (long plateaus of the residual during the coupling continuation, or a slow decrease at $\omega = 1$). The budget of the angle is above the work of the costliest converged angle of the sample, with a margin. The budgets of the continuation path come from a second sample (NACA 4412 at Re 1e6 and 4 deg, 161 to 401 generated points, free air and h/c 2). There the cold start at the zero-lift angle and the continuation steps did most of the work of an angle, and whole angles needed more than 250 Newton iterations; with one budget of 250 for the whole angle, they stopped before they converged. The cold-start budget is above the largest work of a cold start at the default stage limit (three first estimates of at most 50 iterations); the step budget is the costliest step of the sample with a margin, and above the former budget of the whole angle, so the new budgets do not cut an angle that converged before. The quasi-simultaneous first estimate rescued many failed direct first estimates; the third first estimate rescued none. The halving after a failed second half-step rescued angles down to the last halving; the halving after a stagnation at an intermediate angle rescued none. The cap of the Levenberg-Marquardt trials was chosen on the same sample, from the deterministic work counters (not the run time): with the cap, every angle that converged with the former 12 trials still converges with the same $C_l$, $C_d$ and $C_m$ (to 1e-10), and the failed angles need fewer linear solves. A cap on every fallback step did not meet this rule: a fallback step of a converging solve can need many damping values before the residual falls.

## Loads

- Reference geometry: the chord line from the leading edge to the trailing-edge midpoint, and the reference chord, as in the inviscid solver ([](panel2d.md)). The section can be an array or an `AirfoilShape`; a flapped shape (`AirfoilShape.with_flap`) holds the reference geometry of the section before the deflection, as in thin-airfoil theory (Glauert 1927). For an array, the reference geometry is the one of the section as given: the leading edge is the point farthest from the trailing-edge midpoint (the definition of `ventorum.airfoil`). A plain flap moves the trailing edge, so a deflected section given as an array is shorter and its chord line is tilted.
- Reference chord $c$ (argument `chord_ref`): the explicit value, else the reference chord of the reference geometry. The polar source and the agent tool pass the flapped shape, so a flapped section uses the chord of the undeflected section. All coefficients, the Reynolds number, the $x/c$ of transition and the wake length use $c$. The $x/c$ of a point $p$ (the forced transition `xtr` and the reported transition positions) is its projection on the chord line of the reference geometry, $x/c = (p - p_{LE})\cdot\hat e/c$, with $\hat e$ the unit vector from the leading edge $p_{LE}$ to the trailing-edge midpoint; it is the same for a rotated section. The divisor is the reference chord $c$, not $|p_{TE} - p_{LE}|$: the two are equal for the default reference chord, and with an explicit `chord_ref` the trailing-edge midpoint is at $x/c = |p_{TE} - p_{LE}|/c$. A flapped `AirfoilShape` uses the stored leading and trailing edges of the undeflected section; a deflected section given as an array uses its own leading edge and trailing-edge midpoint, so the same `xtr` can give another transition point for the two inputs.
- Moment reference point (argument `moment_ref`, a point $(x, y)$ in the body frame): the explicit value, else the quarter-chord point on the chord line of the reference geometry, $x_{LE} + (x_{TE} - x_{LE})/4$. For a section with the leading edge at the origin and the trailing-edge midpoint at $(1, 0)$ it is $(0.25, 0)$, the former default; before, the point was $(x_{min} + c/4,\ 0)$ for every section. The same quarter-chord point is the default pivot in ground effect; an explicit `moment_ref` does not move the pivot. The moment point changes only $C_m$, not the solution.
- In free air and in ground effect, $C_l = C_{l,pressure}$ (see [](panel2d.md)). $C_{l,circulation}$ keeps $2\Gamma/c$ from the total circulation, including the gap-panel vortex, in both cases. $C_{l,pressure}$ and $C_m$ come from the surface pressure on the wall panels. $C_m$ is about the moment reference point, pressure only. The moment transfer between two points is the one of [](panel2d.md) with $C_{l,pressure}$ and $C_{d,pressure}$.
- The wake gives $C_{d,w} = 2\,\theta_{end}\,u_{e,end}^{(H_{end} + 5)/2}/c$ (H. B. Squire and A. D. Young, 1938). By default $C_d=C_{d,w}$. With the option `base_drag=True`, $C_d=C_{d,w}+\Delta C_{d,b}$ (see below).
- $C_{d,friction}$: $\int C_f u_e^2\,(\hat t_{flow}\cdot\hat e_D)\,ds/c$ over both sides, from the stagnation point.
- The pressure drag $C_{d,pressure}$ is the wall pressure integral (exact for linear $\gamma$ on each panel). With `base_drag=True` it also includes $\Delta C_{d,b}$.

### Base drag (option, off by default)

The wake start includes the gap in the displacement thickness. A region
of fluid at rest adds no momentum thickness. The coupled solution thus
does not contain the pressure loss on the base of a blunt edge. The
option `base_drag=True` of `solve_viscous`, `solve_viscous_flapped`,
`ViscousCase` and the polar source adds it as a separate contribution.
It uses the two-dimensional correlation of
S. F. Hoerner (1965, chapter III) in the form that F. Grasso
([2014, eq. 1](https://publications.tno.nl/publication/34631541/9j3t4X/m14002.pdf#page=4))
applies to an uncorrected airfoil polar. With the gap $h_{TE}$ [m]
normal to the trailing-edge bisector and the reference chord $c$ [m],

$$
h=h_{TE}/c,\qquad \Delta C_{d,b}=0.135\,h^{4/3}/C_{d,w}^{1/3}.
$$

The equivalent base suction is $\Delta C_{d,b}/h$ for $h>0$.
The gap sheets in the inviscid solution do not give this pressure.
Add the loss once to each drag estimate. Do not also add it to the
wake momentum thickness. A sharp edge has zero loss.

The polar correction supplies only drag. Keep the moment at the quarter
chord of the solved contour. For any other moment point, apply the
pressure force transfer of [](panel2d.md) with the full pressure drag.
This includes a reference point on the original section before flap
deflection. The correction does not change the wall pressure distribution.

Validity range. Hoerner's correlation is for a fully separated
turbulent base wake. A gap that is smaller than the boundary-layer
thickness at the trailing edge, or unequal flow on the two sides, can
suppress vortex shedding. The correlation then gives too much drag.
The default open NACA sections of `ventorum.airfoil` have such a thin
gap. The option does not resolve the separated flow behind a flat base.

Why the option is off by default. On the sections and conditions that
were studied (open NACA 4-digit and 5-digit sections against XFOIL 6.99,
and NACA 0012 against the wind-tunnel drag of Ladson with fixed
transition), the term made the agreement of the drag worse. Only the
free-transition set of Ladson moved closer. The rule of the solver is
that a model change stays in the default only when it does not make the
agreement with data worse. Use the option for sections with a thick,
truly blunt trailing edge, where the base wake is fully separated.

The airfoil polar tool takes the default chord and moment point from the
normalized section before repaneling. It keeps the wake one section chord
long and uses section chord fractions for the transition inputs and outputs.
The solver input `wake_length` is a multiple of the reference chord.
The warning limit below uses the physical wake length divided by the
distance from the leading edge to the trailing-edge midpoint of the
undeflected section.

Compare $C_{d,friction} + C_{d,pressure}$ with $C_d$. With
`base_drag=True` both estimates include the same base term. Their difference checks the wall loads
against the wake momentum deficit. The wall estimate tends to fall
below the wake estimate as lift increases. Mesh refinement alone does
not remove the difference.

### Limits in separated flow

The equal-speed Kutta condition assumes a thin wake. R. E. Melnik
([1979, eqs. 6 to 9](https://ntrs.nasa.gov/api/citations/19790011874/downloads/19790011874.pdf#page=4))
relates a velocity jump to wake curvature and the sum of displacement
and momentum thicknesses. The outer relation can be singular at the
trailing edge. A jump based on the first resolved turn of the wake
can improve lift on a symmetric section but increase the pressure
error on a cambered section. The solver retains equal edge speeds.

Displacing the wall and prescribing transpiration are two ways to
represent a mass deficit (M. Drela, *Flight Vehicle Aerodynamics*,
2014, section 3.3). Moving the pressure integral onto a displaced
contour while retaining the wall pressures can increase the drag
error. Use the physical wall panels for the integral. The check above
remains important at high lift.

For measurements of pressure recovery and reversal, distinguish
A. J. Wadcock's [flying hot-wire study](https://ntrs.nasa.gov/citations/19790012839)
from his [laser and pitot measurements](https://ntrs.nasa.gov/citations/19880003089).
The incidence, trips and Reynolds numbers differ. For NACA 0012,
C. L. Ladson's [NASA TM-4074](https://ntrs.nasa.gov/citations/19880019495)
gives pressure lift and total drag from a wake survey. Account for
tunnel corrections, Mach number and the type of transition strip.
The forced transition input does not model the drag of a grit strip.

Wake length: the Squire-Young drag changes very little with the wake length. For NACA 4412 at Re 1e6 and 4 deg it changes by less than 0.1 % from a wake of 0.5 c to 1.5 c (`tests/test_panel2d_viscous_wake.py`). A much longer wake does not converge. The wake equations have no skin friction and an outer dissipation $2\,C_\tau(1 - U_s)$ that stays positive as $H$ approaches 1, and the lag equation relaxes $C_\tau$ more and more slowly because the layer thickness $\delta$ grows as $1/(H - 1)$. The wake shape factor thus reaches 1 at a finite distance behind the trailing edge, and past that point the station equations have no solution with $H > 1$. A finer wake mesh does not change this. Measured at Re 1e6 with the default settings (NACA 0012 and 4412 at 0, 4 and 8 deg, wakes up to 3 c), the distance where $H$ reaches 1 is about 1.8 c for NACA 4412 and 2.1 c for NACA 0012 at 4 deg, 2.3 to 2.7 c at 0 deg, and more than 3 c at 8 deg; a wake that goes past this distance does not converge (`test_wake_shape_factor_reaches_one_behind_the_limit` pins the 4 deg values). Use a wake of at most 1.5 c, which is below all these distances; the default wake of 1 c ends at $H \approx 1.03$ at 4 deg. A requested wake longer than 1.5 c (`WAKE_LENGTH_LIMIT`) is not refused: `solve_viscous`, `solve_viscous_flapped` and `solve_viscous_batch` give a `UserWarning`, and the reason of each angle gets a note with the limit and its cause.

### Checks before use of section loads

Read `converged` and `reason` for each angle. A failed row keeps its
place and its reason. Its loads are NaN and `load_suitability` is
empty. A converged row can still have extensive separation or a large
displacement thickness. The following checks describe that solution.
They do not remove polar points or change the convergence test.

For a single angle, read `result.load_suitability["upper"]` and
`result.load_suitability["lower"]`. For a sweep, select the angle
index first, as in `result.load_suitability[i]["upper"]`. For a batch,
select the case first. The arrays follow the flow on the final solve
mesh, before any interpolation back to the input points. They omit
the dropped stagnation node.

- `closed_recovery` means that a station with $C_f<0$ has a later
  station with $C_f>0$. A large $H$ can occur in a closed separation
  bubble. There is no hard limit on $H$.
- `open_tail` means that at least one station with $C_f<0$ has no
  later station with $C_f>0$. Both flags can be true on one side.
  `tail_start` gives $x/c$ at the first such station.
  `tail_length_over_c` gives the surface distance from there to the
  trailing edge divided by the reference chord. A single reversed
  station at the edge gives zero length. With no open tail the start
  is NaN and the length is zero. These are station estimates.
- Inspect `delta_star_over_c` against `x_over_c`. The maximum and
  trailing-edge values are `max_delta_star_over_c` and
  `te_delta_star_over_c`. A large displacement relative to the chord
  calls the thin boundary-layer assumption into question.
- `Re_theta` gives $R=(u_e/U_\infty)\theta Re/c$ at each station.
  The mask `turbulent` selects the stations that use the turbulent
  closure. `min_turbulent_Re_theta` gives their minimum. At onset,
  `onset_Re_theta` uses the product of the separately interpolated
  speed and momentum thickness at the clipped transition fraction.
  Both scalars are NaN on a laminar side. Check the low-$R$ branch of
  (C4) in [](ibl2d_closure.md). The row also gives `wake_Re_theta`.

Check the dependence of $C_l$, $C_d$ and $C_m$ on the numerical path.
The following entries belong to `load_suitability` for the whole angle.
An empty comparison gives no evidence of independence.

- `warm_from_deg` gives the source angle of a warm start in the sweep
  [deg], or NaN. `history` gives `dCl`, `dCd` and `dCm` for the last
  converged near-wake restart minus the first converged solution.
  Check `reason` to see which solution the solver kept.
- `station_gap` gives the absolute differences in `Cl`, `Cd` and `Cm`
  for two converged stagnation station sets on one mesh.
- `mesh` gives the internal mesh check for sparse input. Check
  `check_converged` before you use its differences (finer minus solve).
  Also check `edge_retry` and the transition resolution fields of the
  result. Repeat the calculation with another start or a finer mesh
  if the loads are sensitive or the comparisons are missing.

## Local refinement at a sharp trailing edge

The common edge speed depends on the last two panels of each
surface (see [](panel2d.md)). The kinetic energy equation of
M. Drela and M. B. Giles (1987) couples the speed change over each
panel to the change in energy shape factor. A coarse end panel can
make this balance sensitive to the station spacing. Transition near
the edge can also move back and forth across a station. Halving the
angle step leaves these intervals unchanged.

Ventorum permits one local refinement in the free-air angle probe
with input checks on. The probe must reach its iteration limit at
full coupling. The largest residual must be in the energy equation
at one of the three nodes of the edge extrapolation on one surface.
It must be at least the solve tolerance and at most
`COLD_SKIP_RESIDUAL`. The transition intervals must alternate or
the running minimum must fail the usual decrease over the stagnation
window. This last check also detects a stall below the early-stop
floor.

If both end stations on that surface are turbulent, bisect its last
panel. The midpoint stays on the straight panel. Interpolate the
three station variables there. Rebuild the influence matrices and
the wake on this polygon. Interpolate the wake start values by
distance from the edge. Solve again at the same angle. This solve has
its own allowance of one angle work budget. It does not use the
budget of the angle, and the work fields of the result include its
iterations. Keep the same stream-function equation, Kutta condition,
wake source check, station checks and convergence limits. A failed
retry or a near-wake sawtooth leaves the ordinary continuation path
available within the rest of the angle budget.

Only the angle probe with the length weights of the wake map can
start the retry. The wake-weight continuation cannot start it,
because its solution must be on the input mesh. In a sweep, the probe
runs after the warm path and gets only the rest of the angle budget.
The probe can then stop before it identifies the stall, and the angle
fails as before. The retry thus does not recover every angle of a
sweep where it recovers a single-angle solve.

The result field `edge_retry` is True for each angle that comes from
the retry. The reason of that angle identifies the surface and the new
panel count. The loads, wake and transition checks use the refined
solution. By default the surface fields omit the added
midpoint. Use `return_solve_mesh=True` in `solve_viscous` to see it.
The next angle starts on the original mesh. Use `check_input=False`
to keep the given mesh throughout. A sparse section that already
uses the internal spline mesh has its own refinement check.
Check the loads on a finer mesh even when the retry converges.

For free-air NACA 0015 with a sharp edge at Re 161000 and Ncrit 9
(180 panels), the retry gives a converged solution at 6 and 8 deg.
At 6 deg the lift coefficient differs from that of XFOIL 6.99 by more
than the limit of `test_against_xfoil` (3 % or 0.01). This is the
known difference of the low-Re model against XFOIL (see the xfail
reason of that test). The drag coefficient is within its limit.

## Near-wake sawtooth check

The former end conditions discarded both stream-function equations.
This removed the constraint on the streamline at the join. They also
assigned equal increments of signed speed to unequal panel lengths.
Changing the lengths alone leaves the missing constraint. In the wake,
midpoint interpolation suppresses an alternating velocity. For equal
lengths its weights cancel that component exactly. The source jump
term above makes the station respond to alternating mass defects.
The Kutta sum and both thickness sums alone do not test this mode.

A second failure can have smooth momentum thickness but a strong
first wake sink. A large change in displacement thickness can produce
it even with a small residual. At full coupling check every sharp-edge
wake panel before accepting a Newton solution. In the transpiration
model (M. J. Lighthill, 1958 and M. Drela, 1989) the source is a jump
in normal velocity. Use the following necessary check for a thin wake.

$$
\left|m_{j+1}-m_j\right| \le
2 L_j \max(u_{e,j},u_{e,j+1}).
$$

If this fails, at least one side has a normal speed larger than both
end speeds along the wake. The factor two follows from the triangle
inequality. This is a Ventorum rejection rule. It cannot establish
uniqueness. Reject the candidate before it can seed the next angle.
The usual retries can then use another first estimate or a smaller
angle step. A rejected attempt has the status "stagnation". The
retries treat it as a stop: a halving of the angle step ends after it
at an intermediate angle, and its small residual does not end the
cold start.

The first estimate decides which discrete solution Newton finds. A
cold start can converge on a rejected candidate at several nearby
angles. Thus, after a rejection, the solver makes one more retry when
the other attempts at the angle fail
(`ventorum.panel2d.viscous._rejection_retry`). It tries a cold start at
angles 2, 4 and 6 deg nearer to the zero-lift angle (only angles more
than 2 deg from it). From the first converged start it continues to the
angle in steps of 2 deg. On the original mesh of a sharp NACA 4412
(160 panels, Re 1e6, 8 deg), the solver also rejects the cold start
at 6 deg. The retry from 4 deg gives the same lift coefficient as a
sweep from 0 deg. A smaller
coupling factor at the angle, or a restart from the rejected state
with a reset wake, did not select the other solution reliably. If no
admissible solution remains, report nonconvergence and withhold the
loads. The existing momentum-thickness check below
is independent of this test. Its historical measurements refer to
the former end conditions.

The solver detects the gross cases. The sawtooth index is the largest $|\theta_{i+1} - 2\theta_i + \theta_{i-1}|/\theta_i$ over the first `WAKE_SAWTOOTH_STATIONS` (10) wake stations (`wake_sawtooth_index`). Above `WAKE_SAWTOOTH_LIMIT` (0.3) a converged angle keeps its loads and its convergence flag, but its reason gets a note and the solver gives a `UserWarning`. Measured values: 0.004 to 0.009 on the correct solutions of the case above, 0.42 to 0.94 on the false ones, at most 0.08 with a blunt trailing edge. With a sharp trailing edge, values from 0.05 to 0.23 occur in free air and 0.39 in ground effect. Some of these solutions also have a lower $C_l$ (NACA 4412, 160 panels, 8 deg: index 0.11, $C_l$ about 5 % below the 240-panel value). The limit does not flag them. A blunt trailing edge or another panel count can avoid the false branch. The indices were measured on 2026-11-04.

Restart of a flagged angle: the false branch is a true discrete solution (a smoothing of the wake variables followed by Newton iterations returns to it), and it comes from the start path: the direct cold start, or a warm start from a false solution. So the solver solves a flagged angle again: (1) from the quasi-simultaneous first estimate with $\omega = 1$, at once (`finish_angle`); (2) if the angle is still flagged after the whole sweep, by a warm start (with the halved steps) from the converged, unflagged solution at the next angle of the same sweep in the direction of 0 deg: the nearest lower angle for an angle of 0 deg or more, the nearest higher angle for a negative angle, as in the warm starts of the sweep (`restart_false_branches`; angles in the order of the sweep, upwards from the first angle of 0 deg or more, then downwards from the first negative angle, so a replaced angle can start the next one; no restart when the flagged solution came from a warm start from that same angle). A restart replaces the flagged solution only when it converges without the sawtooth; the reason names the restart ("false-branch restart: ..."). When no restart removes the sawtooth, the flagged solution, its note and the warning stay, and the reason names the outcome of the restarts. Measured on single-angle solves of the sharp NACA 0012 (160 to 320 panels, 0.5 to 4 deg, Re 5e5 to 3e6), with the three plain quasi-simultaneous sweeps of the first estimate: the restart (1) removed 5 to 6 of about 20 false cases, the warm start from an unflagged angle 1 or 2 deg lower 13, both together about 2/3. A restart costs one to three solves, only for flagged angles; its work counts in the work counters of the angle, and the restart (2) has the work budget of one angle. The restart counts were measured on 2026-11-10.

Source-oscillation diagnostic A4: the sawtooth index above measures the curvature of theta only. The source sheet at the wake join can alternate while theta stays smooth. A4 measures a repeated alternation of a trace instead: form the successive differences; in every run of four nonzero differences with alternating signs take the smallest absolute difference; A4 is the largest such minimum, or zero when no run qualifies. The result field `details["near_wake"]` of a converged angle gives A4 of the first wake sources, of theta and of ue (the latter two divided by their join value), and the first ten values of each trace. The sources are the mass-defect slopes over the first wake panels. An isolated turn gives no run. A small numerical fluctuation can qualify, so read the amplitude with the traces. Use A4 in a mesh review, for example with a second panel count or trailing-edge spacing: it does not reject a solution, change a flag or change the trust score.

## Branch ambiguity at a closed sharp trailing edge

A solve at one angle and a sweep to that angle can converge to
different solutions on the same mesh. An independent review measured
this effect on a closed NACA 4412 section in free air at Re 1 000 000.
The review used `airfoil("4412", n_points=161, closed_te=True)`
and redistributed the nodes with `repanel(n_panels=160)`.

At 8 deg, the single-angle solve gave $C_l = 1.238290$.
A sweep from 0 to 8 deg in steps of 2 deg gave $C_l = 1.146169$
at the same angle. The surface and wake coordinates were identical.
The difference in lift coefficient was $|\Delta C_l| = 0.092121$,
even at a Newton tolerance of `1e-9`. Both solutions passed the wake
source check and the near-wake sawtooth check. These checks cannot
select a unique branch.

Each result should show the actual mesh that the solver used to
compute the loads. Set `return_solve_mesh=True` in both calls to
`solve_viscous`. Compare the returned `coordinates` at the target
angle. By default, the solver omits the midpoint that an edge retry
adds. The default coordinates can thus hide a change of mesh.
If the two starts give different loads on the same mesh, check the
wake mass defect and the loads on a finer mesh.

### The two-solution check

The solver flags a closed sharp-edge angle with two converged solutions.
When a solve at such an edge converges, it solves the same case once more
from the other start route that it has:

- after a warm start (an angle of a sweep), a cold start at the angle: the
  angle probe from the quasi-simultaneous first estimate; when that does
  not converge, the cold path of the angle;
- both entries (warm and cold primary) also try warm seeds below the
  angle: the solver solves a seed angle cold, then warm starts the angle.
  The seed angles are those of `TWO_SOLUTION_SEED_STEPS` below the angle
  (1, 2, 3 and 4 deg, with the 0 deg seed for small positive angles) and
  the previous converged angle of a sweep, nearest first. The seeds of a
  negative angle also lie below it, so farther from 0 deg. The seed
  distance changes the branch that the warm start reaches: on a closed
  NACA 4412 (160 panels, Re 1e6, 8 deg) the 1 deg seed keeps the cold
  solution and the 2 deg seed reaches the sweep solution; at 240 panels
  and 6 deg it is the reverse. The check tries each seed until one finds a
  second solution.
- the other route solves the node coordinates of the primary row without
  the sharp-edge retry, so the comparison always uses one mesh. If a route
  returns another mesh, the check skips the comparison and records
  `details["two_solution_check"]`.

A section is a closed sharp edge when the layout marks it sharp (the gap
is at most `SHARP_TE_GAP` of the chord, and the solver closes it). A blunt
edge or an open gap keeps its present path and results.

The option `check_two_solutions` (default True) turns the check on and off
on every entry point: `solve_viscous`, `solve_viscous_batch` (the field of
`ViscousCase`), `solve_viscous_flapped`, the live 2D polar source and the
agent airfoil polar tool. With False, a closed sharp edge gets no check,
and the reason of each converged angle ends with "not checked for a second
converged solution". A Newton tolerance above `TWO_SOLUTION_TOL / 100`
also refuses the check and adds the tolerance note below. An open or
blunt edge is never checked, so it never gets that note. The final row of
`solve_viscous_flapped` from the deflection continuation is checked on
the target section with the warm seeds, and its flag names the start
route "flap deflection continuation from 0 to ... deg". The row at 0 deg
deflection that only starts that continuation is not checked. The check
adds work but does not change the loads that the solver returns. Only the
agent airfoil polar tool uses the result of the check: it solves a closed
sharp edge at a smaller tolerance, and it gives the solution with the
higher lift of a pair.

The comparison uses Cl, Cd and Cm. Two solves of one route agree to the
round-off of the solver: the largest difference in the sample was 3e-11
(closed NACA 0012, 2412 and 4412, 160 and 240 panels, Re 5e5 and 1e6,
4 to 8 deg, both routes). Two discrete solutions differ much more: 2.7e-2
to 9.2e-2 in Cl on the four cases reproduced in the tests (the recorded
study reports paired differences up to 9.2e-2). `TWO_SOLUTION_TOL` = 1e-4
is 100 times the default Newton tolerance (1e-6). It is far above the
same-route round-off and far below the branch differences. The limit does
not scale with the Newton tolerance. The check runs only when the Newton
tolerance is well below the limit (`100 * tol <= TWO_SOLUTION_TOL`, so
`tol <= 1e-6` at the default limit; `two_solution_check_allowed`). A
looser tolerance can make two solves of one route differ by more than the
limit, so the solver refuses the check: each converged angle of a closed
sharp edge gets the note "not checked for a second converged solution:
the Newton tolerance is too large for the comparison limit" and no flag.

In float32 the limit is larger. A float32 Newton solve stops at the
tolerance floor `FLOAT32_TOL_FLOOR` (2e-6), and two solves of one solution
can then differ by more than 1e-4. On closed NACA 0012 (160 panels, Re 5e5,
8 deg; CUDA, float32, measured on 2026-12-22) the cold solve and the warm
start from 7 deg differ by 1.2e-4 in Cl.
The limit in float32 is 100 times the floor (2e-4, `two_solution_tolerance`).
A smaller spread counts as the same solution, and the check goes on with
the next route. With the float64 limit the check stopped at that round-off
difference and did not reach the second solution of this case (Cl 0.9444
against 0.9026).

A float32 solve of the check can also stall. Its residual then stays near
the floor and the solve ends at its iteration limit, although its state is
a solution to the round-off of float32. The check uses a state with a
largest residual of at most three times the floor (6e-6,
`TWO_SOLUTION_STALL_FACTOR`) in two ways. A stalled seed is a start value:
a start value need not meet the stop tests. From a stalled route the check
starts one more Newton solve with 6e-6 as the tolerance, and it compares
the result with three times the limit (6e-4), so the limit stays 100 times
the tolerance. All acceptance tests of the solver apply to this solve. The
solver does not use this tolerance for its own rows, and no solver forces
float64.

A pair above this limit is always flagged, with the note and both results.
Its trust rating is graded. The rating is `UNRELIABLE` when Cl, Cd or Cm
differs by more than `max(1 % of |value|, absolute limit)`, with the
absolute limits 0.01 (Cl, the owner's rule), 1e-4 (Cd) and 2e-3 (Cm). The
absolute limits come from a matrix scan of the branch pairs (three
sections, 160 and 240 panels, Re 5e5 and 1e6, 0 to 8 deg, original and
repaneled grids, a sweep and a single solve): the largest branch
differences were 9.2e-2 (Cl), 9.0e-4 (Cd) and 2.0e-2 (Cm), and each
absolute limit is a tenth of its largest value, the ratio of the owner's
Cl floor (1e-2 against 9.2e-2). Below the limits the rating is `MODERATE`
(one step below the highest rating) and the differences are an
uncertainty of the loads.

The other start's solution counts only when it passes the acceptance tests
that the solver applies to its own rows (`_acceptance_note`): the
near-wake sawtooth of the false-branch detection (`wake_sawtooth_note`,
the test that restarts an angle in `_qs_restart` and
`restart_false_branches`) and the transition rule
(`transition_rule_note`). The sawtooth test is applied to the wake
momentum thickness and to the wake mass defect, the second variable of the
solved wake state. An odd-even pattern of the mass defect can leave the
momentum thickness smooth: on the warm start from 1 deg of NACA 0012
(160 panels, Re 1e6, 2 deg) the momentum-thickness index is 0.04 and the
mass-defect index 0.54 (limit 0.3). The solver does not apply the
mass-defect part of the sawtooth test to its own rows yet: its own rows
pass only the momentum-thickness test. A study will decide whether the
solver applies the mass-defect test to its own rows. The other solutions of the four known
pairs have mass-defect indices of at most 0.11, and the largest value on
any row of those four pairs is 0.24 (the primary of NACA 0012, 240 panels,
4 deg). An other solution that fails a test is not a second solution: the
angle gets no note, and `details["rejected_other"]` records its route, the
reason and its loads, so the work stays visible. The checks inside the
Newton solve (stagnation station rule, sharp-edge wake source) have
already passed for any converged result.

After a flag, the check also solves the minimally opened section: the
upper trailing-edge node moves along the outward normal of the
trailing-edge bisector until the gap is `OPENED_EDGE_GAP` = 1.01e-4 of the
chord (1 % above `SHARP_TE_GAP`, so the edge is blunt and the inviscid
system is regular). The solve repeats the start route of the primary row:
a cold start at the angle, or a cold start at the warm-start angle and a
warm start to the angle. For the final row of a flap deflection
continuation it starts cold at the angle, because it does not repeat the
deflection path. The `route` of the entry names the start that was used.
The opened solve does not reuse a start value
from the closed-section sweep cache. The entry is information only: it does not
change the public loads, the trust rating, the spread or the V1 trust,
and its work is in `check_work`, not in the public counters. A study of
the opening found that a small gap gives one solution, but it is not a
reliable arbiter of which closed-edge solution is correct: the nearest
branch depends on the gap and on the opening mode, and in some cases the
opened solution is far from both closed-edge solutions.

The flag keeps the public loads of the route that the solver used: a case
with one solution does not change. The reason of the angle names both
solutions and their routes. `details["two_solutions"]` holds:

- `trust_rating`: `UNRELIABLE` or `MODERATE` (the graded rating above);
- `tolerance`: the comparison limit of Cl, Cd and Cm (1e-4; in float32
  2e-4, and 6e-4 for a route that stalled);
- `limits`: the graded limit of Cl, Cd and Cm [-];
- `spread`: the absolute differences of Cl, Cd and Cm between the two
  solutions [-];
- `uncertainty`: the same differences, when the rating is `MODERATE`;
- `selected_route`: the start route that the public loads keep;
- `note`: the reason text of the flag, with the sentence on the opened
  section;
- `primary` and `other`: the full results of the two starts, as row dicts
  with the fields of the result class (loads, distributions, status and
  reason of each);
- `opened_edge`: the minimally opened section: its `Cl`, `Cd`, `Cm`, its
  `gap` [fraction of chord], its `route`, its `converged`, its
  `nearest_branch` (`primary` or `other`) and its `distances` (the largest
  of |dCl|, |dCd| and |dCm| to each closed-edge solution). A failed solve
  has `converged: False` and its `reason` instead of the loads;
- `check_work`: the work of the check, with the `route` of the other start
  and its `newton_iterations`, `linear_solves` and `newton_solves`; the
  work of the opened section is added to these counters.

An other solution that fails an acceptance test is recorded as
`details["rejected_other"]` instead: its `route`, `reason`, `Cl`, `Cd`,
`Cm` and work counters. The angle is not flagged.

That work is not part of the public work
counters. It can be a large part of the cost of a closed sharp-edge solve
(the check solves the case at least once more). The check and the
opened-edge solve together have a total work limit `two_solution_work_limit`
= `2 * (work_budget + min(warm, work_budget))`, with `warm` the longest
warm path of `SUBSTEP_DEPTH` halvings; the check uses this limit and the
opened-edge solve gets the rest. `restart_false_branches` checks a
replaced row again with a new limit, so the work estimate of the agent
airfoil tool reserves two such limits for each angle that it checks. The
tool solves a closed sharp edge at `tol = 1e-6` while its check is on, so
the check runs there. Its other solves keep `tol = 1e-4`.

The work limit, a singular linear system or a wake that reaches the ground
can stop the check before its last route. No flag then does not mean that
all routes gave one solution. The reason of the angle gets the note "not
fully checked for a second converged solution" with the route and the
reason of the stop, and `details["two_solution_check"]` holds them
(`route`, `stopped`) with the work counters.

A polar sweep keeps the solution of the continuation from the
neighbouring angle. The live 2D polar source keeps a flagged angle with
that solution: the polar field `two_solution_rating` holds the rating of
each flagged angle (`TabulatedAirfoil`), and no gap is made for it. The
V1 coupling adds a trust note that names the surface, the section polar
and the flagged angles. The note lists the flagged angles of every
section polar of the strips of a multi-section wing, also of a polar
that no flagged strip reads; the strip count, the UNRELIABLE level and
the trust penalty come from the flagged strips only. The moment-only 3D
panel coupling records no two-solution strips, note or trust factor. A
strip that reads an interval whose PCHIP interpolation uses a flagged
angle gets a rating one step lower. An UNRELIABLE-level flag also adds
the penalty of the polar range rule (0.30 times the larger fraction of
span or absolute lift). Its rating and score are never better than those
of a lower-level flag on the same strips (see the
[trust score](trust_score.md)). A blend of two polars (`blend_tabulated`,
for a strip between two sections with different polars) keeps the flag of
an input angle at that angle. A blend angle inside an interval of an
input takes the worst flag of the PCHIP stencil of that input there,
because its value uses those angles. A read of the blend thus widens a
flag once, as a direct read does.
A `PolarTable` keeps the rating of every (Re, flap, height, alpha)
knot; `at` gives the worst rating of the bracketing knots that the
interpolation reads (a corner with zero weight does not count), and
`to_npz` and `from_npz` keep the rating (an older file without it reads
None).

The check finds a second solution only when the tried route reaches it. It
cannot prove that a solution is unique. The tables below give its miss rate
on a measurement matrix (three sections, 160 and 240 panels, Re 5e5, 1e6
and 3e6, 0 to 12 deg). The matrix has 43 converged rows with a known second
solution per entry. Both tables are measurements of one platform.

The first table holds the float64 results (measured on 2026-12-21). The
measurement solved every route once, and the counts follow from the route
order of the check. The 1 to 4 deg window is the implemented setting.

| Stage | Window (deg) | Converged rows | Flagged | Genuine pairs | Missed pairs | Miss rate (pairs) | Miss rate (rows) | Check+opened iterations: mean / median / max | Newton solves: mean / median / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweep | 2 | 122 | 42 | 43 | 4 | 9.3% | 3.3% | 226 / 152 / 687 | 10.78 / 8.0 / 33 |
| Sweep | 3 | 122 | 45 | 43 | 2 | 4.7% | 1.6% | 269 / 207 / 774 | 12.48 / 11.0 / 33 |
| Sweep | 4 | 122 | 46 | 43 | 1 | 2.3% | 0.8% | 309 / 277 / 844 | 14.08 / 13.0 / 33 |
| Single | 2 | 119 | 35 | 43 | 8 | 18.6% | 6.7% | 146 / 137 / 491 | 7.38 / 7.0 / 23 |
| Single | 3 | 119 | 41 | 43 | 3 | 7.0% | 2.5% | 193 / 187 / 491 | 9.30 / 9.0 / 23 |
| Single | 4 | 119 | 43 | 43 | 1 | 2.3% | 0.8% | 235 / 244 / 491 | 10.95 / 12.0 / 23 |

The branch that a solve takes near a fold can depend on the platform. The
round-off of the linear algebra then decides which solution the Newton
iteration reaches. On closed NACA 2412 (160 panels, Re 1e6, 12 deg, one
angle) the platform of the tables gives Cl = 1.3557 with an `UNRELIABLE`
flag against 1.2491. A second platform (another CPU family and another BLAS
build) gives Cl = 1.2491 without a flag. The other 240 converged rows of
the float64 matrix have the same solution and the same flag on both
platforms. Their loads differ by at most 2.0e-12 (measured on 2026-12-22).

The known pairs are not all pairs of the matrix. So the number of missed
pairs and the miss rate per row are lower bounds.

The same entries in float32 (the opt-in precision of the batched solver, on
the CUDA GPU with the tolerance floor) give the second table
(measured on 2026-12-22). 26 sweep and 30 single known-pair rows converge,
and 17 and 13 do not converge. In each table "Genuine pairs" counts the
converged known-pair rows, and the miss rates use that count and the
converged rows. In float32 the primary solution can follow another branch:
1 sweep and 2 single rows follow another branch and lose a flag that
float64 gives. On the rows that keep the same branch, the largest change
against float64 is 2.15e-5 in Cl (sweep) and 1.26e-4 in Cl (single).

| Stage | Window (deg) | Converged rows | Flagged | Genuine pairs | Missed pairs | Miss rate (pairs) | Miss rate (rows) | Check+opened iterations: mean / median / max | Newton solves: mean / median / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweep | 1 to 4 | 85 | 26 | 26 | 4 | 15.4% | 4.7% | 313 / 264 / 976 | 13.18 / 12.0 / 38 |
| Single | 1 to 4 | 90 | 26 | 30 | 5 | 16.7% | 5.6% | 291 / 275 / 873 | 12.04 / 12.0 / 32 |

The two float32 limits come from the routes of this matrix (CPU, float32,
170 converged rows, measured on 2026-12-22). Two solves of one solution
differed by at most 9.5e-5, and by at most 1.3e-5 after the second solve of
a stalled route. Two solutions differed by at least 8.7e-4. The limits 2e-4
and 6e-4 lie between these values. On the second platform (149 converged
rows) the same values are 1.9e-5, 1.0e-5 and 2.8e-3, so the limits hold
there too. At an angle with an ill-conditioned solve, two solves of one
solution can still differ by more than 2e-4, so a false MODERATE pair is
possible in float32. Each float32 flag of these rows (57 and 32 flags) is a pair of
solutions of the float64 equations: a float64 Newton solve at a tolerance
of 1e-11 converges from both states and changes their loads by at most
2.1e-4.

In float32 the platform has more effect than in float64. A solve ends just
below the tolerance floor, or it stalls just above it. 25 rows converge on
the first platform only and 4 on the second platform only. Of the 145 rows
that converge on both, 17 have a flag on one platform only (CPU,
measured on 2026-12-22).

### The hysteresis option

`hysteresis=True` (default False) of `solve_viscous` follows one route in
both directions instead of comparing two routes at one angle. After the
usual pass (up from the smallest non-negative angle, then down through
the negative angles) and its false-branch restarts, the solver solves
every angle again from the highest one downward, started from the solution
at the highest angle. If the top angle did not converge, it starts from
the highest converged lower angle and records `start = "cold"`; else
`start = "top"`. For negative angles the first pass already runs downward
from 0 deg, so the descending pass does not explore a negative-stall
loop. The returned loads stay those of the first pass. Each result, up
and down, has `details["hysteresis"]` with the common schema of the three
solvers:

- `branch`: `"up"` or `"down"`;
- `other`: the Cl, Cd, Cm, convergence and angle [deg] of the other branch
  [-];
- `difference`: the signed other value minus this branch value, for Cl, Cd
  and Cm;
- `differ`: True when both passes converged and one difference is above
  `TWO_SOLUTION_TOL` (1e-4, the same limit as the two-solution check);
- `tolerance`, `range_deg` and `differing_deg`: the limit, the lowest and
  highest differing angle (None when no angle differs) and the list of
  differing angles [deg];
- `start`: `"top"` or `"cold"`;
- `other_result`: the full other-branch row.

A differing pair gets the graded two-solution rule on both rows in
`details["two_solutions"]`: UNRELIABLE above `max(1 % of the value, the
absolute floor)` for Cl, Cd or Cm, else MODERATE with the spread as an
uncertainty. The descending pair merges with an existing two-solution
record when it is the same root; the pair note is then also on the down
row reason. A new root is added to that record and gets one note on the
up and down row reasons. When a new MODERATE pair is worse than the
existing one, the record keeps the worst spread and limits as the
uncertainty; a new UNRELIABLE pair sets the record UNRELIABLE. The
descending pass also runs when the two-solution check is off or refused
for its Newton tolerance. A row with such a pair then has the record and
the hysteresis note only, not the note that the angle was not checked. The angle
lists and entries are rounded to 12 decimal places to remove radian
conversion noise. The
two-solution check runs on the first pass only. The option needs two
distinct angles and costs one more solve per angle. A difference means
that the steady solution depends on the direction of the sweep: the two
values are two states of the same equations, not an error. The option is
on `solve_viscous` only: `solve_viscous_batch` and
`solve_viscous_flapped` do not take it.

## Transition near the leading edge

A value of zero in `xtr` requests a trip at the leading edge on that side.
Check `trip_diagnostics` for each side and angle in the same order as
`load_suitability`. Compare the `requested` position with the
`achieved` transition position, `side_min` and `last_station` (all
$x/c$). The minimum is over the active stations of that side. The
search for a forced interval starts there. The `status` distinguishes
the following cases.

| Status | Meaning |
| --- | --- |
| `forced` | The trip sets transition at the requested position, including an exact match at the side minimum. |
| `displaced` | The request is before the side minimum. The solver puts the trip at that minimum. |
| `earlier_natural` | Free transition occurs before the trip in flow order, possibly in the same interval. |
| `unused` | The side has no interval for the request beyond the last station. Free transition applies. |
| `free` | The input value of one specifies free transition. |
| `failed` | The angle has no solution. See `reason`. |

`raw_fraction` gives the transition fraction in the selected interval
before clipping. An upstream endpoint gives zero, also for a displaced
trip. A downstream endpoint gives one. Without transition, `achieved`
and `raw_fraction` are NaN. The existing `transition_positions` still
uses one for a side that stays laminar. A polar builder can check
`status` without an arbitrary tolerance on the position.

At low $Re_\theta$ the coefficient
$0.165 - 1.6/\sqrt{Re_\theta}$ in the turbulent energy shape factor
can become nonpositive (Drela and Giles 1987, eq. 18, see [](ibl2d_closure.md)).
The turbulent layer can then fail to converge.

For a failed solve the solver checks this coefficient at the trip in the
last iterate. It interpolates $u_e$ and $\theta$ in the transition interval
as in the residual. The failure reason names the side, the trip position
and the estimated $Re_\theta$. This check sets no minimum trip distance.
If the trip is optional, try a position farther downstream or free transition.

## Ground effect

The image method of the inviscid solver; the image body carries the mirror image of the real boundary layer and wake (equal source strengths) and there is no boundary layer on the ground. There is no height limit: a large height gives the free-air answer by computation ($h/c$ = 50 is within 1e-4 of free air on $C_{l,circulation}$ for NACA 0012 at 4 deg).

## Multi-element and flaps

One body only: more bodies raise `ValueError`. A plain flap is part of the single-element geometry.

Known limit: a strongly flapped section can have more than one converged solution of the same discrete equations. A study solved 12 strongly flapped sections (NACA 0012, 2412 and 4415; 120 and 160 panels; plain flaps of 10 and 15 deg at x/c 0.75 with the outline as constructed; Re 1e6; -2 to 8 deg in steps of 2 deg: 72 angles) from seven start strategies each (the sweep, the direct and the quasi-simultaneous first estimates, warm starts from the angles 2 deg lower and 2 deg higher, the cold path). At 1 of the 72 angles (NACA 4415, 160 panels, 15 deg flap, 6 deg) the warm start from the higher angle (8 deg) gave a second converged solution: $|\Delta C_l|$ 2.6e-3, $|\Delta C_d|/C_d$ 3.7e-3, $|\Delta C_m|$ 5.8e-4. The sweep, the quasi-simultaneous first estimate and the cold path gave the first solution. At the other 21 angles where two or more strategies converged, the solutions agreed to the Newton tolerance ($|\Delta C_l|$ below 1e-6). So for such sections the start path decides which solution the solver returns, and a change of the start strategies can move a converged result by this amount. The solver does not detect this case and gives no warning. The differences were measured on 2026-11-11.

The same effect occurs on a smaller scale without flaps. Two start paths can end at two close converged solutions, whose upper transition points are about 5e-6 chords apart. A study compared the solver before and after the angle probe of the cold start (NACA 4412, 161 nodes, Re 1e6, ground heights h/c 0.3 to 3.0, and a set of 152 ground-effect angles). The converged results moved by up to $|\Delta C_l|$ 1.4e-5 and $|\Delta C_d|/C_d$ 9.7e-6, and the differences stayed when the angles were solved again to a Newton tolerance of 1e-10. So a change of the start strategy can move a converged result by this amount. This is far below the model error of the method. The differences were measured on 2026-11-11.

## Plain flap continuation in deflection

`solve_viscous_flapped` (`ventorum/panel2d/viscous.py`) solves a section with a deflected plain flap by continuation in the deflection angle. A direct cold solve often fails at large deflections because of strong suction peaks and local boundary-layer separation at the hinge corner. The continuation starts at 0 deg deflection and advances to the target deflection in steps of at most `step_deg` (default 2.5 deg). Each step solves the section of `AirfoilShape.with_flap`, also the step at 0 deg and a target deflection of 0 deg. With the hinge treatments "repanel" (the default) and "merge", that section has the hinge node of each surface also at 0 deg ([](airfoils.md)), so the geometry is continuous in the deflection; with "none" the section at 0 deg is the input section. The viscous loads at 0 deg are then continuous in the deflection only when the converged state of the 0 deg step and the warm-started states of the small deflections have the same transition intervals; a converged state satisfies the transition rule (see above), so a warm start next to it converges to the same intervals unless the transition point of the 0 deg step lies on a station.

Each step warm-starts from the converged boundary-layer state of the previous deflection. When a step does not converge, the step size is halved (down to 0.25 deg). If a step fails at 0.25 deg, the solver stops and returns `converged=False` with the reached deflection in its details, and all loads set to NaN.

Limits: continuation converges for plain flaps across moderate and high deflections where the direct cold solve fails. At very large deflections without a hinge fairing, severe boundary-layer separation and strong interaction at the hinge corner can stop convergence when the step budget or the halving limit is reached. With `hinge_treatment="none"` the flapped section has more nodes than the clean one, so each step starts cold and the continuation gives no warm-start benefit.

## Batched solver

The full tuner measures worker counts and kernel threads per worker
for independent float64 CPU sequences. It checks all result fields
against serial runs before it accepts a split. The machine profile
stores the choice in `settings.panel2d_batch`. Each worker solves both
legs of a sequence in order. It keeps the warm starts and restart data
of that sequence. In this pool and in the corresponding serial solves,
CPU LU uses one thread so that the order of its sums
is independent of the split. The workers can check independent rows of
the full linear system in parallel. A Ventorum-2D table uses the same
plan across Reynolds numbers, flap settings and ground heights. An
explicit table worker count takes precedence.

Without this entry the CPU batch keeps the pass order below. The table
default also respects the CPU budget. CUDA and float32 keep the pass
order with or without a profile.

`solve_viscous_batch` (`ventorum/panel2d/viscous_batch.py`) groups cases
with the same geometry, Reynolds number, height and transition settings
into sequences. Pass $p$ solves the $p$-th angle of each sequence.
The first angle and the fallback attempts follow the sequential path.

Warm starts can share a Newton iteration when the solver limits and the
counts of body nodes, wake stations and source panels agree. A blunt
edge adds a gap panel. Its viscous source is zero, but it still has a
row in $B$ and a column in $S$. Thus a batch can contain sharp and
blunt sections with the same node count. They use separate Newton
groups on both the CPU and CUDA. Results keep the input order.

The compiled kernels evaluate the residuals and Jacobians on the host
in float64. The device assembles the dense matrices and computes $D$,
the edge velocities and the Newton steps. The torch path uses
`torch.linalg.solve`. The CPU path in float64 uses numpy arrays.
Converged cases leave the active set. In float64 the batch agrees
with the sequential solver.
In float32 the residual can stop near the round-off level. The stop tests
then use the tolerance floor of the arithmetic
(`FLOAT32_TOL_FLOOR`), and the result reason says so. The result
reports the residual if a case fails to reach the tolerance. At a closed
sharp trailing edge a float32 sweep can follow the other solution branch
and lose its two-solution flag. The solver does not force float64; use
float64 (the precision of the V1 polars) there.

## Comparison with XFOIL 6.99 (black box)

At lower Reynolds numbers the drag can exceed that of XFOIL 6.99
at small angles. For the same edge velocity the laminar march can
give a higher $H$ in the adverse gradient. The $e^N$ transition then
comes earlier. The [initial shear stress](ibl2d_closure.md) also
affects growth just after transition. Matching transition can reduce
the difference in attached flow. In separated flow on a cambered
section, the upper wall shear can still reverse earlier and the
wake momentum deficit can be larger. Compare pressure recovery,
wall shear and the wake before attributing a drag difference to
transition. Check which estimate of pressure drag each code reports.

Known limit (NACA 0012, Re 1e6). The test
`tests/test_panel2d_viscous.py::test_against_xfoil` compares the
solvers at 0 to 6 deg with 160 panels, ncrit 9 and free transition,
on the default path (no base drag). The limits are 3 % (or 0.01) in
lift and 10 % in drag. At Re 1e6 the test is an expected failure: the
drag at the smallest angles is above the drag limit, and the lift at
some angles is just below the lift limit. At Re 3e6 all angles are
inside the limits. With `base_drag=True` the drag of the open section
moves away from XFOIL, because XFOIL does not add a base term. This
comparison does not isolate the force on the base. The test limits
stay as they are.

## Verification

`tests/test_panel2d_viscous.py`, `tests/test_panel2d_sharp.py`, `tests/test_panel2d_viscous_wake.py`, `tests/test_panel2d_base_drag.py`, `tests/test_panel2d_viscous_batch.py`, `tests/test_panel2d_flap_continuation.py`.

## References

- S. F. Hoerner, *Fluid-Dynamic Drag*, 1965, chapter III, p. 3-21.
- F. Grasso, [Modeling and Effects of Base Drag on Thick Airfoils Design](https://doi.org/10.2514/6.2014-0168), AIAA 2014-0168, 2014, eq. 1.
- P. C. Bavitz, [An Analysis Method for Two-Dimensional Transonic Viscous Flow](https://ntrs.nasa.gov/api/citations/19750010107/downloads/19750010107.pdf#page=13), NASA TN D-7718, 1975, pp. 10-11.
- NPARC Alliance, [Examining Iterative Convergence](https://www.grc.nasa.gov/www/wind/valid/tutorial/iterconv.html), NASA Glenn Research Center, 2021.
- G. H. Golub and C. F. Van Loan, "Matrix Computations", 4th ed., Johns Hopkins University Press, 2013.
- M. J. Lighthill, "On displacement thickness", Journal of Fluid Mechanics 4, 1958, pp. 383-392.
- J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge University Press, 2001, chapters 10 and 11.
- M. Drela and M. B. Giles, [Viscous-inviscid analysis of transonic and low Reynolds number airfoils](https://people.maths.ox.ac.uk/~gilesm/files/aiaa87b.pdf), AIAA Journal 25(10), 1987, pp. 1347-1355.
- M. Drela, [XFOIL: An analysis and design system for low Reynolds number airfoils](https://doi.org/10.1007/978-3-642-84010-4_1), Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12.
- W. Oosthuizen, [Improvement of XFOIL lift and drag predictions](https://repository.nwu.ac.za/server/api/core/bitstreams/d3f3200f-387f-4e29-b5eb-c88e22e4410a/content#page=28), North-West University, 2023, p. 16.
- K. J. Fidkowski, [A Coupled Inviscid-Viscous Airfoil Analysis Solver, Revisited](https://websites.umich.edu/kfid/MYPUBS/Fidkowski_2021_AIAAJ.pdf#page=5), AIAA Journal 60(5), 2022, pp. 2961-2971, sections III and IV.C.
- P. J. Roache, "Verification and Validation in Computational Science and Engineering", Hermosa Publishers, 1998, chapter 5.
- H. B. Squire and A. D. Young, "The calculation of the profile drag of aerofoils", ARC R and M 1838, 1938.
- K. Levenberg, "A method for the solution of certain non-linear problems in least squares", Quarterly of Applied Mathematics 2, 1944, pp. 164-168.
- D. W. Marquardt, "An algorithm for least-squares estimation of nonlinear parameters", SIAM Journal on Applied Mathematics 11, 1963, pp. 431-441.
- H. Glauert, "Theoretical relationships for an aerofoil with hinged flap", ARC R and M 1095, 1927.
- A. E. P. Veldman, "Quasi-simultaneous interaction methods for viscous-inviscid flow", Computers and Fluids 38(3), 2009, pp. 496-508.
