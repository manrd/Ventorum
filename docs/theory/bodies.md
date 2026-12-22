# Slender bodies

## Model

A slender body displaces air as the stream passes each section. The
transverse momentum increases along an expanding nose and decreases along a
contracting tail. On a closed body the two forces cancel. Their separation
gives a pitching or yawing moment. This is the Munk moment.

`ventorum.bodies.isolated_loads` gives the contribution of **one body in
free air**. The vortex lattice and both numerical lifting lines add the
loads of each body in `Aircraft.bodies`. They use the Munk moment with
Multhopp's elliptic-section weighting, without the wing-induced upwash
and downwash on the body. They also apply body wash to separate tails
clear of the body. In ground effect they include the first image of
each body. See [how to add a body](../user/how_to_bodies.md).

## Geometry

Local $x$ runs from nose to tail. All lengths are in m. Each plane normal
to this axis contains an ellipse with full width $w$, full height $h$ and
centre $(x,0,z_c)$. Write $a=w/2$ and $b=h/2$. Then

$$
S=\pi ab,\qquad S'=\pi(a'b+ab'),\qquad
\mathcal V=\int S\,dx,\qquad f=\frac{L}{\max_x\sqrt{wh}} .
$$

Here $S$ is area in m$^2$, $S'$ is its slope in m, $\mathcal V$ is volume
in m$^3$ and $f$ is fineness. The denominator is the diameter of a circle
of equal area. By default $w$, $h$ and $z_c$ vary linearly between stations.
The area on each interval is quadratic. Its maximum can lie inside the
interval. At a joint `area_slope` uses the interval aft of the joint.

Use `profile="spheroid"` for an exact prolate spheroid of revolution.
Give the nose, the middle and the tail. The tips have zero diameter.
For axial semi-axis $A=L/2$, middle station $x_m$ and equator radius $R$,

$$
S(x)=\pi R^2\left(1-\frac{(x-x_m)^2}{A^2}\right),\qquad
\mathcal V=\frac{4\pi}{3} A R^2 .
$$

The position gives the local origin in [geometry axes](conventions.md).
The attitude uses `rotation_matrix` with roll, pitch and yaw in rad.
`mirrored()` reflects the placed body across $y=0$. Add both copies to
`Aircraft.bodies` for twins.

### Skin area and clearance

The skin is $\mathbf s=(x,a\cos\theta,z_c+b\sin\theta)$. The wetted area
is the integral of $|\partial_x\mathbf s\times\partial_\theta\mathbf s|$
over $x$ and one full turn. For a spheroid the integral reduces to
$2\pi R(R+A\arcsin(e)/e)$ with $e^2=1-(R/A)^2$. At $e=0$ use the limit
$\arcsin(e)/e=1$. The skin excludes end faces. No junction area is
subtracted. `wetted_area()` and the geometric tail area `base_area()`
give separate inputs in m$^2$ for [parasite drag](parasite_drag.md).
They do not add drag to a solver result.

For a plane with unit normal $\mathbf n$ in local axes, subtract
$\sqrt{(a n_y)^2+(b n_z)^2}$ from the height of each section centre.
This distance is concave on a straight interval. Its minimum is at an end.
For a spheroid subtract $\sqrt{(A n_x)^2+R^2(n_y^2+n_z^2)}$ from the
height of its centre. `check_body_clearance` raises `GroundStrikeError`
at zero or negative clearance. Use the full geometry for this check.

## Cross-flow momentum

The two-dimensional added masses per unit length of the ellipse are
$\rho A_y$ and $\rho A_z$ in kg/m, where

$$
A_y=\pi b^2,\qquad A_z=\pi a^2 .
$$

The **width** sets the vertical added mass. The **height** sets the
lateral added mass. Both areas equal $S$ for a circle. These are the
slender limits of Lamb's transverse ellipsoid integrals. The vertical
term gives the width-squared weighting in Multhopp's fuselage integral.

Let $V$ be speed in m/s and $\rho$ density in kg/m$^3$. Resolve the
free stream in the local axes to get $\alpha$ and $\beta$ in rad.
For an aligned straight body on the aircraft axis, the transverse speeds
in m/s, to first order, are

$$
v=-V\beta+r(x-x_{\rm ref}),\qquad
u_z=V(\alpha-z_c')+q(x-x_{\rm ref}) .
$$

For an offset or inclined axis use the [rotation velocity](rotation_rates.md)
$-\boldsymbol\Omega\times\mathbf r$ at each centre, with
$\boldsymbol\Omega=(-p,q,-r)$ in rad/s and arm $\mathbf r$ from the
moment reference point in m. Resolve this velocity along the two local
transverse axes. The flux of transverse momentum in N is

$$
\mathbf P=\rho V(A_y v\,\mathbf e_y + A_z u_z\,\mathbf e_z).
$$

The force per unit length is $d\mathbf P/dx$ in N/m (Munk, Jones and
Spreiter). Integration by parts gives the force in N and moment in N m,

$$
\mathbf F=[\mathbf P]_0^B,\qquad
\mathbf M=[\mathbf r\times\mathbf P]_0^B
          -\int_0^B\frac{d\mathbf r}{dx}\times\mathbf P\,dx .
$$

The limits denote the nose and the effective base. By default the effective
base is the geometric tail. Set `separation_x` in local m to end the
integral earlier. This input prescribes a separation station. The model
does not predict it. Simpson integration on each interval is exact for
the cubic momentum. A change in camber slope uses the slope on each side
of the joint.

### Uniform flow and the finite length

For a circular body with a pointed nose, constant incidence and zero
rates, let $S_B$ be the area at the effective base and $\mathcal V_B$
the volume ahead of it. With $Q=\rho V^2/2$ in N/m$^2$, the slender
limit is

$$
F_z=2Q S_B\alpha,\qquad
M_y=2Q\alpha\left[\mathcal V_B-(x_B-x_{\rm ref})S_B\right].
$$

A cone has $\mathcal V_B=S_B L/3$. Its centre of pressure is $2L/3$
aft of the apex. A closed body has $S_B=0$, so the moment is independent
of the reference point in uniform flow.

For a complete prolate spheroid use Lamb's axial and transverse integrals
$\alpha_0,\beta_0$. Define $k_1=\alpha_0/(2-\alpha_0)$ and
$k_2=\beta_0/(2-\beta_0)$. The finite-body couple has the factor
$k_2-k_1$. The slopes in rad$^{-1}$ are

$$
C_{m_\alpha}=\frac{2(k_2-k_1)\mathcal V}{S_{\rm ref}c_{\rm ref}},\qquad
C_{n_\beta}=-\frac{2(k_2-k_1)\mathcal V}{S_{\rm ref}b_{\rm ref}} .
$$

The factor vanishes for a sphere and tends to unity in the slender limit.
Allen and Perkins (1951, equation 2) give the linear potential cross force
per unit length. Jorgensen (1977, equation 2.1) includes the factor
$k_2-k_1$ in this local force. For every profile, multiply both
$\mathbf F$ and $\mathbf M$ by the factor of the spheroid with the
fineness $f$ of the body, at every choice of the effective base. The
complete geometry sets the fineness.

The factor is exact for a closed spheroid. For another closed body it is
an estimate. The table gives the moment of round bodies in uniform flow
divided by the slender limit. The 3D panel method has no slender-body
assumption. The first body is a spheroid, so its difference is the mesh
error of the panel method.

:::{include} ../_measured.inc
:start-after: <!-- body-length-factor:start -->
:end-before: <!-- body-length-factor:end -->
:::

An elliptic section changes the two added masses of a finite body by
different amounts. The factor of the round body of equal area does not
include this difference. For a body with an open end, the factor also
decreases the force. This is the published form, but no test here compares
it with a measurement. Below the fineness one the factor is negative: the
moment of an oblate spheroid has the opposite sign.

The output force and moment vectors use geometry axes. Project the force
onto the [wind axes](conventions.md) to get lift and side force. Divide
each by $Q S_{\rm ref}$ to get $C_L$ and $C_Y$. The moment coefficients
use $(-M_x,M_y,-M_z)$, with span for roll and yaw and chord for pitch.

## Wing and body in free air

### Carry-over lift

The C-light model keeps the wing continuous to $y=0$. An open gap
creates free vortex ends at the root. The circulation on the centre
section represents the lift that the body carries across the gap.
The wing receives no direct body wash. The tail and wing still exchange
induced velocities through the lattice.

For a circular body at mid-wing, let $t$ be body radius divided by the
total wing semi-span, $0\le t<1$. Spreiter's cross-flow solution gives
the interference factors of Pitts, Nielsen and Kaattari relative to
the joined exposed wing,

$$
K_{B(W)}=\frac{2[(1+t^2)^2\arctan(t)+t(1-t^2)-\pi t^2]}{\pi(1-t)^2},
\qquad K_{W(B)}=(1+t)^2-K_{B(W)} .
$$

`interference_factors` returns the wing factor first. Near $t=1$ it uses
$\arctan(t)=\pi/4-\arctan((1-t)/(1+t))$ to avoid cancellation.
Applying these factors to a continuous wing would count the root lift twice.
The same rule applies to a continuous tail that passes through a body
section. Adding wash to the outboard strips of that tail would also
count part of its lift twice.

For the check only, join the two exposed panels to make a wing of
semi-span $s-R$ in m. Use the original reference area for both solves.
Spreiter (1950) gives the slender limit. Pitts, Nielsen and Kaattari
(1957) apply the ratios to the lift of the exposed wing alone. The check
compares the wing contribution with

$$
C_{L,\rm check} = [K_{W(B)}+K_{B(W)}] C_{L,\rm joined}.
$$

The test uses a closed body with a circular middle section, a rectangular
wing and $0.05\le t=R/s\le0.30$. The direct body lift is zero. For
aspect ratio four the test uses the 6% upper limit from the continuous
wing feasibility check. For aspect ratio two it uses the 10% lift band
reported in the summary of [NACA Report 1307](https://ntrs.nasa.gov/citations/19930091008).
That report compares its estimates with experiments. Here the bands
apply to the relative difference from the interference estimate only.
They give no error guarantee for other planforms or for the complete
aircraft. The tail check uses the same bands and the same joined-span
estimate for the tail force. It puts the wing far above the tail to
isolate the tail from the wing wake. Both checks require the exact
circulation of the lifting surfaces without the body.

### Body wash on the tail

`line_velocity` evaluates discrete free-space sources and doublets
(Katz and Plotkin). For a displacement $\mathbf d$ in m from a quadrature
point to the target, $D=|\mathbf d|$, a flux $s$ in m$^3$/s and a vector
doublet $\mathbf p$ in m$^4$/s, the contribution in m/s is

$$
\delta\mathbf u=\frac{s\mathbf d+\mathbf p-
3\mathbf d(\mathbf d\cdot\mathbf p)/D^2}{4\pi D^3}.
$$

Use local transverse speeds $v,u_z$ from the momentum model. For an axial
weight $\Delta x$ in m the strengths are

$$
s = V S'\Delta x,\qquad
\mathbf p = [(S+A_y)v\,\mathbf e_y + (S+A_z)u_z\,\mathbf e_z]\Delta x .
$$

Newman (2018, section 4.14) gives the two-dimensional dipole potential
and strength in equations (129) and (130). The strength includes both
the displaced area and the added-mass area. For a circle the doublet
density is $2S\mathbf v_\perp$. In the long-cylinder limit, the horizontal
diameter outside the cylinder gives upwash $V\alpha R^2/y^2$.
The vertical diameter gives sidewash $-V\beta R^2/z^2$.

Integrate on the full centre line with Gauss quadrature. Subdivide long
intervals near the targets. Transform the velocity to geometry axes.
Only the lateral and vertical components enter the onset. Exclude the
main wing and its joined surfaces. The entire leading edge of a tail
must be aft of the main root trailing edge. Check the strip faces in
each body's local axes. Split each strip between its leading and
trailing edges into triangles. At each axial station a triangle cuts
the section plane along a segment. If any point on such a segment
satisfies $(y/a)^2+[(z-z_c)/b]^2<1$, exclude the whole surface from
wash. This check includes crossings between lattice nodes. Contact
at the skin alone permits wash. Evaluate the field at exterior points.
The same rule applies to the [hinge moments](control_surfaces.md#hinge-moments)
of controls on these surfaces.

With $\delta\mathbf u_T$ the sum of these two-component perturbations,
the onset at a tail point is

$$
\mathbf U = V\mathbf d_\infty - \boldsymbol\Omega\times\mathbf r
            +\delta\mathbf u_T .
$$

The vortex lattice uses $-\mathbf U\cdot\mathbf n$ on the right-hand side.
Both numerical lifting lines use the onset at the three-quarter chord
in their section equations. The force calculation uses the local onset
at each bound vortex and surface leg. Add the direct body forces and
moments about the same reference point to these surface loads. Keep the
Trefftz plane calculation on the solved circulation. The body adds no
induced drag term. A change in tail circulation can change the drag.
Compute span efficiency from the surface lift before adding the direct
body lift,

$$
e=\frac{C_{L,\rm surfaces}^2}{\pi\,AR\,C_{D_i}} .
$$

### Mesh sensitivity near the body

The wash above a circular section changes sign across the span. A
coarse spanwise mesh can miss the downwash closest to the centre line.
The T-tail test in `tests/test_body_lattice.py` subtracts the tail lift
without the body from the tail lift with the body on each mesh. It
refines the mesh from 10 to 60 panels per semi-span. With a clearance
of 0.01 m above a cylinder of radius 0.2 m, the coarsest mesh gives
the opposite sign to the fine meshes. With a clearance of 0.2 m, the
sign is the same on all meshes. For both clearances the test requires
the changes from 40 to 60 and from 50 to 60 panels to stay below 0.1%
of the final increment. All three solvers meet this check without a
blend at the skin. Check convergence again for a different geometry.

## Slender bodies above a plane

### Reflection and tail flow

Let $\mathbf n$ be the unit ground normal toward the aircraft. The
plane has offset $d$ in m. Use the same plane as the vortex images,
including bank and sideslip. For a source point $\mathbf x$ in m, let

$$
R=I-2\mathbf n\mathbf n^T,\qquad
\mathbf x^*=\mathbf x-2(\mathbf n\cdot\mathbf x-d)\mathbf n,\qquad
s^*=s,\qquad \mathbf p^*=R\mathbf p .
$$

The source sign stays the same (Katz and Plotkin, section 6.8).
Equivalently, evaluate the real velocity at the reflected target and
reflect that velocity. At a wall point the sum is $(I+R)\mathbf u$.
Its normal component vanishes for each source and doublet separately.
Apply the transverse projection **after** reflection. The same exposed
tails receive the direct and reflected fields. The continuous wing
receives neither. The surface equations and the surface force integral
use the same plane. The hinge moments use the same plane and exposed-tail
selection. The section hinge onset speed evaluates the body wash with the
body model bound to the result plane. The chordwise bound-vortex force
adds the direct and reflected body wash to its onset. A surface that
crosses the body receives no direct or image wash in either mode.

### Image force and moment

The model uses the steady Lagally interaction of a slender body with
its image. Fortson (1974, pp. 29 to 35) gives the line approximation
and the force and moment of Cummins for sources and doublets. Use
the unperturbed line strengths above for the incident image. Let
$\mathbf u^*$ be its velocity in m/s on the real axis. In the sign
convention of this chapter, a doublet has the source upstream of the
sink along $\mathbf p$. Take the limit of the two source forces
$-\rho s\mathbf u^*$ as their separation tends to zero. The force
increment in N at a quadrature point is

$$
\delta\mathbf F=\rho\left[(\mathbf p\cdot\nabla)\mathbf u^*
                         -s\mathbf u^*\right].
$$

Differentiate the velocity kernel in the target coordinates. The
moment of the source pair includes the couple
$\rho\mathbf p\times\mathbf u^*$. The incident image also changes
the body dipole. Use Newman's dipole relation (2018, equations 128 to
130) with zero axial added mass in the slender limit. In local axes
the change in m$^4$/s is

$$
\delta\mathbf p=
  \operatorname{diag}(S,S+A_y,S+A_z)\,\mathbf u^*\,\Delta x .
$$

The image doublets contribute to $\mathbf u^*$ as well as the image
sources. For a long circular cylinder parallel to the plane, a
transverse velocity $v$ normal to the wall gives image upwash
$v R_b^2/(2H)^2$ at the axis. Here $R_b$ is radius and $H$ is axis
height in m. The first increase of transverse added mass per unit
length is $2\rho S R_b^2/(2H)^2$ in kg/m.

Transform the vectors to geometry axes. With the reference arm
$\mathbf r$ in m and the free stream $\mathbf U_\infty$ in m/s,
the increment in N m is

$$
\delta\mathbf M=\mathbf r\times\delta\mathbf F+
  \rho\left(\mathbf p\times\mathbf u^*
            +\delta\mathbf p\times\mathbf U_\infty\right).
$$

Sum these increments up to the effective base. The field uses the
full line, as in the free-air tail calculation. Add the increments
to the free-air force and moment only once. For a pitched body the
aft sections can be closer to the wall. Their suction gives a
nose-up moment. The dipole couples also change the pitching moment.
The body contributes no separate Trefftz drag.

### Suction in the far field

For a straight, closed body parallel to the ground at zero incidence
and zero rates, the doublets vanish. With $D=2H$, the normal force is

$$
F_n=-\frac{\rho V^2 D}{4\pi}
 \iint \frac{S'(x)S'(\xi)}{[D^2+(x-\xi)^2]^{3/2}}\,dx\,d\xi .
$$

The net source vanishes and $\int x S'(x)\,dx=-\mathcal V$.
Expand the denominator for $D\gg L$. The constant term cancels.
The integral of $(x-\xi)^2 S'(x)S'(\xi)$ is $-2\mathcal V^2$.
Thus the first nonzero term is attractive,

$$
F_n \sim -\frac{3\rho V^2\mathcal V^2}{4\pi(2H)^4}.
$$

For the bank limit, each section centre height and each component
of the ground normal depend linearly on the sine and cosine of bank
apart from the constant pivot height. Equate centre height to support
radius. Squaring and substituting the tangent of half the bank gives
a quartic. The first contact in either direction can occur even if
the skin clears the plane at both ends of the search interval.

## Assumptions and limits

Use slender bodies in steady incompressible potential flow with small
local angles, small slopes and small rate velocities relative to $V$.
Rates enter as a quasi-steady change of onset. The finite-length factor is
exact for a complete spheroid in uniform flow. Its use for another
profile, with rates, or with a prescribed separation station ahead of the
tail is an approximation.
The model excludes viscous cross-flow, base drag, a prediction of
afterbody separation, direct body wash on the wing, wing wash on the
body and interactions between bodies. Later stages will address Multhopp's wing-induced
flow factor and the effect of wing downwash at the tail on the body
cross-flow. The line field is singular on the axis. Treat
values near the body surface with caution. A warning flags fineness
below the smallest spheroid in the load checks or a ratio above the
largest one in the carry-over check. The ratio uses the maximum width
divided by the full geometric wing span. The checks do not set a new
trust penalty.

The wall calculation retains one reflection. It omits repeated
scattering, the pressure in a narrow gap and viscous effects. Use
it where the image velocity varies little across a section. Wang
(2005, section IV) treats the close-wall problem for bodies of
revolution with a different inner solution. The first image cannot
give that contact limit. The suction asymptote requires a closed
body. Treat the correction for a blunt or truncated body as an
estimate. It does not include a base wake.

## Implementation and verification

`ventorum.bodies.geometry` defines `SlenderBody` and checks the inputs.
`ventorum.bodies.aerodynamics` computes the isolated loads and diagnostic
velocities. `ventorum.bodies.lattice` supplies the tail flow and adds
each body's loads. `ventorum.bodies.ground` evaluates the interaction.
`tests/test_body_ground.py` checks the wall condition, the analytic
spheroid source integral, the far-field suction and pitch moment,
the force and moment up to separation, the finite cylinder image,
the tail equations, the free-air drag limit and ground strikes.
`tests/test_body_lattice.py` checks the free-air
solutions, including the two carry-over bands and the finite line field.
`ventorum.gpu.bodies` evaluates the same Munk momentum and the line field
of Katz and Plotkin in PyTorch. The host selects the exposed surfaces
and the quadrature intervals. The GPU computes the strengths and sums
the transverse velocities for each flight condition. In ground effect the
same code adds the image wash and the image loads of the first reflection,
with the plane of each case as a tensor. A batch uses the plane of its nearest
case for the host quadrature and the clearance check; the other cases are only
over-refined. The body terms stay in float64;
the lattice system uses the selected precision. The lattice uses
this wash at the control and force points and at the strip stations for
the local dynamic pressure and angle. The solver adds the isolated forces
and moments after it computes the surface drag and span efficiency.

The discrete adjoint differentiates the source and doublet field at
the moving targets. The wash enters both the circulation residual and
the surface loads. The isolated loads depend directly on the flight
condition. In ground effect the image terms also depend on the height,
the attitude and the bank through the plane, and the adjoint keeps these
derivatives. The body stations, exposure tests and quadrature subdivision
stay fixed during differentiation. The clearance is a validity check at
the fixed geometry: it raises on a strike and has no derivative in a
valid case. The derivative applies while the
same surfaces receive wash. The wake core radii use the shared
trailing-edge node rule of the load code, including the equal-width
derivative at a shared node. `tests/test_body_tensors.py` compares the
GPU and CPU solutions and checks derivatives by finite differences.

For an independent free-air sum with reference values already set, use

```python
from ventorum.bodies import isolated_loads

loads = [
    isolated_loads(body, condition, aircraft.S_ref, aircraft.b_ref,
                   aircraft.c_ref, aircraft.moment_reference())
    for body in aircraft.bodies
]
```

`tests/test_bodies.py` checks the geometry, copies, JSON, clearance and
body-free results. `tests/test_slender_body.py` compares the loads with
the closed forms, including the independent spheroid coefficients in
`ventorum.reference.analytic3d`. It also checks the factor limits, the
cylinder upwash and wall images. These tests check the equations. They
do not establish accuracy against experiments.

## References

- M. M. Munk (1924). *The Aerodynamic Forces on Airship Hulls*. [NACA Report 184](https://ntrs.nasa.gov/citations/19930091249).
- H. Lamb (1932). *Hydrodynamics*, sixth edition, articles 105 and 114. Cambridge University Press.
- H. Multhopp (1942). *Aerodynamics of the Fuselage*. [NACA TM 1036](https://ntrs.nasa.gov/citations/20000004246).
- R. T. Jones (1946). *Properties of Low-Aspect-Ratio Pointed Wings at Speeds Below and Above the Speed of Sound*. NACA Report 835.
- J. R. Spreiter (1950). *The Aerodynamic Forces on Slender Plane- and Cruciform-Wing and Body Combinations*. [NACA Report 962](https://ntrs.nasa.gov/citations/19930092025).
- H. J. Allen and E. W. Perkins (1951). *A Study of Effects of Viscosity on Flow Over Slender Inclined Bodies of Revolution*. [NACA Report 1048](https://ntrs.nasa.gov/citations/19930090962).
- L. H. Jorgensen (1977). *Prediction of Static Aerodynamic Characteristics for Slender Bodies Alone and with Lifting Surfaces to Very High Angles of Attack*. [NASA TR R-474](https://ntrs.nasa.gov/api/citations/19770026166/downloads/19770026166.pdf#page=16).
- W. C. Pitts, J. N. Nielsen and G. E. Kaattari (1957). *Lift and Center of Pressure of Wing-Body-Tail Combinations at Subsonic, Transonic, and Supersonic Speeds*. [NACA Report 1307](https://ntrs.nasa.gov/citations/19930091008).
- J. N. Newman (1965). *The Force and Moment on a Slender Body of Revolution Moving Near a Wall*. DTMB Report 2127.
- R. M. Fortson III (1974). [*Interaction Forces Between Ships*](https://upload.wikimedia.org/wikipedia/commons/0/07/Interaction_forces_between_ships._%28IA_interactionforce00fort%29.pdf). MIT, sections 2.1 and 2.2. Includes the equations of W. E. Cummins (1953).
- Q. X. Wang (2005). [*Analyses of a slender body moving near a curved ground*](https://doi.org/10.1063/1.2034867). Physics of Fluids 17, 097102.
- J. N. Newman (2018). [*Marine Hydrodynamics*](https://mitpress.mit.edu/9780262534826/marine-hydrodynamics/), 40th anniversary edition, sections 4.14 and 4.15. MIT Press.
- J. Katz and A. Plotkin (2001). [*Low-Speed Aerodynamics*](https://doi.org/10.1017/CBO9780511810329), second edition. Cambridge University Press.
