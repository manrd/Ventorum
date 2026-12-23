# Slender bodies

## Model

A slender body displaces air as the stream passes each section. The
transverse momentum increases along an expanding nose and decreases along a
contracting tail. On a closed body the two forces cancel. Their separation
gives a pitching or yawing moment. This is the Munk moment.

`ventorum.bodies.isolated_loads` gives the contribution of **one body in
free air**. It is the Munk moment with Multhopp's elliptic-section
weighting. The vortex lattice and both numerical lifting lines add this
load for each body in `Aircraft.bodies`. They also add the
[load of the body in the field of the lifting surfaces](#load-of-the-body-in-the-field-of-the-surfaces),
and they apply body wash to separate tails clear of the body. In ground
effect they include the first image of each body and the images of the
vortices. See [how to add a body](../user/how_to_bodies.md).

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
\mathbf F=\mathbf P_B,\qquad
\mathbf M=\mathbf r_B\times\mathbf P_B
          -\int_0^B\frac{d\mathbf r}{dx}\times\mathbf P\,dx .
$$

The integral starts at the nose. $B$ is the effective base. There is no
transverse momentum ahead of the nose, so the nose gives no end term, also
if it is [blunt](#blunt-nose). By default the effective base is the
geometric tail. Set `separation_x` in local m to end the integral earlier.
This input prescribes a separation station. The model does not predict it.
Simpson integration on each interval is exact for the cubic momentum. A
change in camber slope uses the slope on each side of the joint.

### Uniform flow and the finite length

For a circular body with a pointed nose, constant incidence and zero
rates, let $S_B$ be the area at the effective base and $\mathcal V_B$
the volume ahead of it. With $Q=\rho V^2/2$ in N/m$^2$, the slender
limit is

$$
F_z=2Q S_B\alpha,\qquad
M_y=2Q\alpha\left[\mathcal V_B-(x_B-x_{\rm ref})S_B\right].
$$

A cone has $\mathcal V_B=S_B L/3$. In this limit its centre of pressure is
$2L/3$ aft of the apex. A closed body has $S_B=0$, so the moment is
independent of the reference point in uniform flow.

For a complete prolate spheroid use Lamb's axial and transverse integrals
$\alpha_0,\beta_0$. Define $k_1=\alpha_0/(2-\alpha_0)$ and
$k_2=\beta_0/(2-\beta_0)$. The finite-body couple has the factor
$k_2-k_1$. The slopes in rad$^{-1}$ are

$$
C_{m_\alpha}=\frac{2(k_2-k_1)\mathcal V}{S_{\rm ref}c_{\rm ref}},\qquad
C_{n_\beta}=-\frac{2(k_2-k_1)\mathcal V}{S_{\rm ref}b_{\rm ref}} .
$$

The factor vanishes for a sphere and tends to unity in the slender limit.
A round body of any profile uses the factor of the spheroid with the
fineness $f$ of the complete body.

The factor is exact for a closed spheroid. For another closed body it is
an estimate. The table gives the moment of round bodies in uniform flow
divided by the slender limit. The 3D panel method has no slender-body
assumption. The first body is a spheroid, so its difference is the mesh
error of the panel method.

:::{include} ../_measured.inc
:start-after: <!-- body-length-factor:start -->
:end-before: <!-- body-length-factor:end -->
:::

Below the fineness one the factor is negative: the moment of an oblate
spheroid has the opposite sign.

#### Elliptic sections

An ellipsoid with the semi-axes $L/2$, $a$ and $b$ has the transverse
factor $k_y$ for a stream along its width and $k_z$ for a stream along its
height (Lamb, article 114). Its couple in pitch is
$2Q\alpha(k_z-k_1)\mathcal V$. The slender couple is
$2Q\alpha\int A_z\,dx=2Q\alpha\,(a/b)\,\mathcal V$. The ratio of the two is
the factor of the couple in pitch. The same ratio gives the factor in yaw:

$$
\kappa_z=(k_z-k_1)\,\frac ba,\qquad
\kappa_y=(k_y-k_1)\,\frac ab .
$$

A body with elliptic sections uses the ellipsoid with its length, its
largest width and its largest height. The slender couple keeps the square
of the local width in pitch and of the local height in yaw. So the moment
is exact for a closed ellipsoid. It also has the correct slender limit when
the shape of the section changes along the body. Both factors of a round
body are $k_2-k_1$.

The table compares the factors with the 3D panel method, as above. The
bodies are eight widths long, with an elliptic nose and an elliptic tail of
two widths each. The height changes from the nose to the tail:

:::{include} ../_measured.inc
:start-after: <!-- body-section-factor:start -->
:end-before: <!-- body-section-factor:end -->
:::

### Open ends

At an open end the flow leaves the body at the rim, and dead water with a
constant pressure is behind the end. So the end face gives no transverse
force and no moment. `separation_x` sets the same condition at a station
ahead of the tail. The force $\mathbf F$ is the flux of transverse momentum
at this station. Far from the nose the cross flow at the station is the
two-dimensional flow about the section, also if the body is not slender. So
the force has the slender limit, without a factor.

The finite length changes the couple. Let $\mathbf r_m$ be the arm from the
reference point to the centre of the section at half the length of the
complete body. Let $\mathbf M_m$ be the slender moment about this point.
Multiply its component about the local $y$ axis by $\kappa_z$ and the two
other components by $\kappa_y$. With this product $\mathbf M_m'$, the moment
about the reference point is

$$
\mathbf M=\mathbf M_m'+\mathbf r_m\times\mathbf F .
$$

A closed body has no force, so this point has no effect there. For a body
with an open end, the middle of the body is a choice. It has no derivation:
the comparison below tests it. The same rule holds for an end that is an
edge, such as a flat tail with a width and no height. Its force is that of a
slender wing with this trailing edge (Jones 1946).

Allen and Perkins (1951, equation 2) give the linear potential cross force
per unit length. Jorgensen (1977, equation 2.1) writes this force with the
factor $k_2-k_1$, and then takes the value one.

### Blunt nose

A first station with a size is a solid front face, or an edge if its width
or its height is zero. It is not an open end: the air ahead of the body has
no transverse momentum. So $\mathbf P$ starts at this station in one step,
and the step is a force on the face and its rim. The lift does not depend on
the size of the face. A closed body with a blunt nose has no lift. The loads
are the limit for a very short pointed nose in front of the face.

The flow of the model stays on the skin behind the face. At a sharp rim a
real flow separates and attaches again on the side of the body (see
[blunt ends in the 3D panel method](../user/how_to_panel3d.md#slender-bodies)).
The model does not have this separation.

### Comparison with a boundary solution

`validation/open_end.py` compares these rules with a boundary solution for
round bodies, which has no slender-body assumption. The solution has sources
on the skin (Hess and Martin 1974, the base method). A long cylinder with the
section of the end is the model of the dead water. The table gives the lift
of the solution divided by the slender limit $2QS_B\alpha$. The moments are
the slopes of the moment coefficient about the middle of the body, with the
largest section area and the length of the body. The first row is a closed
spheroid, so its difference is the error of the solution. The last three
bodies have a flat front face.

:::{include} ../_measured.inc
:start-after: <!-- body-open-end:start -->
:end-before: <!-- body-open-end:end -->
:::

The lift is nearer to the slender limit than to $k_2-k_1$ times this limit
for each body. It is close to the slender limit if a cylinder is ahead of the
end. A tail that becomes thinner toward the end gives more lift. A cone with
its base as the end gives less lift, and its moment has the largest error. A
front face does not change the lift. The moment of a cylinder with a flat
front is too large: the lift is not on the face, but a part of the diameter
behind it.

### Coefficients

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

### Load of the body in the field of the surfaces

The vortices of the lifting surfaces give an upwash $w$ in m/s on the body
axis, normal to the axis. Ahead of a wing with positive lift, the upwash
increases the incidence of the nose. Behind the wing, the downwash
decreases the incidence of the tail. The pressure field of the wing also
acts on the volume of the body. `ventorum.bodies.induced` gives the load of
these effects. `details["body_induced_loads"]` has one record per body.

#### The two terms

To first order in $w/V$, the load per unit length in N/m, up positive, is

$$
\frac{dF}{dx}=\rho V\left[(k_2-k_1)\frac{d(Sw)}{dx}
               +(1+k_1)\,S\,\frac{dw}{dx}\right].
$$

The first term is the momentum of the added mass. With the slender factor
one in place of $k_2-k_1$ it is equation (3.3) of Multhopp (1942). The
second term is a buoyancy. The pressure gradient of the wing field
accelerates the air normal to the axis by $V\,dw/dx$, and the body
displaces the volume $S\,dx$. Multhopp does not have this term. $k_1$ and
$k_2$ are Lamb's factors of the complete body. A body with elliptic
sections uses the ellipsoid with its length, width and height: the factor
for a stream along the height replaces $k_2$.

Integration by parts removes the derivatives of $w$. For a closed body

$$
F=-\rho V\int w\,(1+k_1)\,S'\,dx,\qquad
M(x_P)=\rho V\int w\left[(1+k_2)\,S+(1+k_1)(x-x_P)\,S'\right]dx .
$$

An open end or `separation_x` adds the end terms of this integration. A
blunt nose has no term of the added mass, because there is no momentum ahead
of it. Its face with the area $S_0$ is a step of $S$. So it adds
$-\rho V w_0(1+k_1)S_0$ to $F$ and the moment of this force to $M(x_P)$, with
the upwash $w_0$ at the face. A constant upwash gives a closed body no force
and the couple $\rho V w(k_2-k_1)\mathcal V$, as for the isolated body. If the shape of the
section changes along the body, $\kappa_z A_z$ replaces $(k_2-k_1)S$ in the
first term and in the moment: the square of the local width sets the added
mass, as for the isolated body. There is one difference from the isolated
load. At an open end this load keeps the factor $k_2-k_1$ on the force in a
constant upwash, and the [isolated load](#open-ends) has the factor one.
Lagally's theorem gives the same form, with the density $(1+k_1)S'$ of the sources and the
density $(1+k_2)S$ of the doublets on the axis. So the form also holds for
a vortex near the skin, where $w$ changes quickly along the body. Only the
two densities are approximate for a body that is not a spheroid.

#### The covered strips

A wing that passes through a body has strips inside it. Their bound
vortices cross the axis, and their field is singular there. But the flow
outside the body does not depend on the path of a vortex line inside the
body or on its skin. So cut each chordwise row of the lattice at the skin,
and lead the covered part of its bound vortex around the section on the
skin. For a round body and a row of circulation $\Gamma$ in m$^2$/s that
leaves the skin at $(x_j,\pm y_j,z_j)$, with $R_j^2=y_j^2+z_j^2$, the
wrapped vortex gives the regular field

$$
w_j(x)=-\frac{\Gamma\,y_j\,(x-x_j)}
              {2\pi\left[(x-x_j)^2+R_j^2\right]^{3/2}} .
$$

The stream along the skin crosses the wrapped vortex. The Kutta and
Joukowski force is normal to the skin,

$$
F_j=2\rho V\,\Gamma\,y_j\,\frac{1+k_1}{1+R'^2},
$$

and its line of action meets the axis at $x_j+R_jR'$. For an elliptic
section the module integrates the same laws along the ellipse. The only
length in this treatment is the local size of the section. There is no
cutoff length and no fitted constant.

#### The couple of a surface that crosses the body

The covered strips of the lattice already carry the lift of the body (see
[Carry-over lift](#carry-over-lift)). So a surface that crosses the body
must not add a force. But the strips carry this lift at their bound
vortices, near the quarter chord, and this gives the wrong moment. The
result needs a couple. Let $M(x_P)$ be the moment of the model in the field
of the exposed and the wrapped vortices, with the forces $F_j$. Let
$M_c(x_P)$ be the moment of the lift of the covered strips. Then the
lattice adds

$$
\Delta M=K\,M(x_P)-M_c(x_P),\qquad K=K_{W(B)}(t_P).
$$

$P$ is the point where the quarter-chord line of the surface leaves the
skin. $t_P$ is the half width of the body section at $P$ divided by the
semi-span of the surface. Joined surfaces are one surface: a wing with a
break has the semi-span of the complete wing. The couple does not depend on
the moment reference point. It is zero at zero circulation, and it is
finite for a twisted wing at zero lift.

The factor $K$ is necessary because the wing of the lattice receives no
body wash. A wing beside a body is in the upwash of the body, so its
circulation is higher. $K_{W(B)}$ is the published ratio of the lift of the
exposed wing with the body to its lift alone. Here it scales the moment.
This use is an approximation, not a derivation. The comparison below tests
it.

#### A surface that clears the body

A T-tail or a canard above the body has no covered strips, and the lattice
has no lift of the body for it. The body then gets the component of $F$ in
the lift direction and the moment $M$, with $K=1$. This force is a part of
$C_L$. It is not in the span loads or in the span efficiency.

A fin or a pylon can hold such a surface and pass through the body. The
covered strips of a vertical surface have no lateral width, so they do not
carry the lift of the body. Thus a tail plane on a fin and a wing on a pylon
clear the body, although the lattice joins them to a surface in the body.
Here a surface is vertical if its inclination from the lateral direction of
the body is 60 deg or more. At about this inclination, the force of the
outer panels of a gull wing on the body changes from up (a wing beside the
body) to down (a wing above the body). A fin in the plane of the body axis
gives no upwash on the axis, so it adds no load.

#### Fins beside the body axis

Twin fins with their roots in the body carry circulation because of their
cant, or because of the tail plane that they hold. The covered parts of their
vortices go around the body on its skin, from one fin to the other. So the
body between the fins has lift. The covered strips of the fins are beside
this part and do not span it. Thus the lattice adds the force and the moment
of the model minus those of the covered strips, with $K=1$:

$$
\Delta F=F-L_c,\qquad \Delta M(x_P)=M(x_P)-M_c(x_P).
$$

$L_c$ is the lift of the covered strips. It is zero for a fin without cant.
This rule applies to each vertical surface with all of its covered strips on
one side of the body axis. The covered strips of a V-tail with its root on
the axis meet there and span the body, so a V-tail keeps the couple of a wing
at each inclination.

The comparison below has no vertical surface, and a trust note names each fin
beside the axis. Two surfaces with separate roots in the body and an
inclination below 60 deg are a wing with a gap. The lattice has no lift in
the gap, and the body does not get the missing force. So the load of such
surfaces has a step at 60 deg.

#### A surface at an end of the body

If an end of the body is inside the chord of a wing, a tail plane or a
canard, only a part of the chord has covered strips. Let $e$ be the part of
the chord at the body axis that is ahead of the nose or behind the tail. The
covered strips carry the lift of the body for the other part. So the lattice
adds the part $e$ of the force that they do not carry, at the point $P$, and
the factor $K$ decreases with $e$:

$$
\Delta F=e\,(K_eF-L_c),\qquad \Delta M(x_P)=K_eM(x_P)-M_c(x_P),\qquad
K_e=1+(1-e)(K-1).
$$

A wing that passes through the body has $e=0$ and gives a couple only. A
surface that just leaves the body has $e=1$ and no covered strips, so it has
the load of a surface that clears the body. The load has no step between the
two. The weight $e$ is a choice, and the comparison has no such surface: the
trust note names an end of the body inside the chord. If the quarter-chord
line is beyond the end, $K$ uses the section of this end.

A tail plane that clears the body also starts to receive the
[body wash](#body-wash-on-the-tail). The step of its own lift at this place
stays.

#### Ground effect and lateral flow

With a ground plane, the upwash contains the field of the images of all
vortices. Mirror each axis station in the plane, evaluate the field of the
real vortices there, and mirror the velocity. The rays of the wake are
parallel to the plane. The covered part of an image vortex stays straight:
it is far from the axis.

The model has the vertical part only. The side force, the rolling moment
and the yawing moment of the bodies do not contain the field of the
surfaces.

#### Implementation

Each term is linear in the circulation. So one row of coefficients per body
gives the load of every case. In free air the wake rays run along the body
axis, and the row depends on the geometry only. In ground effect it also
depends on the plane. The geometry cache keeps the rows, so sweeps and
batches do not calculate them again. The integrals use 60 cosine-spaced
cells and one more cell edge at each joint of the body.

Some vortices come close to the axis, where their field is singular. A
straight leg of the lattice can run inside the body where the body becomes
wider aft of the surface, or if the nose of the body is inside the chord. In
the flow the body moves this vortex outward to its skin. If the body has an
open end or a blunt nose, a bound vortex can pass close to the centre of this
end face, where the end terms use the upwash. These vortices have the section
as a core: at the fraction $s<1$ of the section radius, the upwash has the
factor $s^2$, as in a vortex with a constant vorticity. At an end that is an
edge, such as a flat tail, a vortex around the body comes down to the axis
too. The radius of its core is the half width of this end minus its half
height, so a round end needs no core. The core of the other vortices at an
end face has at least this radius: a thin end tends to an edge. So the load
is finite for each place of the surface, and it converges with the spanwise
mesh.

A swept row can leave the body through an end face. Let $s<1$ be the distance
of this point from the centre of the face, divided by the radius of the
section in this direction. A vortex on the face can go out to the rim
and then around the section, or straight to the plane of the body axis. The
part $s^2$ takes the first path, and the part $1-s^2$ the second one. The
vortex on the face has the force of the stream $(1+k_1)V$, because the
covered strip has its lift there. So the load has no step when a row moves
from the skin over the rim to the centre of the face, and then behind the
end.

### Comparison with a panel model of the junction

`validation/body_field.py` solves wing-body layouts with the vortex
lattice. It compares the slope of the complete moment of the body, $KM$,
with a panel model of the closed wing-body junction. The panel values are
the pressure moment on the body with the wing minus the moment on the body
alone. They come from three meshes and their Richardson extrapolation (two
meshes in ground effect). The file `validation/body_field_panel.json` has
the geometry of each layout, the panel values and the panel counts. The
program that makes the panel mesh of the junction is not in this
repository.

:::{include} ../_measured.inc
:start-after: <!-- body-field:start -->
:end-before: <!-- body-field:end -->
:::

The layouts of the first seven rows were used to choose the factor $K$. The
random layouts, the elliptic sections and the surfaces near the tail had no
part in this choice. On the random layouts the moment is too weak in the
mean: these moments are nose down, and the mean error is positive.

:::{include} ../_measured.inc
:start-after: <!-- body-field-ground:start -->
:end-before: <!-- body-field-ground:end -->
:::

The 3D panel solver of the repository accepts a body that is clear of all
surfaces. So the script also compares the load of a body below a plain wing
and below a plain tail. The table gives the slopes in rad$^{-1}$ of the lift
and the moment that the body has in the field of the surface:

:::{include} ../_measured.inc
:start-after: <!-- body-field-clear:start -->
:end-before: <!-- body-field-clear:end -->
:::

The lift is negative: the upwash ahead of the surface acts on the growing
sections of the nose, and the downwash behind it acts on the shrinking
sections of the tail.

The [trust notes](trust_score.md#slender-bodies-in-the-lattice-solvers)
give the range of these layouts and name each value outside it.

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
Rates enter as a quasi-steady change of onset. The finite-length factors are
exact for a complete ellipsoid in uniform flow. Their use for another
profile, with rates, or for a body with an open end or a separation
station is an approximation. The force at an open end needs a body behind
the nose: directly behind a short nose, the slender limit gives too much
lift. The flow is attached, also behind the rim of a blunt nose.
The model excludes viscous cross-flow, base drag, a prediction of
afterbody separation, direct body wash on the wing and interactions
between bodies. The field of the lifting surfaces acts on the vertical
force and the pitching moment of the body only. The limits of this part are
the range of the [comparison](#comparison-with-a-panel-model-of-the-junction): round bodies
or sections near round, one body on the plane of symmetry, and a wing that
passes through the body near its axis. The comparison has no wing of low
aspect ratio. The panel model cannot give a value for a wing that only
touches the body. The line field is singular on the axis. Treat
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
velocities. `ventorum.bodies.induced` gives the coefficients of the load in
the field of the surfaces. `ventorum.bodies.lattice` supplies the tail flow
and adds each body's loads. `ventorum.bodies.ground` evaluates the
interaction with the ground.
`tests/test_body_ground.py` checks the wall condition, the analytic
spheroid source integral, the far-field suction and pitch moment,
the force and moment up to separation, the finite cylinder image,
the tail equations, the free-air drag limit and ground strikes.
`tests/test_body_lattice.py` checks the free-air
solutions, including the two carry-over bands and the finite line field.
`tests/test_body_induced.py` checks the coefficients of the load in the
field of the surfaces: the constant upwash, the field of the vortices and
of their ground images against the reference kernels of the lattice, the
wrapped vortex against closed forms, elliptic sections, the mesh, the
symmetry, and values of a separate program.
`ventorum.gpu.bodies` evaluates the same Munk momentum and the line field
of Katz and Plotkin in PyTorch. The host selects the exposed surfaces
and the quadrature intervals. The GPU computes the strengths and sums
the transverse velocities for each flight condition. In ground effect the
same code adds the image wash and the image loads of the first reflection,
with the plane of each case as a tensor. A batch uses the plane of its nearest
case for the host quadrature and the clearance check; the other cases are only
over-refined. The host calculates the coefficients of the load in the field
of the surfaces, and the GPU multiplies them with the circulation of each
case. The body terms stay in float64;
the lattice system uses the selected precision. The lattice uses
this wash at the control and force points and at the strip stations for
the local dynamic pressure and angle. The solver adds the isolated forces
and moments after it computes the surface drag and span efficiency.

The discrete adjoint differentiates the source and doublet field at
the moving targets. The wash enters both the circulation residual and
the surface loads. The isolated loads depend directly on the flight
condition. In ground effect the image terms also depend on the height,
the attitude and the bank through the plane, and the adjoint keeps these
derivatives, also those of the load in the field of the surfaces. The nodes
of a surface move its vortices and its skin points, and so they change the
coefficients of this load. The adjoint does not have this derivative. It
refuses the node gradients of the outputs that contain the load: $C_m$,
$C_L$ if a surface clears a body, and the rolling moment in wind axes with
sideslip. The body stations, exposure tests and quadrature subdivision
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
the closed forms, including the ellipsoid coefficients in
`ventorum.reference.analytic3d`. It also checks the factor limits, the open
ends, the blunt noses, elliptic sections against the 3D panel method, the
cylinder upwash and wall images. `tests/test_open_end_validation.py` checks
the boundary solution of the open ends and of the blunt noses. These tests
check the equations. They do not establish accuracy against experiments.

## References

- M. M. Munk (1924). *The Aerodynamic Forces on Airship Hulls*. [NACA Report 184](https://ntrs.nasa.gov/citations/19930091249).
- H. Lamb (1932). *Hydrodynamics*, sixth edition, articles 105 and 114. Cambridge University Press.
- H. Multhopp (1942). *Aerodynamics of the Fuselage*. [NACA TM 1036](https://ntrs.nasa.gov/citations/20000004246).
- R. T. Jones (1946). *Properties of Low-Aspect-Ratio Pointed Wings at Speeds Below and Above the Speed of Sound*. NACA Report 835.
- J. R. Spreiter (1950). *The Aerodynamic Forces on Slender Plane- and Cruciform-Wing and Body Combinations*. [NACA Report 962](https://ntrs.nasa.gov/citations/19930092025).
- H. J. Allen and E. W. Perkins (1951). *A Study of Effects of Viscosity on Flow Over Slender Inclined Bodies of Revolution*. [NACA Report 1048](https://ntrs.nasa.gov/citations/19930090962).
- L. H. Jorgensen (1977). *Prediction of Static Aerodynamic Characteristics for Slender Bodies Alone and with Lifting Surfaces to Very High Angles of Attack*. [NASA TR R-474](https://ntrs.nasa.gov/api/citations/19770026166/downloads/19770026166.pdf#page=16).
- J. L. Hess and R. P. Martin (1974). *Improved Solution for Potential Flow about Arbitrary Axisymmetric Bodies by the Use of a Higher-Order Surface Source Method. Part 1: Theory and Results*. [NASA CR-134694](https://ntrs.nasa.gov/citations/19740025678).
- W. C. Pitts, J. N. Nielsen and G. E. Kaattari (1957). *Lift and Center of Pressure of Wing-Body-Tail Combinations at Subsonic, Transonic, and Supersonic Speeds*. [NACA Report 1307](https://ntrs.nasa.gov/citations/19930091008).
- J. N. Newman (1965). *The Force and Moment on a Slender Body of Revolution Moving Near a Wall*. DTMB Report 2127.
- R. M. Fortson III (1974). [*Interaction Forces Between Ships*](https://upload.wikimedia.org/wikipedia/commons/0/07/Interaction_forces_between_ships._%28IA_interactionforce00fort%29.pdf). MIT, sections 2.1 and 2.2. Includes the equations of W. E. Cummins (1953).
- Q. X. Wang (2005). [*Analyses of a slender body moving near a curved ground*](https://doi.org/10.1063/1.2034867). Physics of Fluids 17, 097102.
- J. N. Newman (2018). [*Marine Hydrodynamics*](https://mitpress.mit.edu/9780262534826/marine-hydrodynamics/), 40th anniversary edition, sections 4.14 and 4.15. MIT Press.
- J. Katz and A. Plotkin (2001). [*Low-Speed Aerodynamics*](https://doi.org/10.1017/CBO9780511810329), second edition. Cambridge University Press.
