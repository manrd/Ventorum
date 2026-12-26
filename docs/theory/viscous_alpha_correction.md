# Viscous alpha-correction coupling

This page describes the first viscous variant (V1) of the lattice solvers: an angle-of-attack correction (decambering) that couples the vortex-lattice method or the linear lifting line with 2D section polars. The code is `ventorum.viscous.alpha_correction.solve_viscous`.

## Overview

The inviscid solvers give linear lift curves and no stall. By default the
coupling gives each spanwise strip $j$ one correction angle $\delta_j$ [rad].
It changes the right-hand side of the strip by a uniform change in its
section angle of attack. The coupling matches the lift of each strip to
the target from its section polar. With at least two panels along the
chord, the vortex lattice can also match the quarter-chord moment of
the equivalent 2D section. The finite wing keeps the moment of its
vortex forces. Both models keep the same system matrix.

To keep the default one-variable forces and change only the section couple, use
`decambering="fixed_lift"` with `model="panel3d"`, `"vlm"` or `"llt"`.
This option uses the polar moment at the lift that the strip carries.
The panel option `"moment_only"` uses the inviscid section angle instead.
The default remains `"one_variable"`.

## Published sources

1. J. B. Tseng and C. E. Lan, NASA TP-2828, 1988: alpha-reduction coupling of a vortex lattice with section data.
2. C. P. van Dam, J. C. Vander Kam and P. C. Paris, "Design-Oriented High-Lift Methodology for General Aviation and Civil Transport Aircraft", *Journal of Aircraft*, 38(6), 2001, pp. 1076-1084.
3. S. Gallay and E. Laurendeau, [Nonlinear Generalized Lifting-Line Coupling Algorithms for Pre/Poststall Flows](https://doi.org/10.2514/1.J053530), *AIAA Journal*, 53(7), 2015, pp. 1784-1792.
4. R. Mukherjee and A. Gopalarathnam, ["Poststall Prediction of Multiple-Lifting-Surface Configurations Using a Decambering Approach"](https://doi.org/10.2514/1.15149), *Journal of Aircraft*, 43(3), 2006, pp. 660-668 (origin of the decambering method).
5. H. Glauert, "Theoretical Relationships for an Aerofoil with Hinged Flap", ARC R&M 1095, 1927 (thin-airfoil flap shift); H. Glauert, *The Elements of Aerofoil and Airscrew Theory*, Cambridge University Press, 1926 (thin-airfoil theory, flap effectiveness).
6. J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001 (discrete vortex method, method of images).
7. ISO 2533:1975, Standard Atmosphere (dynamic viscosity of air at sea level).
8. C. Coulliette and A. Plotkin, ["Aerofoil ground effect revisited"](https://www.cambridge.org/core/journals/aeronautical-journal/article/abs/aerofoil-ground-effectrevisited/561E5C4DD13ED87435EF7B438859EE20), *The Aeronautical Journal* 100, 1996 (the surface pressure lift of a section in ground effect, eq. 30, and its difference from the circulation lift).
9. R. P. Brent, *Algorithms for Minimization without Derivatives*, Prentice-Hall, 1973, chapter 4 (bracketed root finder; the inversion of the 2D ground pitch curve of the thick-surface coupling).
10. R. Mukherjee, A. Gopalarathnam and S. Kim, [AIAA Paper 2003-1097](https://ntrs.nasa.gov/citations/20040085758), 2003, Eq. 10 and the paragraph that follows it (the section angle and the single-variable rule).
11. K. F. Stadlberger, [Modelling and Performance Aspects of Coanda Flap Systems](https://mediatum.ub.tum.de/?id=1307255), doctoral dissertation, Technical University of Munich, 2016, mediaTUM 1307255, Sec. 3.5.2 (finite-wing correction).
12. E. O. Tuck, [Some accurate solutions of the lifting surface integral equation](https://doi.org/10.1017/S0334270000009097), *J. Austral. Math. Soc. Ser. B* 35, 1993, pp. 127-144, Secs. 1 and 5 (free-tip loading).
13. F. Wu, A. Gopalarathnam and S. Kim, [Post-Stall Aerodynamic Modeling and Gain-Scheduled Control Design](https://ntrs.nasa.gov/citations/20050207439), AIAA 2005-6169, NASA NTRS 20050207439, pp. 2-3, Fig. 2 (trajectory residual and stall tags).
14. V. Proulx-Cabana, M. T. Nguyen, S. Prothin, G. Michon and E. Laurendeau, [A Hybrid Non-Linear Unsteady Vortex Lattice-Vortex Particle Method for Rotor Blades Aerodynamic Simulations](https://doi.org/10.3390/fluids7020081), *Fluids* 7(2), 81, 2022, sections 2.1 and 2.7 (collocation points at three quarters of the panel chord; the modified alpha method).
15. E. L. Allgower and K. Georg, *Numerical Continuation Methods: An Introduction*, Springer, 1990 (the continuation of the 3D panel coupling past the ends of the polar tables).
16. L. Grippo, F. Lampariello and S. Lucidi, "A nonmonotone line search technique for Newton's method", *SIAM Journal on Numerical Analysis* 23(4), 1986, pp. 707-716 (the restarts of the vortex-lattice coupling past the stall).

## Section plane of a strip

The section plane of strip $j$ holds its chord direction $\mathbf{c}_j$ and its normal $\mathbf{n}_j$. Its span axis is the unit vector $\mathbf{e}_j = \mathbf{n}_j \times \mathbf{c}_j$, normal to the section plane: $+y$ for a planar strip, $(0, \cos\Gamma, \sin\Gamma)$ for a strip with the dihedral $\Gamma$, $+z$ for a vertical fin. The 2D section relation of a strip (below) is a 2D problem in this plane, and its section angle of attack is the angle of the in-plane onset from the chord towards the normal.

The unit free-stream direction $\mathbf{d}(\alpha, \beta)$ has the in-plane part $\mathbf{d}_{p,j} = \mathbf{d} - (\mathbf{d} \cdot \mathbf{e}_j)\,\mathbf{e}_j$. A change of the section angle turns $\mathbf{d}_{p,j}$ about $\mathbf{e}_j$; the spanwise part does not change. Per radian the onset changes by

$$\mathbf{u}_j = \mathbf{d}_{p,j} \times \mathbf{e}_j .$$

The norm of $\mathbf{u}_j$ is that of $\mathbf{d}_{p,j}$, and $\mathbf{u}_j$ lies in the section plane, normal to the in-plane onset: $\mathbf{l}_j = \mathbf{u}_j / |\mathbf{u}_j|$ is the section lift direction. For a planar strip, $\mathbf{e}_j = +y$ and $\mathbf{u}_j = \partial \mathbf{d}/\partial \alpha = \cos\beta\,(-\sin\alpha, 0, \cos\alpha)$: the correction is a change of the angle of attack, as before. For a strip with dihedral, $\mathbf{n}_j \cdot \partial \mathbf{d}/\partial \alpha$ is only $\cos\Gamma$ times $\mathbf{n}_j \cdot \mathbf{u}_j$, and on a vertical fin it is zero. A correction about the global $y$ axis would therefore change the section angle by $\delta_j \cos\Gamma$ instead of $\delta_j$, and a fin would keep its inviscid side force whatever its polar. With $\mathbf{u}_j$, a rigid rotation of a configuration together with its onset does not change the corrections or the loads (`tests/test_alpha_correction_section_frame.py`).

**Lifting line.** The section relation of the lifting line removes the flow along the bound vortex $\mathbf{dl}_j$ of the strip, not the flow along $\mathbf{e}_j$. The two are different on a swept strip. The coupling of the lifting line therefore uses the onset in the section plane of its [section angle](numerical_lifting_line.md#section-angle),

$$\mathbf{d}_{s,j} = \mathbf{d} - \frac{\mathbf{d}\cdot\mathbf{e}_j}{\mathbf{dl}_j\cdot\mathbf{e}_j}\,\mathbf{dl}_j ,$$

in place of $\mathbf{d}_{p,j}$ in $\mathbf{u}_j$. The speed of its section is $V_\infty |\mathbf{d}_{s,j}|$. A strip with $\mathbf{d}\cdot\mathbf{e}_j = 0$ has $\mathbf{d}_{s,j} = \mathbf{d}$.

## Inviscid response of the strips

The circulation $\boldsymbol{\Gamma}$ of the lattice satisfies $A \boldsymbol{\Gamma} = \mathbf{b}$. A correction $\delta_k$ of strip $k$ turns the in-plane onset of the boundary conditions of that strip by $-\delta_k$ about its span axis: the onset direction changes by $-\delta_k \mathbf{u}_k$. To first order the right-hand side of the strip changes by $\delta_k \, \partial \mathbf{b} / \partial \delta_k$, with $\partial \mathbf{b}/\partial \delta_k = V_\infty \, \mathbf{n} \cdot \mathbf{u}_k$ (vortex lattice, boundary normals $\mathbf{n}$) or $-V_\infty \, \mathbf{z} \cdot \mathbf{u}_k$ (linear lifting line, whose right-hand side is the onset along the zero-lift direction $\mathbf z$ of the strip, see [Linear system](numerical_lifting_line.md#linear-system)). The strip lift coefficient $C_{l,\text{inv},j} = 2 \Gamma_j / (V_\infty c_j)$, with $\Gamma_j$ the total circulation of the strip, is therefore linear in the corrections. For the lifting line, $V_\infty$ in this coefficient is the speed $V_\infty |\mathbf{d}_{s,j}|$ of the section. The reported strip `Cl` stays on $V_\infty$.

$$\mathbf{C}_{l,\text{inv}}(\boldsymbol{\delta}) = \mathbf{C}_{l,\text{inv}}(\mathbf{0}) - D \boldsymbol{\delta}.$$

Column $k$ of $D$ comes from one back-substitution with the LU factors of $A$ for the right-hand side $\partial \mathbf{b}/\partial \delta_k$. A positive correction lowers the lift of the strip.

**Body rates.** With body rates the onset of strip $j$ is the local onset $\mathbf{U}_{qc,j} = V_\infty \mathbf{d} - \boldsymbol{\Omega} \times (\mathbf{x}_{qc,j} - \mathbf{x}_\text{ref})$ at its quarter-chord mid-point, without the induced velocity ([](rotation_rates.md)). The reported strip coefficient is $2\Gamma_j / (|\mathbf{U}_{qc,j}| c_j)$. The coupling uses this onset in all its parts: $V_\infty$ above becomes $|\mathbf{U}_{qc,j}|$ in $C_{l,\text{inv},j}$ and in $\partial \mathbf{b}/\partial \delta_j$, $\mathbf{u}_j$ comes from the unit local onset $\mathbf{U}_{qc,j}/|\mathbf{U}_{qc,j}|$ instead of $\mathbf{d}$, and the Reynolds number of the polar is $\rho |\mathbf{U}_{qc,j}| c_j / \mu$. The residual, the section relation and the reported values then use one normalisation (`tests/test_viscous_rate_onset.py`). The lifting line uses the part $\mathbf{d}_{s,j}$ of the unit local onset, and its section has the speed $|\mathbf{U}_{qc,j}||\mathbf{d}_{s,j}|$. Without rates the arithmetic is the free-stream form above.

## Section relation of a lattice strip and the effective angle

At nonzero Mach the vortex-lattice coupling keeps this incompressible
section relation. There is no section compressibility rule for the
Prandtl-Glauert factor. The result has a trust note and the call gives a
runtime warning. The effective angle and polar lookup can differ from
the compressible inviscid result, even at zero correction. See
[](compressibility.md). This warning does not change the coupling model.

Each strip of the lattice behaves like a 2D section of the lattice model in its section plane, $C_l = a_j (\alpha_e - \alpha_{0,j})$:

- **Vortex-lattice method.** The chordwise bound vortices, the control points and the boundary normals of the strip form a 2D discrete-vortex section (thin-airfoil theory with small angles; Katz and Plotkin 2001). The normals give the panel angles $\theta_k$, which hold the camber (the zero-lift turn of the normals) and the flap (the turn of the panels behind the hinge). Two right-hand sides with one factorization, a unit angle and the panel angles, give the circulations $\Gamma_\alpha$ and $\Gamma_\theta$. Then $a_j = 2 \sum \Gamma_\alpha / c_j$ and $\alpha_{0,j} = -\sum \Gamma_\theta / \sum \Gamma_\alpha$. For a clean thin strip this gives $a_j = 2\pi$ and $\alpha_{0,j} = 0$ to round-off. The influence of the vortices is their velocity along the strip normal. A section with camber or a flap near the ground also needs their velocity along the chord (see "Camber near the ground" below).
- **Linear lifting line.** The section relation is the strip airfoil of the lattice: its $a_0$ and $\alpha_{L0}$. On a strip with a deflected control, $\alpha_{L0}$ already has the Glauert flap shift. When the polar holds the ground height, the image of the bound vortex changes the slope (see "Section of the lifting line in ground effect" below).

Take the section at the span fraction $f$ of the control points $P_f$.
Interpolate each bound point $Q_f$ between its two ends before the flap
turn. On a non-uniform span mesh, $f$ can differ from $1/2$. On a swept
wing, a distance from the bound midpoint to $P_f$ would then include
part of the leading-edge sweep.

Interpolate the endpoints $L_f$ and $T_f$ of the clean chord line at the
same station, before the camber offset and flap turn. With twist, the two
edge chords point in different directions. The projection of the
interpolated vector on the strip chord axis gives $c_f$ [m].

$$\mathbf d_f=T_f-L_f=(1-f)(T_L-L_L)+f(T_R-L_R),
\qquad c_f=\mathbf d_f\cdot\mathbf c_j.$$

For either clean point $X_f$ ($Q_f$ or $P_f$), set
$\xi=(X_f-L_f)\cdot\mathbf c_j/c_f$. Its section coordinates [m] are

$$x=c_j\xi,\qquad
z=\frac{c_j}{c_f}(X_f-L_f-\xi\mathbf d_f)\cdot\mathbf n_j.$$

The cut can tilt relative to the strip chord. Subtracting the height
of the chord line keeps the camber and gives $z=0$ everywhere on a
flat section. Its chord runs from $x=0$ to $x=c_j$, so the section
keeps the prescribed vortex and control point spacing even with twist.
Place $x=c_j/4$, $z=0$ at the strip quarter-chord midpoint for the
ground images and the flap reference. This keeps the height and chord
of the ground polar. The 3D lattice keeps its actual geometry.

The effective angle of strip $j$, measured from the chord of the clean section, is

$$\alpha_{e,j} = \alpha_{0,j} + \frac{C_{l,\text{inv},j}}{a_j},$$

and the one-variable model reads the polar at the viscous section angle

$$\alpha_{v,j} = \alpha_{e,j} + \delta_j.$$

**Flaps are counted once.** The lattice gives the inviscid flap effect in $C_{l,\text{inv}}$, and $\alpha_{0,j}$ (from the lattice itself) takes it out of the effective angle. The polar of a strip with a deflected control is the flapped polar (a table at the flap deflection, a source with the flap of the control, or a single polar with the Glauert shift). With polars that follow thin-airfoil theory (slope $2\pi$, Glauert flap shift), the lifting-line result equals the inviscid result.

**Ground effect.** When the polar of a strip holds the ground height (a table with a height axis, or a source with ground support), the 2D section of a vortex-lattice or lifting-line strip also has its image vortices in the ground, so the 2D ground effect is not counted twice. The images are in the ground line of the section plane: the plane cuts the ground in a line, and a point at the height $h$ above the ground has the distance $h/\cos\Gamma_g$ from that line in the section plane, where $\Gamma_g$ is the angle of the span axis $\mathbf{e}_j$ from the ground plane (the dihedral of the strip relative to the ground). Its image is at $2h/\cos\Gamma_g$, on the other side of the line. The thick-surface coupling uses the same ground line (see "The thick section reference" below). The 3D mirror image would be at only $2h\cos\Gamma_g$ in the section plane, the image of a strip at the height $h\cos^2\Gamma_g$. When the span axis lies in the ground plane, the two images are the same. A section plane that holds the ground normal has no ground line, and the coupling refuses it with a `ValueError`. A free-air polar is read with the free-air section relation. Every coupling (vortex lattice, lifting line and thick surface) reads the ground polar of a strip at the same section-plane distance: $h/(c_j\cos\Gamma_g)$, with $h$ the height of the quarter-chord point above the ground (normal to the ground). The section relation and the polar then see the same ground distance. A planar strip ($\cos\Gamma_g = 1$) reads at $h/c_j$ with no arithmetic change. `details["strip_h_over_c"]` keeps the vertical height $h/c_j$. A check on a NACA 2412 wing (AR 8, dihedral 20 deg, $\alpha$ = 4 deg, $h/c$ = 0.5 and 0.25, Ventorum-2D ground polars) moved the vortex-lattice CL towards the CL of the thick-surface coupling at two meshes of each model; the change was smaller than the mesh error of the thick-surface result.

**Camber near the ground.** The images of a strip also have a velocity along its chord. For positive lift it is opposite to the free stream. The flow follows the slope of the mean line at this lower speed, so the camber gives less lift. A deflected flap is a camber too. The boundary condition of the lattice holds this loss, because it uses the full velocity along the normal $\mathbf n_k$ of each panel. A section polar of a ground height holds the same loss. The section relation must take it out of the lift of the lattice; with an influence along the strip normal only, the coupling would count it twice. When a section with camber or a deflected flap has a polar of a ground height, its relation therefore uses the boundary condition of the lattice. Divided by the component of $\mathbf n_k$ along the strip normal, this condition is in 2D

$$\sum_i\left(w_{ki}-t_k\,u_{ki}\right)\Gamma_i=-V_\infty\left(\sin\alpha-t_k\cos\alpha\right).$$

$w_{ki}$ and $u_{ki}$ [1/m] are the velocities at the control point $k$ along the strip normal and along the chord, per unit circulation of the vortex $i$ and of its image. $t_k$ [-] is the slope of the mean line at this point. Without a mean line, it is the tangent of the zero-lift angle of the strip. A flap adds its angle, because the points of the section are those before the flap turn: this is the small-angle form of the section in free air. For small $\alpha$ the right-hand side is $-V_\infty(\alpha-t_k)$, and two right-hand sides give $a_j$ and $\alpha_{0,j}$ as above. One vortex at the quarter chord and one control point at the three-quarter chord (Katz and Plotkin 2001) show the size of the effect: at the height $H=h/c_j$, the camber divides the slope $a_j$ by $1-\alpha_{0,j}/(4H)$. The section of the lifting line has the same term, $\alpha_{L0}K_{a,j}$ (see "Section of the lifting line in ground effect" below). A flat section keeps the influence along the strip normal, and so does each strip with a free-air polar.

A long, unswept wing near the ground must have the lift of its own 2D polar. The script `validation/v1_ground_camber.py` checks this with the polars of an independent 2D solution.

:::{include} ../_measured.inc
:start-after: <!-- v1-ground-camber:start -->
:end-before: <!-- v1-ground-camber:end -->
:::

One error stays. The relation of free air uses the strip normal also on a mean line. It leaves out the velocity of the own vortices along the chord. The lift of a wing with a mean line is then too small, as the table shows. The lift gain near the ground relative to this free-air lift is too large by the same error.

**One polar of a ground height.** One polar with the field `h_over_c` (for example from `PolarTable.at(..., h_over_c=...)`) was made at one height $h_p$ [chord]. A polar table with one height entry is the same. Which part of the ground effect does it hold? Take a long wing at the height $h$. Its lattice has the lift of the thin section at this height, $a(h)\,[\alpha - \alpha_0(h)]$, with the slope and the zero-lift angle of the section with its images. The polar has the lift

$$C_{l,p}(\alpha) = a(h_p)\,[\alpha - \alpha_0(h_p)] + d(\alpha).$$

The first part is the thin section at $h_p$. The departure $d$ holds the thickness, the viscosity and the stall. The change of $a$ and $\alpha_0$ with the height is not in the polar: only the images of the wing give it. The section relation must take out what the polar holds, so its images are at $h_p$: $a_j = a(h_p)$ and $\alpha_{0,j} = \alpha_0(h_p)$. A polar without departure then gives $\delta_j = 0$ at every height, and the wing keeps the lift of the lattice and its change with the height. With the images at the height of the strip, the long wing would have the lift $C_{l,p}$ at every height, and $\partial C_L/\partial h$ would lose its 2D part. In ground effect, the nonlinear lifting line follows the same rule (see [Section polars of a ground height](numerical_lifting_line.md#section-polars-of-a-ground-height)).

The onset of the polar section was parallel to its ground. The ground line of the relation is therefore parallel to the onset in the section plane of the strip, at the distance $h_p c_j$ below the quarter chord. It needs no ground plane, so the rule is the same in free air and on a strip of any slope: a fin or a winglet can read such a polar. A section at an attitude that puts one of its edges below this line is refused with a `ValueError`.

The departure $d$ stays that of the height $h_p$. The third table above shows the result. With a thin section the difference is small. It comes from the pitch: the relation has the attitude of the strip, and the polar has that of its own angle. The section of the lifting line has one vortex only, so give it a polar that was made at one chord or higher. With a thick section the difference is large when $h_p$ or the height of the wing is below one chord. Use a table with a height axis there. The thick-surface coupling follows the same rule with the section of the panels, so the effect of the thickness follows the height of the strip there, and only the viscous effects stay those of $h_p$. When the height of a strip differs from $h_p$ by more than 1 % (a code setting), in free air, and on a strip steeper than 60 deg, the result has a note. The trust score then rates the thickness effect as for a free-air polar.

The polar belongs to the section without a flap. On a strip with a deflected control, the coupling adds the flap by a shift of the angle: it reads the polar at $\alpha + \varepsilon_j$ with $\varepsilon_j = \tau\phi_j\kappa$, the Glauert shift times the ground factor $\kappa$ of a level section at $h_p$, because a table would hold this factor. The polar then holds the clean section with the attitude $\alpha + \varepsilon_j$ above its ground. The flapped strip does not have this attitude. The thin-airfoil model of the polar is therefore the clean section of the lattice at this attitude, with the lift $C_{l,c}$ from the relation above and the ground line turned by $\varepsilon_j$. Its zero-lift angle in the coupling is $\alpha_{0,\text{TA},j} = \alpha - C_{l,c}/a_j$ (`_clean_section_lift`). An ideal polar then gives no correction, and the lift of the flap is that of the lattice. The last rows of the second table show this.

**Steep strips.** A 2D ground polar describes a section above a parallel ground. A strip whose span axis is steeper than 60 deg to the ground plane (`STEEP_STRIP_LIMIT_DEG`; a fin, a strongly bent tip) is not such a section: near 90 deg its section plane holds the ground normal and has no ground line. Such a strip therefore uses free-air section data in every coupling (vortex lattice, lifting line and thick surface): a polar source with ground support runs without the height, its section relation has no images, and the result gets a trust note with the number of these strips. A free-air polar for the surface in the polar dict is read as usual. A polar table with a height axis has no free-air data, so a steep strip that only has a ground table is refused with a `ValueError` that names the surface and its angle and asks for a free-air polar for it. The limit of 60 deg is a code setting, not a value from a source. Strips at 60 deg or less keep the ground relation above.

**Warning near the ground.** A polar that holds the ground height includes the 2D thickness
and viscous effects of the gap. Below $h_\text{min}/c_\text{max} = 0.3$ the ground-proximity
warning of the vortex-lattice coupling then says: "The section polars include 2D thickness
and viscous effects at the strip height. Three-dimensional viscous flow in the gap is not
modelled." With free-air polars the coupling gives the warning of the vortex lattice (see
[Section thickness near the ground](../user/ground_effect.md#section-thickness-near-the-ground)).
When only some strips read a polar at their height, the warning says so.
The thick-surface coupling with these polars says: "The viscous coupling adds 2D viscous
effects at the strip height. Three-dimensional viscous flow in the gap is not modelled." The
text does not change the score.

A thick main wing at low lift gets a lower rating near the ground. The rule does not apply
when polars at the strip height cover the main wing: they hold the 2D thickness and viscous
effects of the gap. With free-air polars the rule applies in both couplings (see
[Thick wing near the ground](trust_score.md#thick-wing-near-the-ground)).

The ground plane of a condition is parallel to the free stream, so in the section frame it is tilted by the attitude of the strip. A polar with a height axis is a pitch curve: the section pitches about its quarter chord at a fixed height, with the onset parallel to the ground. The vortex-lattice section is linear in the angle (small angles) and keeps the image positions of the attitude. Its line therefore has the value of the section at its own attitude, but its slope is the slope at a fixed ground line, not the slope of the pitch curve. An identity polar from a converged flat-plate pitch curve thus leaves a small correction that is proportional to the downwash of the strip; it converges to a small value when the mesh is refined. The thick-surface coupling inverts the pitch curve itself (see "The thick section reference" below).

### Section of the lifting line in ground effect

The lifting line has one bound vortex per strip, at the quarter chord. Its section point $P_j$ is at the distance
$x_P$ [m] behind the bound vortex: $x_P = c_j/2$ with `section_point="weissinger"` and $x_P = 0$ with
`section_point="quarter_chord"` (see [](numerical_lifting_line.md)).

**What the lifting line holds.** Take an unswept wing of infinite span without sideslip, with the same circulation
$\Gamma$ [m^2/s] on all strips. The trailing vortices then have no effect, and the bound vortex and its image are straight
lines of infinite length. In free air, the velocity correction of the section point takes out the velocity of the bound
vortex. Near the ground, the velocity of its image stays in the equation. The [linear
system](numerical_lifting_line.md#linear-system) gives for each strip at small angles

$$\left(\frac{2}{a_0 c_j} - K_j + \alpha_{L0} K_{a,j}\right)\Gamma = V_\infty\left(\alpha - \alpha_{L0}\right).$$

$K_j$ and $K_{a,j}$ [1/m] are the velocities of the image vortex at $P_j$ along the strip normal and along the chord, per
unit circulation. The image is at the distance $2 h_s$ [m] from the bound vortex, normal to the ground line of the section
plane, with $h_s = h/\cos\Gamma_g$. The strip has the angle $\theta_j$ [rad] from the ground line, positive for nose up. The
Biot-Savart law gives

$$K_j = \frac{r_x}{2\pi\,(r_x^2 + r_z^2)}, \qquad K_{a,j} = \frac{-r_z}{2\pi\,(r_x^2 + r_z^2)}, \qquad
r_x = x_P - 2 h_s \sin\theta_j, \qquad r_z = 2 h_s \cos\theta_j .$$

The section of the strip is thus $C_l = a_j(\alpha - \alpha_{L0})$ with the slope

$$a_j = \frac{a_0}{1 - \tfrac12\, a_0\, c_j\,(K_j - \alpha_{L0} K_{a,j})},$$

and the zero-lift angle does not change. $K_{a,j}$ is negative: the image lowers the speed along the chord, and with it
the lift of the camber. With camber ($\alpha_{L0} < 0$), the slope is thus smaller than without it. The numbers below are for
$\alpha_{L0} = 0$. Let $H = h_s/c_j$. With the section point at the three-quarter chord and
$\theta_j = 0$, $c_j K_j = 1/(\pi(1 + 16H^2))$. For $a_0 = 2\pi$ the slope is then $2\pi\,(1 + 1/(16H^2))$. A thin flat
plate near the ground has the same first term: far from the image, its upwash changes linearly along the chord, and the
velocity at the three-quarter chord gives the lift (E. Pistolesi, 1937, see [](vortex_lattice.md)).

**What the polar adds.** A polar with the ground height holds the lift of the section with its own images. This is the
lift of the same strip on the wing of infinite span. The polar must therefore replace the line
$a_j(\alpha - \alpha_{L0})$. With the free-air slope $a_0$ in the section relation, the velocity $K_j\Gamma$ stays in the
effective angle, and the polar adds the same effect again. The lift of a long, unswept wing near the ground is then too
high by the factor $1 + 1/(16H^2)$ at small angles. With $a_j$, a strip of a very long, unswept wing has the lift of the
polar at its geometric angle, for each polar and for both section points. The small-angle form of the linear equation is
the only difference, as in free air. This condition extends the rule of Cayon et al. (2023) for free air (see
[](numerical_lifting_line.md)) to the image: subtract the two-dimensional velocity that the polar already has.

A section polar of a ground height in the wing itself gives only $a_0$ and $\alpha_{L0}$. The coupling keeps the line of
this polar with its image. The linear system and the section relation have the same line, so it cancels in the effective
angle.

The rest of the image velocity stays in the effective angle. It comes from the finite length of the bound image and from
the images of the trailing vortices. This is the 3D ground effect, and the polar does not hold it.

On a swept wing the relation holds the image that the polar has, thus the 2D image. The effect of the sweep on the image
stays in the effective angle, and the strip follows simple sweep theory.

**Ideal ground polar.** The polar of a thin flat plate in inviscid flow has no viscous effect. The coupled result is then
close to the inviscid result of the same model, but it is not the same. One vortex with its image and a plate with its
images have a different lift in the terms of order $1/H^4$ and in the terms of the attitude. The section relation has the
attitude of the strip, but the plate of the polar pitches with the section angle. An exact identity needs the pitch curve of
the plate as the section relation, as in the thick-surface coupling. A very long wing would then not have the lift of the
polar at its geometric angle.

**Section moment near the ground.** A polar of a ground height, and a table with a height axis, hold the moment of
the ground images of the section. The lattice forces hold these images too. With more than one chordwise panel, the
one-variable coupling therefore takes the ground part out of the polar couple of each strip without a mean line:

$$
\Delta C_{m,j} = -\,(M_{0,j} + M_{1,j}\,C_{l,j}),
$$

where $M_{0,j}$ and $M_{1,j}$ are the changes of the zero-lift moment and of the moment slope with lift of the 2D
lattice section with the ground (the images of the section relation), and $C_{l,j}$ is the strip lift. On a strip
where the coupling adds a flap to one polar of a ground height, the polar holds the ground moment of the clean section
at the angle at which the coupling reads it (see "One polar of a ground height" above), and $M_0$, $M_1$ are those of
that section. A polar without $C_m$ data adds no couple, and the coupling then keeps the lattice moment. A $C_m$
column of zeros is a moment of zero, as of a section without moment: the coupling takes the ground part out, and
the result has a note, because zeros are often a placeholder. A lattice
with one chordwise panel and the lifting lines have no such moment of their own. The fixed-lift mode takes out the
whole 2D moment of the lattice section. The table compares $C_m$ of wings with a flat section or a NACA 4412 mean line with the
lattice on the mean line; the coupled strips have no mean line, and the polars are those of thin sections at a ground
height (discrete vortices).

:::{include} ../_measured.inc
:start-after: <!-- section-ground-moment:start -->
:end-before: <!-- section-ground-moment:end -->
:::

**Section point at the quarter chord.** Here $K_j = -\sin\theta_j/(4\pi h_s)$ and
$K_{a,j} = -\cos\theta_j/(4\pi h_s)$. The image gives no upwash at the bound
vortex. It only decreases the streamwise speed. The inviscid lifting line with this section point thus has no 2D upwash of
the ground, and the polar supplies it. The coupled lift near the ground is therefore higher than the inviscid lift of this
line, and nearer to the lift of the coupled lattice.

**Flap.** The lifting line puts the lift of a flap at the quarter chord. Its equations hold no ground factor $\kappa_j$ of
the flap shift. The polar supplies this factor, so it is counted once, and $\alpha_{0,\text{TA},j} = \alpha_{0,j}$ as in
free air.

The script `validation/v1_line_ground_polar.py` couples the vortex lattice and the lifting line with the ideal ground
polar. The table gives the lift increment near the ground in per cent of the free-air CL of the same inviscid model.

:::{include} ../_measured.inc
:start-after: <!-- v1-line-ground-polar:start -->
:end-before: <!-- v1-line-ground-polar:end -->
:::

### Fixed control points of the vortex lattice

The vortex-lattice option `fixed_control_points=True` keeps the control points at three quarters of each panel (see "Fixed control points and a specified section slope" in [](vortex_lattice.md)). The inviscid solve then adds the section slope rows: a change in strip incidence that gives each strip the section lift slope $a_0$ of its airfoil (Gallay and Laurendeau 2015, eqs. 22 and 23).

The V1 coupling does not add these rows. It assembles the raw influence matrix at the fixed control points, on the CPU and on the GPU. The section relation of each strip comes from the same points, so a clean strip has $a_j = 2\pi$. The section polar supplies the lift law: the correction $\delta_j$ takes the difference between the lift of the lattice and the lift of the polar. This is the modified alpha method. Proulx-Cabana et al. (2022) put the collocation points at three quarters of the panel chord (section 2.1). In their section 2.7 the collocation points give the lattice the lift slope $2\pi$, the correction is a change of the onset angle, and they describe the method as the alpha method of van Dam as modified by Gallay (Gallay and Laurendeau 2015).

Thus the section lift slope $a_0$ of the wing airfoils does not enter the vortex-lattice coupling with fixed control points. With the same polar, wing airfoils with $a_0 = 2\pi$, 5.5 and 4 give the same result (`test_wing_section_slope_does_not_enter_the_fixed_point_coupling` in `tests/test_viscous_gradients.py`). Without the option (the default), the lattice has the control-point shift of [](vortex_lattice.md), and the section relation of a strip comes from the shifted points.

The adjoint gradients of the coupling ([](gradients.md)) build their reference copy from the same lattice: it has the same control points and no section slope rows.

The section slope rows and the V1 section relation use two different 2D sections of a strip. The rows calibrate the slope $a_*$ of the isolated section that the strip points give when they are projected on the strip chord and normal at the span fraction of the control point ("Calibrate a strip" in [](vortex_lattice.md)). The V1 section relation uses the section of the strip in its section plane, scaled to the strip chord $c_j$ (above). On a rectangular flat strip both slopes are $2\pi$. On a tapered, swept or flapped strip $a_*$ differs from $2\pi$, while the V1 section relation of a flat strip gives $a_j = 2\pi$ to round-off. So the section slope rows are not zero at $a_0 = 2\pi$ on such strips (`test_section_slope_rows_and_the_v1_section_relation_use_two_strip_slopes` in `tests/test_viscous_gradients.py`). The V1 coupling does not add the rows, so this difference does not change its result. A coupling that adds the rows to the V1 matrix must use one of the two definitions for both.

### Lift definitions in free air and ground effect

The circulation lift is $C_{l,\Gamma} = 2\Gamma/(V_\infty c)$, from the total circulation $\Gamma$ of the section. The pressure lift $C_{l,p}$ comes from the surface pressure integral. The two can differ in a discrete solution or with boundary-layer displacement, even in free air. Near a wall the total circulation alone does not give the force (Coulliette and Plotkin 1996, eq. 30). Ventorum-2D reports $C_{l,p}$ as `Cl` and keeps $C_{l,\Gamma}$ as `Cl_circulation` at all heights (see [](panel2d.md)).

`Ventorum2DPolarSource` stores circulation lift in `TabulatedAirfoil.Cl_circulation_data`.
`build_polar_table` stores it in `PolarTable.Cl_circulation`.
`PolarTable.at` interpolates it separately from `Cl`.

- **Lattice residual.** The strip lift $C_{l,\text{inv},j} = 2\Gamma_j/(V_\infty c_j)$ of the lattice is a circulation lift. The vortex-lattice and lifting-line couplings use the polar circulation lift $C_{l,\Gamma,\text{visc}}$ whenever it is available. This keeps the same lift definition on both sides of the residual in free air and in ground effect. The Jacobian uses its slope. The branch search uses its extrema. `details["strip_circulation_lift"]` marks these strips.
- **The ground factor is consistent.** $\kappa_j$ is the ratio of two zero-lift shifts of a 2D discrete-vortex section, and each shift is a ratio of circulation sums. It is thus a circulation quantity, and it agrees with a polar that gives the circulation lift. No change of $\kappa_j$ is necessary for this definition.
- **Reported loads.** The lattice reports the Kutta-Joukowski forces on the bound vortices with the local velocity, including the velocity of the ground images ([](forces_and_moments.md)). This is the force on the wing. The Ventorum-2D polar keeps pressure lift in `Cl` for section reports.
- **Polar without circulation lift.** The lattice residual uses `Cl`. If the polar includes the ground height, the result gets a trust note and one `RuntimeWarning` per call. When that `Cl` is a pressure lift, the residual compares two lift definitions and the coupled lift is too low at small $h/c$.
- **Thick-surface panel coupling.** In free air and ground effect, `model="panel3d"` matches the pressure lift of each strip with the polar `Cl`. Its inviscid section reference also uses pressure lift.

**Assumption: the pitch of the polar section.** A ground-effect polar is a set of 2D solutions at one height $h/c$ of the reference point. Ventorum-2D turns the section about its quarter-chord point on the chord line and keeps the height of that point. The coupling reads the polar at the section-plane height of the strip quarter-chord point and at the viscous section angle $\alpha_{v,j}$. So it assumes that the strip section has the attitude of the polar section: pitched about $c/4$ to $\alpha_{v,j}$. The lattice strip has its geometric attitude, and $\alpha_{v,j}$ differs from it by the induced angle and the correction $\delta_j$. Near the ground the height of the trailing edge, and so the 2D ground effect, therefore differ between the strip and the polar section. The vortex-lattice and lifting-line couplings have no correction for this difference; the thick-surface coupling reads its effective angle on the pitch curve of the strip section (see "The thick section reference" below).

**Statement of the assumption and its measured size.** A ground polar pitches the section about its quarter chord at the section angle $\alpha_{v,j}$, with the onset parallel to the ground. It does not keep the strip at its attitude. The vortex-lattice and lifting-line couplings accept this difference. One case gives its size: a planar AR 8 flat-plate wing at $\alpha$ = 4 deg (the attitude of its strips). For its most loaded strip, the 2D flat-plate lift at the effective angle (about 3.9 deg) with the ground line of the strip attitude differs from the lift of the pitched section by $-0.089$ % at $h/c = 0.5$ and by $-0.041$ % at $h/c = 0.25$ (`test_size_of_the_polar_attitude_assumption` in `tests/test_alpha_correction_ground_reference.py`, which pins these values). The difference grows with the difference between $\alpha_{v,j}$ and the attitude (large corrections $\delta_j$, for example near stall); these cases are not measured.

### Reference of a flapped vortex-lattice strip

With one chordwise panel the lattice uses section mode. Its boundary
normal already has the Glauert flap shift. The thin-airfoil reference
therefore keeps `alpha0_thin_airfoil = alpha0_section`, as the lifting
line does. It does not subtract the shift again.

With chordwise flap panels, the lattice forces also give the flap
pitching moment. The added polar moment is only its departure from the
Glauert thin-airfoil flap moment in the default model. Subtract
`flap_moment_derivative(hinge) * deflection * kappa` from the polar Cm.
Here `kappa` is the same ground factor as in the lift reference. This
keeps the flap moment once. A section-mode lattice keeps its polar Cm.

The inviscid flap lift of the vortex lattice converges with the chordwise panel count as $1/n_\text{chord}$: on a coarse chordwise mesh the lattice flap has a smaller zero-lift shift than thin-airfoil theory. A flapped polar carries the full flap effect. If the polar were read as it is, the coupling would replace the flap effect of the lattice by the full flap effect of the polar: with thin-airfoil polars the coupled result would equal the mesh-converged inviscid value and be higher than the inviscid lattice at the same panel count by the chordwise discretization error of the lattice flap, which halves when $n_\text{chord}$ doubles.

**Owner decision (for now): the reference of the coupled vortex-lattice result is the inviscid vortex lattice at the same panel count.** The coupling therefore reads the polar relative to the thin-airfoil model of the same section. This follows the decambering idea of Mukherjee and Gopalarathnam (2006): the linear (thin-airfoil) part of the section lift comes from the potential-flow model, and only the departure of the section data from that linear model is a correction. The thin-airfoil model of strip $j$ is

$$C_{l,\text{TA},j}(\alpha) = a_j \left(\alpha - \alpha_{0,\text{TA},j}\right), \qquad \alpha_{0,\text{TA},j} = \alpha_{0,\text{clean},j} - \tau(x_h)\,\phi_j\,\kappa_j,$$

with:

- $a_j$ the lift slope of the lattice section, and $\alpha_{0,\text{clean},j}$ the zero-lift angle of the clean lattice section (the panel normals before the flap turn). Without a mean line, all panels have the strip normal, which holds the camber tilt. A uniform panel angle is an angle of attack, so $\alpha_{0,\text{clean},j}$ is then exact at any panel count, also with images. On a lattice on the section mean line, the panel normals follow the camber, and $\alpha_{0,\text{clean},j}$ is the zero-lift angle of the discrete section with these normals, from the same factorization.
- $\tau(x_h) = 1 - (\theta_h - \sin\theta_h)/\pi$, $\cos\theta_h = 1 - 2 x_h$, the flap effectiveness of thin-airfoil theory (Glauert 1926, 1927) at the hinge $x_h$ [-] of the control, and $\phi_j$ [rad] the flap deflection of the polar of the strip.
- $\kappa_j$ the ground factor of the flap shift: 1 in free air and for a free-air polar. When the polar holds the ground height, $\kappa_j$ is the ratio of the flap shifts of a converged 2D discrete-vortex section of the strip with and without its images in the ground (256 lumped vortices, `GROUND_FLAP_REFERENCE_PANELS`, with a panel edge at the hinge). The reference section is on the undeflected chord line of the strip (the chord direction and the chord before the flap turn); the flap is only in its panel angles, as in the lattice section. Near the ground its panels have the boundary condition of the lattice section, with the deflection of the flap and the zero-lift angle of the clean section, so $\kappa_j$ depends on both. For a small flap on a section without camber it is the ratio of the two influences along the strip normal. A flap that the coupling adds to one polar of a ground height has another reference (see "One polar of a ground height" above). The ratio removes most of the discretization error of this reference section.

**Thin-airfoil kappa and thick sections.** The ground factor $\kappa_j$ is a thin-airfoil value. For thick sections ($t/c > 0.04$) below $h/c = 0.30$, $\kappa_j$ can differ from thick-section values by more than 2 % (about 0.1 to 0.2 deg of flap shift at 10 to 15 deg deflection), and above 5 % below $h/c \approx 0.12$. When the coupling runs in ground effect with a flap deflection on a strip whose polar comes from a thick section ($t/c > 0.04$) and the smallest strip height $h/c$ is below 0.30, the coupling raises one `RuntimeWarning` per run and records a trust warning. In addition, `_section_flap_shift` checks the ground clearance of the trailing edge of the reference section and of the deflected trailing edge of the strip, and refuses cases with one of them at or below the ground ($h \le 0$) with a `ValueError`.

The departure of the polar from its thin-airfoil value, $C_{l,\text{visc},j}(\alpha) - C_{l,\text{TA},j}(\alpha)$, is added to the lift of the lattice section $a_j(\alpha - \alpha_{0,j})$. At the viscous section angle this gives the target lift

$$C_{l,\text{target},j} = C_{l,\text{visc},j}(\alpha_{v,j}) - a_j\left(\alpha_{0,j} - \alpha_{0,\text{TA},j}\right).$$

The constant $a_j(\alpha_{0,j} - \alpha_{0,\text{TA},j})$ is the flap lift that the lattice section lacks against thin-airfoil theory. The following properties apply to the default one-variable model.

- A polar that equals thin-airfoil theory gives $\boldsymbol{\delta} = 0$ at any chordwise panel count, so the coupled result equals the inviscid lattice at the same panel count (`tests/test_alpha_correction.py` checks full-span and partial-span flaps at $n_\text{chord}$ = 4, 8 and 16 and $\alpha$ = 0 and 4 deg).
- A polar with another flap effect, viscous losses or stall gives the correction of its departure from thin-airfoil theory. This correction does not depend on the chordwise panel count (a test with half of the Glauert flap shift gets $\delta_j = \tau\phi/2$ on every flapped strip at $n_\text{chord}$ = 4 and 16).
- The coarse lattice keeps its flap deficit also at the maximum lift: the strip lift is lower than the polar lift at $\alpha_{v,j}$ by the constant above. The polar statistics of the trust score compare this strip lift with the maximum lift of the polar.
- A strip without a deflected control has $\alpha_{0,\text{TA},j} = \alpha_{0,j}$ and the offset is exactly zero: the results of wings without flaps do not change. The lifting line has no chordwise panels, and its strip airfoil already has the Glauert shift, so $\alpha_{0,\text{TA},j} = \alpha_{0,j}$ there too.
- The hinge and the deflection of the thin-airfoil model are those of the polar, not those of the lattice. A lattice that moves its hinge to a chordwise station, or a swept hinge that turns the section normals by another angle, therefore still gives zero correction with a thin-airfoil polar.
- The mesh-converged comparison is still available: the tests print the coupled CL at $n_\text{chord} = 4$ against the Richardson extrapolation of the inviscid CL at $n_\text{chord}$ = 8 and 16, without an assertion.

`details["alpha0_thin_airfoil"]` holds $\alpha_{0,\text{TA},j}$ [rad] per strip, next to `alpha0_section` ($\alpha_{0,j}$) and `lift_slope_section` ($a_j$).

**Checks of the flap factor.** Use the zero of the circulation lift.
Let $D(h)$ be the clean zero-lift angle minus the flapped zero-lift
angle [rad] at the same quarter-chord height $h$ [m]. Compare
$D(h)/D(\infty)$ for the same flap deflection. Subtract the clean
zero even on a symmetric thick section. Near the ground it can move
away from zero. For an infinitesimal flap on a horizontal plate,
$D/\phi$ is the ratio of the circulation derivatives with respect
to flap angle and incidence. The incidence derivative removes the
change in lift slope.

The following checks use `tests/test_v1_flap_ground_factor.py`.
The reference plate is horizontal at $h/c=0.25$. Ventorum-2D pitches
a NACA 0002 section with 241 points about the clean quarter chord.
The flap turns down 2 deg. The VLM uses a flat rectangular wing of
aspect ratio 80 with six uniform strips per semi-span and a full-span
flap. Use the circulation of the strip nearest midspan. Take centred
differences at zero with a step of 0.05 deg in each angle. The VLM
columns give the number of uniform chordwise panels. All ratios are
dimensionless.

| Flap chord / chord | V1 | Ventorum-2D inviscid | VLM 4 | VLM 32 |
|---:|---:|---:|---:|---:|
| 0.40 | 0.93001 | 0.92952 | 0.91475 | 0.92841 |
| 0.25 | 0.89058 | 0.89057 | 0.87199 | 0.88855 |
| 0.10 | 0.84374 | 0.84493 | 0.83083 | 0.84129 |

The factor decreases as the flap chord decreases. In each case the
coarse lattice gives a lower value than V1. Refinement reduces this
difference. The V1 reference stays fixed when the lattice changes.
A separate check at $h/c=0.20$ with 4 deg incidence and 5 deg flap
down uses uniform and cosine spacing with 4, 16 and 64 chordwise panels. The strip ratios
approach the ratio of a 1024-panel reference. The default reference
differs from that ratio by at most 0.00040 in these cases.

For a flap of chord $0.25c$ at 2 deg down and $h/c=0.25$,
viscous Ventorum-2D on NACA 0012 gives 0.8396
(121 points, $Re=10^6$). This check includes thickness, the change
in attitude between the two zeros and the boundary layer. A repeat
with 241 points gives 0.8409.
Both meshes give a transition resolution warning. Use these values
only to compare shifts.

An independent limiting check follows from
[K. V. Rozhdestvensky (2001), *Basics of Aerodynamics in Extreme Ground Effect*, Eqs. 51 and 52](https://www.ssg-aero.com/uploads/5/0/3/3/50331395/05-rozhdestvensky1.pdf).
With no side leakage, the pressure coefficient in the gap is
$1-(g_{\mathrm{TE}}/g)^2$, where $g$ is the local gap [m].
Let $u$ measure distance upstream from the trailing edge in chords
and let $f=1-x_h$. For a hinged plate,
$(g-g_{\mathrm{TE}})/c=\alpha u+\phi\min(u,f)$ to first order.
Take the angle derivatives at zero before reducing the height.
The linear pressure integral is proportional to circulation in this
limit. The ratio of the two integrals gives

$$\lim_{h/c\to 0}\kappa =
\frac{\int_0^1\min(u,f)\,du}{\tau(x_h)\int_0^1 u\,du}
= \frac{1-x_h^2}{\tau(x_h)}.$$

The computed factors approach this limit as $h/c$ decreases from
0.25 to 0.05 and 0.005. A finite flap turn at this last height can
put the trailing edge below the ground. The check uses a derivative
on the undeflected line.

**Limits of the published comparisons.**
[M. I. Goldhammer, J. P. Crowder and D. N. Smyth (1975), NASA CR-137766, Figs. 1 to 4](https://ntrs.nasa.gov/citations/19760005984)
show how a flap changes the effect of the image on a hinged plate.
The image can induce downwash over the forward part of an aft-loaded
plate. Their nonlinear calculation also moves the flap and includes
the tangential velocity of the image.
[V. Tremblay Dionne and T. Lee (2018), Fig. 6](https://doi.org/10.15406/fmrij.2018.02.00015)
report a 90 % increase in pressure lift over the free-air value on
NACA 0015 at 4 deg incidence, 5 deg flap down, $f=0.25$,
$Re=161000$ and deflected trailing-edge clearance $0.025c$.
The corresponding hinged line has $h/c=0.0990$ at the quarter chord
and $\kappa=0.8313$. With the slope $a$ of a 128-panel strip,
the thin reference gives a circulation lift increase of 137.7 %
from $a(h)(\alpha+\kappa\tau\phi)/[a(\infty)(\alpha+\tau\phi)]-1$.
The slope increases as the flap factor decreases. This comparison
has different lift definitions and section thicknesses. The experiment
does not give the four circulation zeros needed to measure $\kappa$.

## Residual and Newton iteration

In the one-variable model the residual of strip $j$ is

$$r_j(\boldsymbol{\delta}) = C_{l,\text{inv},j}(\boldsymbol{\delta}) - C_{l,\text{visc},j}(\alpha_{v,j}(\boldsymbol{\delta}), Re_j) + a_j\left(\alpha_{0,j} - \alpha_{0,\text{TA},j}\right).$$

The last term is the constant flap offset of a vortex-lattice strip with a deflected control (zero elsewhere), so it does not change the Jacobian. At any height, $C_{l,\text{visc},j}$ is the circulation lift of the polar when available (see "Lift definitions in free air and ground effect").

With $\partial \alpha_{v,j} / \partial \delta_k = -D_{jk}/a_j + \delta_{jk}$ and the polar slope $m_j = \mathrm{d}C_{l,\text{visc},j}/\mathrm{d}\alpha$ at $\alpha_{v,j}$, $M = \operatorname{diag}(m_j)$, the Jacobian is

$$J = \frac{\partial \mathbf{r}}{\partial \boldsymbol{\delta}} = -\left(I - M \operatorname{diag}(a)^{-1}\right) D - M.$$

The Newton step $\omega J^{-1}(-\mathbf{r})$ has the under-relaxation factor $\omega \in (0, 1]$ (input `relaxation`, default 1) and a backtracking line search on $\frac{1}{2}\|\mathbf{r}\|_2^2$. When no Newton step lowers the residual, a damped fixed-point step $\boldsymbol{\delta} + \omega' (D^{-1}\mathbf{r})$ is tried. The iteration stops when $\max_j |r_j|$ is below `tol` (default $10^{-6}$) or after `max_iter` iterations (default 50).

The Reynolds number of strip $j$ is $Re_j = \rho V_\infty c_j / \mu$, with the density $\rho$ [kg/m^3] and the speed $V_\infty$ [m/s] of the flight condition and the dynamic viscosity $\mu$ = `MU_SL`, the single ISA sea-level constant of the package (`ventorum.aero.parasite`, ISO 2533). The flight condition has no viscosity field.

### Limit of the correction

A small residual does not make a state physical. The correction turns
the in-plane onset of strip $j$ by $-\delta_j$ to first order. When no
strip of a planar wing carries lift, the onset normal to each strip is
zero:

$$V_\infty\left(\sin\alpha-\delta_j\cos\alpha\right)=0,
\qquad \delta_j=\tan\alpha.$$

At small angles this is the incidence of the strip. A strip thus needs
a correction of about its own incidence to lose all its lift. The
iteration can also close the strip equations with a much larger turn.
Outside its table a polar holds its end value, so a strip can have the
same target lift at any angle. Inside a table from $-180$ to $180$ deg,
the same lift occurs at more than one angle.

A final state with

$$\left|\delta_j\right|\ge\frac{\pi}{2}$$

on one or more strips is reported as not converged, except for an
attached wing with a polar table that is too short (see below). The note
gives the largest absolute correction, the number of strips at or above
90 deg and the residual. The rule reads the final state only. It does not
change the iteration or the loads, and a state below the limit does not
change. The result follows the
[policy of a coupling that does not converge](#post-stall-branches-and-honesty):
no branch search, no start for the next angle of a sweep and no
gradient. A solution of the branch search above the limit is not a
branch.

The limit of 90 deg is a code setting, not a value from a source. It is
also a limit of the linear turn: $\tan\alpha=\pi/2$ at
$\alpha=57.5$ deg. Above this incidence the rule also refuses a state
in which the strips only lose their lift, because the first-order turn
does not describe a strip at these angles.

The `"fixed_lift"` mode uses the same solve, so it has the same limit.
The `"moment_only"` mode has no correction. In the two-variable mode the
correction of a strip is its largest turn on the chord,
$|\delta_1|+|\delta_2|/2$ (see [two-variable
decambering](#two-variable-decambering)).

**Exception: a polar table that is too short.** Such a turn is not only a
post-stall problem. The local lift of a wing goes to zero at the tip. When
the table starts above the angle of the tip strips, these strips must hold
the end lift of the table, and only a large correction can give it. The
correction grows when the strips at the tip become narrower. The rule keeps
such a state when three conditions hold.

- No strip is past a stall. A strip is past a stall when the lift curve of
  its polar does not rise all the way from the zero-lift angle to the angle
  of the strip. The slope at the strip is not sufficient, because the lift of
  a stalled section rises again at higher angles.
- Every strip above the limit holds an end value of its table.
- Each surface with a strip above the limit reads inside its table on at
  least one half of its span. A strip counts with its width, because a mesh
  can have many narrow strips at the tips. A tail inside its table does not
  count for the wing. The share of one half is a code setting.

The result keeps `converged`. Its trust rating is UNRELIABLE (the factor
`short_polar_table` of the [trust score](trust_score.md#rules)), and a note
names the held strips. The held lift ends in a strong tip vortex, which can
multiply the induced drag. The induced drag and the total drag of such a
result are thus not usable. The lift can also be wrong, with large and with
small corrections (see the next section). Give a table that
contains the angles of all strips. The lift goes to zero at a tip, so the
table must contain the zero-lift angle of the section.

### Lift error of a short table

The coupling can converge to a wrong lift when strips are outside their
polar table. The angle of the correction does not show this error. A narrow
strip at a tip needs a large turn for a small part of the lift of the wing. A
wide strip needs a small turn for a large part. The strips at mid-span hold a
lift that is too small when the table ends too early, and their corrections are
small too. The coupling thus estimates the lift of the wing with a longer table.
The vortex lattice, the lifting line and the 3D panel method use the same rule.

For a strip $j$ outside its table, let $\alpha_{\text{end},j}$ be the nearest end
of the table and $s_j$ [1/rad] the slope of the last table interval at this end.
The estimate continues the lift curve of the strip with this slope:

$$C_{l,\text{visc},j}(\alpha_v)=C_{l,\text{visc},j}(\alpha_{\text{end},j})
+s_j\left(\alpha_v-\alpha_{\text{end},j}\right).$$

This changes the residual of the strip by
$-s_j(\alpha_{v,j}-\alpha_{\text{end},j})$ and its row of the Jacobian by the
terms of the slope $s_j$. One Newton step from the final state then gives the
change of the lift of all strips, and their sum is the change $\Delta C_L$ of the
lift of the wing. When the zero-lift angle of the section is past the same end,
$s_j$ is not smaller than the slope of the line from this end to that angle. The
first two points of a table can have nearly the same lift, and the lift falls from
the first point of a table that starts past a stall. A strip past the falling end
of its table does not count. A fin counts with the vertical part of its force only.
A strip that reads the circulation lift of its polar continues this lift. In the
two-variable mode, the moment curve of the strip also continues with its end slope.
When

$$\left|\Delta C_L\right|>\max\left(0.05\left|C_L+\Delta C_L\right|,\;0.015\right),$$

the estimated error is above 5 % of the lift. The trust rating is then UNRELIABLE
(the factor `short_polar_table` of the [trust score](trust_score.md#rules)). A
note gives $C_L$ and $C_L+\Delta C_L$ and says to extend the table. The result
keeps `converged`, and its loads do not change. The value 0.015 is the smallest
uncertainty band of $C_L$ in the trust score, so it applies near zero lift. There, a
part of the lift is not a useful limit: the lift of a wing with a roll rate at zero
incidence is only round-off. The values 5 % and 0.015 are code settings.

**Near the ground.** The lift of the vortex lattice and of the lifting line is the
Kutta-Joukowski force on the vortices with the local velocity (Katz and Plotkin 2001).
The images of the bound vortices lower the speed along the chord, and this loss rises
with the circulation. For one vortex at the height $h$ [m], the image gives the speed
$\Gamma/(4\pi h)$ [m/s] against the onset. The force then rises with the circulation by
the factor $1 - C_l c/(4\pi h)$ of its free-air rise. The change of the circulation lift
of the strips is thus too large near the ground. The estimate therefore computes the loads
of the solver at the circulation after the Newton step, and $\Delta C_L$ is the change of
their $C_L$. In free air, a planar lattice has no velocity along the chord, and the change of the circulation
lift gives $\Delta C_L$. The Jacobian of the 3D panel method holds the derivative of its
pressure forces with the images, so its step needs no such correction.

The linear step has no meaning as a lift coefficient when the lift falls from a
table end that a strip holds, or when a strip is past a stall: past a peak of its
lift curve, or past the end of its table and 30 deg from the zero-lift angle. The
rating is the same, and the note says that the lift with a longer table is not known.

The script `validation/v1_panel_short_table.py` solves rectangular wings with a
short table and with the complete table of the same section. The first table is for
the 3D panel method:

:::{include} ../_measured.inc
:start-after: <!-- v1-panel-short-table:start -->
:end-before: <!-- v1-panel-short-table:end -->
:::

The second table is for the vortex lattice and the lifting line:

:::{include} ../_measured.inc
:start-after: <!-- v1-lattice-short-table:start -->
:end-before: <!-- v1-lattice-short-table:end -->
:::

The third table is for the vortex lattice and the lifting line near the ground:

:::{include} ../_measured.inc
:start-after: <!-- v1-ground-short-table:start -->
:end-before: <!-- v1-ground-short-table:end -->
:::

The rule has these limits:

- It checks the lift only. The error of the induced drag is larger than the error of
  the lift. The moments and the side force can be far wrong with the right lift, for
  example on a wing with a roll rate, or when only a tail or a fin has a short table.
  Do not use the drag, the side force and the moments of a result with strips
  outside their table, also when its lift error is below the limit.
- It does not see a stall past the end of the table, because the estimate continues
  the lift curve. When the lift of the section falls soon after the last point of the
  table, the lift of the wing can be far too large without the rating of this rule.
- It applies to a state that converged and has no strip past the largest lift of
  its polar table. Such a strip is deep in the stall, and the estimate has no
  meaning. The stall rule or the rule for a solve that did not converge then gives
  the rating UNRELIABLE. The stall point of the trust score can be at a smaller
  angle (see [Stall of a tabulated section polar](trust_score.md#stall-of-a-tabulated-section-polar)).
  A strip between the two keeps this rule: the note then says that the lift with a
  longer table is not known.
- A time history with section polars solves its own strip equations and does not
  make this estimate. A note gives the number of strips outside their table, but the
  rating does not change. Check the mean state with a steady solve.

## Two-variable decambering

Use `solve_viscous(..., model="vlm", decambering="two_variable")` with at
least two panels along the chord. The default is
`decambering="one_variable"`. The thick-surface solver keeps its own
moment correction and rejects the two-variable option.

The two-variable method of Mukherjee and Gopalarathnam (2006) uses
two changes in the camber line to match section lift and moment at
the same polar angle. Ventorum uses the linear slope of a parabolic
camber line (Glauert 1926, Katz and Plotkin 2001). This gives a second
mode on any lattice with at least two panels along the chord.

On each strip the first angle $\delta_1$ [rad] is the uniform correction.
The second angle $\delta_2$ [rad] sets the change in slope along the
chord. The section angle follows from the lift law of the same decambered
section that sets the lattice boundary condition. Thus the zero-lift
shift must come from the slope applied to the panels.

In Ventorum the linear section includes the flap turn in its panel
angles. Its points stay on the clean mean line. The slope at panel $i$
is therefore $g_i=\xi_i-1/2$, with $\xi_i$ from the clean control point
$P_f$ above. Apply this slope to the same panel in 3D. The change in
onset angle [rad] is

$$-\left[\delta_1+(\xi_i-1/2)\delta_2\right].$$

The second set of right-hand sides is the first set multiplied row by
row by $g_i$. Using the turned point to compute $g_i$ would add a turn
of $-(\xi_{i,\mathrm{turned}}-\xi_i)\delta_2$ behind the hinge with no
corresponding term in the section law. Only the slope uses the clean
coordinate. The 3D influence matrix, boundary normals and moment arms
still use the deflected lattice.

The same LU factors give both sets of circulation responses.
The lift uses the sum of the bound circulations. Their first
moment gives the strip pitching-moment coefficient

$$C_{m,j}=-\frac{2}{U_j c_j}
\sum_{i\in j}\Gamma_i\left(\xi_{b,i}-1/4\right),$$

where $\xi_{b,i}$ uses the midpoint of the bound vortex and $U_j$ [m/s]
is the onset speed at the strip quarter chord. A force aft of the quarter
chord gives a negative moment for positive lift. The final loads use the
vortex forces with the local velocity. They include no additional polar
couple. Thus `Cm_section`, which reports only the added couple on a
lattice, is zero here. The circulation moment can differ from the
moment of the three-dimensional forces.

**Lifting line and one chordwise panel.** A single bound vortex at the
quarter chord has no moment arm about that point. Its circulation cannot
give the section pitching moment. Mukherjee, Gopalarathnam and Kim (2003)
set $\delta_2=0$ in this case. Use `decambering="one_variable"` for the
lifting line and for a vortex lattice with `n_chord=1`. An explicit
request for two variables raises `InputError`.

**Zero-lift shift.** Both modes change the zero-lift angle. In
Glauert's thin-airfoil theory the slope $\xi-1/2=-\cos\theta/2$ gives
$\Delta C_l=-\pi\delta_2/2$ and $\Delta C_m=\pi\delta_2/8$.
With a lift slope of $2\pi$ per radian, the second mode therefore
shifts the zero-lift angle by $\delta_2/4$ [rad].

For each strip, use the same discrete 2D section that gives $a_j$ and
$\alpha_{0,j}$. Include its ground images when the polar uses height.
Let $\Gamma_\alpha$ be its response to unit incidence. Solve one more
right-hand side with the same factors. Multiply the unit incidence
right-hand side at each section control point by the same $g_i$ to get
the response $\Gamma_2$. The ratio of the two lift responses is

$$k_j=\frac{\sum_{i\in j}\Gamma_{2,i}}{\sum_{i\in j}\Gamma_{\alpha,i}}.$$

With Ventorum's sign for the onset turn, the change of section lift
at fixed angle is $-a_j(\delta_{1,j}+k_j\delta_{2,j})$. Invert this
section law as in Mukherjee, Gopalarathnam and Kim (2003, Eq. 10).
Both polar reads use

$$\alpha_{v,j}=\alpha_{0,j}+\frac{C_{l,\mathrm{inv},j}}{a_j}
+\delta_{1,j}+k_j\delta_{2,j}.$$

If the polar lift follows the section lift law, the lift residual
requires $\delta_{1,j}+k_j\delta_{2,j}=0$. Omitting the second shift
adds a false change in lift when the moment changes. This error also
occurs on a straight wing.

**Polar targets.** Supply a quarter-chord moment curve (`Cm_data` on a
tabulated polar) or a constant `Cm0` on a linear airfoil. The lift
target keeps its flap offset. The moment target is

$$C_{m,\mathrm{target}}=C_{m,\mathrm{polar}}(\alpha_v)
+\Delta C_{m,\mathrm{mesh}}-\Delta C_{m,\mathrm{TA}}.$$

For a chordwise flap, the mesh increment is the flapped minus clean
moment at zero incidence from the same discrete section used for the
lift reference. The thin-airfoil increment is the Glauert moment
derivative times $\phi\kappa$. This keeps the mesh error in the flap
moment out of the camber correction. Both increments are zero without a
chordwise flap.

### Finite-wing moment and free tips

Direct comparison of the wing strip moment with a polar moment
can impose a finite moment at a free tip. At the tip of a
rectangular wing, the pressure jump tends to zero. Tuck (1993, Sec. 5)
finds a square-root dependence of circulation on distance to the tip
in the large aspect ratio limit. The chordwise shape of the loading
also changes. Its first moment must unload. Imposing a finite airfoil
moment on the last strip can then require an unbounded turn as the
strip narrows. The rectangular-wing result supplies no universal
spanwise factor for a swept or tapered wing.

Stadlberger (2016, Sec. 3.5.2) corrects the polar coefficients
by the difference between the 3D potential result and the expected
2D result for the current camber. Ventorum adapts the moment part of
this correction. Stadlberger inverts a 2D map of both coefficients.
Here the angle comes from the lift law above. Thus the expected 2D
lift already equals the strip lift. Keep the lift equation unchanged.
On **every** strip, the moment residual is

$$r_m=C_{m,\mathrm{wing}}-
\left[C_{m,\mathrm{target}}+
      (C_{m,\mathrm{wing}}-C_{m,\mathrm{expected}})\right]
=C_{m,\mathrm{expected}}-C_{m,\mathrm{target}}.$$

This cancellation removes the weak 3D moment response from the
inverse problem. The polar still sets the camber on the last strip.
The same camber acts on the full lattice, which sets the wing loads.
There is no span cutoff, fitted tip factor or extra moment couple.

Use the same discrete section, including images, as for the zero-lift
shift. Let $M(g)=-2\sum_i(\xi_{q,i}-1/4)g_i/c$ be the section moment
functional for circulation per unit speed $g$ [m] at clean bound
locations $\xi_{q,i}$. Write $M_\theta$, $M_\alpha$ and $M_2$ for its
values on the panel-angle solution and the two incidence responses.
The latter two values are per radian. At the polar angle $\alpha_v$
the equivalent section has moment

$$\begin{aligned}
C_{m,\mathrm{expected}}
 &= M_\theta+M_\alpha(\alpha_v-\delta_1)-M_2\delta_2 \\
 &= \underbrace{M_\theta+\alpha_0 M_\alpha}_{b}
    +\underbrace{(M_\alpha/a)}_{s} C_{l,\mathrm{inv}}
    +\underbrace{(k M_\alpha-M_2)}_{t}\delta_2 .
\end{aligned}$$

The uniform turn cancels at fixed lift. Keep the lift term because
ground images and camber can give a nonzero $M_\alpha$. This equation
also retains the flap increment exactly once. The 2D section gives
all three coefficients from its existing right-hand sides.

Write $x=(\delta_1,\delta_2)$ and stack the wing lift and expected
section moment as $f=f_0-Dx$. Write $D_l$ for the lift rows of $D$.
The moment intercept is $b+s C_{l,\mathrm{inv}}(0)$ on each strip.
The moment rows are
$D_m=\operatorname{diag}(s)D_l-[0\;\operatorname{diag}(t)]$.
The derivative of
the polar angles is
$H=[I\;\operatorname{diag}(k)]-\operatorname{diag}(1/a)D_l$.
For either coefficient $q$ with polar slope $m_q$ [1/rad], the residual is the
computed coefficient minus its target. Its Jacobian rows are
$-D_q-\operatorname{diag}(m_q)H$. The polar slopes are zero outside
the table. The largest absolute residual of either coefficient must
fall below `tol`. A sweep carries both angles forward. The branch search
changes the starting value of $\delta_1$ and keeps the current $\delta_2$.

**Limits.** Convergence tests the two section equations. It does not
verify the sectional data or the local 3D pressure distribution.
The linear section assumes small changes of angle. Neither the section
model nor the correction describes separation of a tip vortex or
nonlinear vortex lift on a swept wing.

Ventorum checks the maximum absolute change of angle on the chord,
$|\delta_1|+|\delta_2|/2$ [rad]. A turn of at least 90 deg gives a
trust warning, and the [limit of the correction](#limit-of-the-correction)
applies: the state is reported as not converged, except for an attached
wing with a polar table that is too short.
If a trial leaves the principal range of signed angles
($-\pi$ to $\pi$), the solver limits this trial and all later trials of
this solve to the forward half-plane. On each strip that exceeds 90 deg,
it scales both modes by the same factor to reach 90 deg. This numerical
guard leaves the polar targets unchanged. The solver evaluates both
section residuals after the limit. A residual above
the tolerance means the solution did not converge. After such a trial a
held tip strip cannot reach a turn above 90 deg. A wing with a table that is
too short then does not converge, although the one-variable mode keeps its
result. Check the strip loads and residuals when you refine the mesh.

The result stores both angles in `details["delta"]` and `details["delta2"]`
[rad]. The dimensionless moments in `details` have these meanings.

- `cm_inviscid` is the actual 3D circulation moment of the strip.
- `cm_expected` is the moment of the equivalent 2D section.
- `cm_viscous` is the polar moment plus `cm_flap_offset`.

Use `cm_expected - cm_viscous` to check the moment residual.
The difference `cm_inviscid - cm_expected` measures the finite-wing
correction. It can be large at the tip even when the residual is zero.

The refinement tests in `tests/test_viscous_decambering.py` check
integrated forces and moments, fixed span stations and tip unloading.
For the attached cases where direct matching converged, they also
compare strips at $|\eta|\leq 0.8$. The lift bound is the change for
0.1 deg at $2\pi$ per radian. The absolute moment bound is 0.02,
the change for a unit lift moved by two percent of the chord.
These are regression limits for the test wings. They are not accuracy
estimates for other configurations.

## Section moment at fixed strip lift

Use this option to study the effect of a section moment change on a
given wing load. First solve the default one-variable coupling. Use
the same polar inputs, symmetry choice, Newton settings and sweep
order. Different polar entries on the two halves require the full
system in both modes. The force solution includes profile drag.
The moment read leaves wing and strip lift unchanged, bit for bit
on the same backend and at the same precision.

[J. C. Sivells and R. H. Neely (1947), NACA Report 865, Eqs. 18 and
19](https://ntrs.nasa.gov/api/citations/19930091938/downloads/19930091938.pdf#page=11)
read the quarter-chord moment at the local lift coefficient after
they solve for the span load. Their procedure separates this couple
from the moment of the forces. Ventorum uses that read after the
one-variable angle correction of Gallay and Laurendeau (2015,
Eqs. 19 to 21). It does not run the nonlinear lifting-line iteration
of Sivells and Neely.

For each strip, let $C_l^*$ be the solved pressure lift coefficient
of the panel method or the circulation lift coefficient of the lattice.
Use the same polar lift definition as in the lift residual. Find the
polar angle $\alpha_p$ [rad] and form the increment

$$
C_{l,\mathrm{polar}}(\alpha_p)=C_l^*,\qquad
\Delta C_m=C_{m,\mathrm{polar}}(\alpha_p)-C_{m,\mathrm{ref}}(C_l^*).
$$

The reference removes only the static 2D contribution already in the
wing moment. This adapts the difference between the wing and the
expected section moment in [K. F. Stadlberger (2016), Sec. 3.5.2,
Eqs. 3.57 and 3.58](https://mediatum.ub.tum.de/doc/1307255/1307255.pdf).
The fixed-lift read and the subtraction together are a Ventorum choice.

- **Panel method.** Invert the inviscid lift of the same cut and
  mesh at $C_l^*$. Evaluate its pressure moment at the resulting
  $\alpha_e$ [rad]. The 3D pressure moment stays in the result.
  The cut uses Morino closure even with pressure Kutta on the wing.
  The difference between closures can affect the actual strip
  moment on a finite chordwise mesh, even at large aspect ratio.
- **Vortex lattice.** Use the discrete 2D moment at $C_l^*$ with
  both correction angles zero. Include the static airfoil couple
  of the geometry. With a resolved mean line this
  separate couple is zero. The section calculation includes the flap.
- **Lanchester–Prandtl lifting-line theory.** Use the static airfoil
  couple. For either lattice, keep the pitch damping of a single
  chordwise row.

Add $\Delta C_m$ to the pressure moment or the original static
airfoil couple in `Cm_section`. This replaces the one-variable
polar moment read. The wing totals include the moment of the vortex
forces. The change relative to the uncorrected couple [N m] is

$$
\Delta\mathbf M=\sum_j q_j S_j c_j \Delta C_{m,j}\,\mathbf e_j .
$$

Here $q_j$ [Pa] is the local onset dynamic pressure, $S_j$ [m$^2$]
is the strip area, $c_j$ [m] is the reporting chord and
$\mathbf e_j$ is the span axis of the strip. Both methods add the
section couples with the factors of the
[section couple](forces_and_moments.md#section-couple-of-a-strip):
the pressure of the onset in the section plane, and the sweep factor
on the part at zero lift. With flow along the span, each couple turns
normal to the onset, as there. `delta_cm` holds the applied increments.
All force arms, the wake, the induced drag and the profile drag stay
fixed.

**Limit of the check.** In 2D the reference plus the increment gives
the polar moment at the same lift. If the polar and the inviscid
section have different lift curves, $\alpha_p$ can differ from
$\alpha_e$. This option cannot also impose the polar lift at a
specified geometric incidence. On a finite wing the difference
between the wing and the 2D moment remains. A fixed lift can retain
an error in the original lift. The correction does not predict
separation or establish better agreement with experiment.

Use attached flow. The solver checks the rising interval that contains
the one-variable polar angle. If a table has a flat or falling interval,
the rising branch must contain the only rising zero-lift crossing.
The inverse stops at the first stall on each side. It checks the lift
with the selected polar method, including custom pressure and
circulation methods.

The solver inverts the standard linear law analytically. A subclass
can override `Cl` and supply a curved lift law. In that case the
solver follows the public method from the force angle towards zero
lift and the target lift. It checks for a rise at the force angle
and at the root. Between these angles it samples the curve at the
source grid spacing and solves for the target in a bracket.
The search stays in the forward half-plane. Sampling cannot detect
every turn between samples. The flag `inverse unavailable` means that
the solver could not verify the inverse and found no evidence of stall.

The one-variable solve extends live tables.
The moment read uses only the resulting knots. It does not request a
second extension or extrapolate. The coverage masks describe the
force solve. The moment check also tests gaps at the inverse angle.
Before a blend and after an extension, the fixed-lift option checks
each component for nonfinite moment data. It excludes a bad moment
column from the shared interpolation. It keeps the lift and drag
data and reports `nonfinite Cm` on the affected strips. The original
polar retains its data and calibration.

Check `details["alpha_polar"]` [rad] for the lookup angle
(NaN if the inverse is unavailable). The one-variable values of
`alpha_eff` and `delta` [rad] stay in the result. The equivalent
section angle is their difference. The section relation has no
compressibility correction at nonzero Mach. The fields
`cm_section_inviscid` and `delta_cm` give the reference and increment.
`delta_cm` is the applied increment: on a swept or sideslipping strip, it
has the factors of the
[section couple](forces_and_moments.md#section-couple-of-a-strip).
Missing or nonfinite moment data, a held end value, a gap, an
unavailable lift or a failed panel reference prevent the correction.
A measured zero is valid. Check `moment_applied` and `strip_flags`
before using the result. The convergence flag and trust score refer
to the force solve.
See `tests/test_viscous_fixed_lift.py` for section and refinement checks.

## Factorizations and sweeps

Strip polar interpolation is memoized for the duration of one viscous call.
The key uses the polar identity, exact Reynolds number, flap deflection and
hinge, and the height when the table has a height axis. A deflected single
airfoil uses its identity, deflection and hinge. Equal inputs share a polar
object across strips and conditions. Gap notes keep the counts of the
separate strip reads. The memo does not persist between viscous calls.

Each condition assembles the system matrix of its lattice. When the matrix is the same as in the previous condition, its LU factors are used again; otherwise it is factorized. With the default free-stream wake the wake direction, and so the matrix, depends on the angle of attack: a sweep factorizes once per condition. With `wake_alignment="body"` out of ground effect the matrix does not change, and a sweep factorizes once. The result reports the real count (`details["factorization_count"]`, the number of factorizations of the whole call, and `details["factorized"]` per condition). Within one condition, the response matrix $D$, the iteration and the branch search use the same factors.

A sweep first runs up from the smallest non-negative angle. It then
runs down through the negative angles. The first non-negative result,
if it converged, starts both directions. Each primary iteration uses
the last converged primary correction in its direction. The lifting
line also saves the last clean correction from either a primary solve
or a restart for the pass with stall tags. A clean correction passes
the restart range and span checks below. A restart cannot change the
start of a later primary solve.

With `hysteresis=True` (default False; model `"vlm"` or `"llt"`), the
call then makes one more pass: every condition again, in descending
angle order, started from the result at the highest angle. If the top
condition did not converge, the down branch starts from the highest
converged lower condition and the entry records `start = "cold"`; else
`start = "top"`. The returned results stay those of the first pass, in
the input order. `details["hysteresis"]` of each result has the common
schema of the three solvers: `branch`, `other` ($C_L$, $C_{D_i}$, $C_m$,
convergence and angle [deg] of the other branch), `difference` (signed
other minus this branch), `differ` (True when both branches converged
and $|\Delta C_L|$ is above `tolerance`), `tolerance`
(`BRANCH_CL_DIFFERENCE`, $10^{-3}$), `range_deg` (lowest and highest
differing angle [deg], or None), `differing_deg` (the list of differing
angles [deg]), `start` and `other_result` (the full other-branch
result). A difference means that the steady solution depends on the
direction of the sweep.

The down branch is this sequence, not a strict adjacent continuation:
the primary correction start changes only after a clean converged
condition without restarts, so a condition can start from the last
clean correction two angles away. The down pass also repeats the branch
search of the condition. For negative angles the first pass already
runs downward from 0 deg, so the descending pass does not explore a
negative-stall loop; both passes use the same start rule there.

With `hysteresis=True`, a differing pair sets the `post_stall_branch`
cap (0.35) on both branches and adds the down root to
`details["branches"]` when it is a new root. One record is kept for each
root: the branch count note gives the full count and one consolidated
note goes into `details["notes"]` and `totals.trust.warnings`. With one
condition no descending pass runs; the result carries a note that says
so. The option needs at least two conditions and costs one more solve
per condition.

With `SolverSettings.asymmetric_seed` in (0, 1) (public unit deg), the
V1 lattice coupling starts from the correction
$\delta_i \leftarrow \delta_i + s\,\operatorname{sign}(y_i)$ on all
strips (`use_symmetry=False`). The offset is applied to every case of a
seeded pass except the exact top start of the down branch when the top
converged. Each result of a seeded pass reports
`details["asymmetry"]` and a note that a seed selects a root and cannot
prove that no asymmetric root exists. The default zero seed keeps the
path and results unchanged. The panel model and V2 refuse the option.

An asymmetric root found by a seed on a symmetric case is the same
evidence as a hysteresis pair when the symmetric root of the same
condition also converges. When a seeded result converged, its asymmetry
measure is above the stated limit $10^{-3}$ and the unseeded (symmetric)
root of the same condition also converges, V1 applies the post-stall
branch rule: it sets the `post_stall_branch` cap (0.35) on the seeded
root and the symmetric root, puts the symmetric root into
`details["branches"]` when it is a new root, and writes one consolidated
note with the full root count into `details["notes"]` and
`totals.trust.warnings`. The limit $10^{-3}$ sits in the measured gap: a
seeded start that decays to the symmetric root has an asymmetry below
$10^{-6}$ (fold wing, 16 panels, 6 deg, seed 0.02), while the measured
asymmetric roots with V1 are 0.019 to 0.56. The solver solves the
unseeded start once for each condition when it is needed and reuses it
for the other branch of a seeded sweep. One record and one note stay per
root, also when a hysteresis pair already exists: the branch list has
each distinct root once and the note gives the full count.

## Vortex-lattice restart past stall

Past the maximum of a lift curve, two section angles have the same lift. The
strip equations of the vortex lattice then have many roots, which differ in the
strips that are before and after the maximum. The Newton iteration with its
line search can stop between them, where the Jacobian is nearly singular and the
residual norm has a minimum that is not a root. When a vortex-lattice solve does
not converge and a strip is past a stall, the coupling restarts, in this order:

1. From the corrections of the neighbour condition of the sweep, when it
   converged (also a restarted one): first with half and then with full Newton
   steps and the nonmonotone line search of Grippo, Lampariello and Lucidi
   (1986). The search accepts a step when $\frac{1}{2}\|\mathbf{r}\|_2^2$ is
   below the largest of its last ten values less the Armijo term of the primary
   search. A restarted state then stays near the branch of the sweep.
2. From zero correction, with half and then with full Newton steps and the same
   search.
3. From the stalled and then the attached start of the branch search (see
   [Post-stall branches and honesty](#post-stall-branches-and-honesty)), as in the
   3D panel coupling.

Each restart takes at most `max_iter` steps. The first root that the
[limit of the correction](#limit-of-the-correction) does not refuse is the
result. Its note names the restart, and `details["recovery_runs"]`,
`details["recovery_residual_histories"]` and `details["primary_iterations"]`
record the restarts. A restart result does not start a later angle of a sweep.
A solve with an asymmetric seed does not restart, because a restart would drop
the seed. The descending pass of the hysteresis option and the unseeded
comparison of a seeded start do not restart. The comparison of the two passes
does not count an angle whose ascending result is restarted: a restart does not
change `range_deg` or `differing_deg`. When all restarts fail, the result keeps
the state of the failed solve.

The trust limits of a polar take the largest lift of its table as the stall. A
table can reach that lift again far past the stall, or lose lift before it. For
a restarted state, the [trust score](trust_score.md#rules) therefore counts as
past the stall each strip whose lift curve does not rise all the way from zero
lift to its angle. The rating is then LOW or UNRELIABLE. The 3D panel coupling
uses the same count for a state of its continuation.

A root in this range can have strips on both sides of the maximum in turn, and
other roots can exist. The roots depend on the last bits of the linear solves,
so different devices and precisions can reach different roots. Check the strip
angles and repeat with a finer mesh.

## Lifting-line restart past stall

The line search can stop at a nonzero residual where the lift curve
turns over. After a failed lifting-line solve with a post-stall strip,
try two methods in order. Both adapt the decambering method of
[Mukherjee and Gopalarathnam (2006)](https://doi.org/10.2514/1.15149).
[Wu, Gopalarathnam and Kim (2005, NASA NTRS 20050207439, pp. 2-3)](https://ntrs.nasa.gov/citations/20050207439)
describe the inclined trajectory and the stall tags of scheme 2.
The lifting line uses a single correction per strip.

Let $c_j$ be the current strip lift coefficient, $a_j$ its inviscid
slope [1/rad] and $d_j=D_{jj}$ [1/rad]. If only correction $j$ changes
by $h$ [rad], the lift becomes $c_j-d_j h$ and the lookup angle changes
by $(1-d_j/a_j)h$ [rad]. This response is linear, so the diagonal of
$D$ gives the trajectory without a numerical perturbation. For a common
change of all corrections, use the row sum $\sum_k D_{jk}$ in place
of $d_j$.

### First method. Trajectory starts

Use the trajectory only to estimate starting corrections for the
ordinary Newton equations. Intersect the common trajectory with the
straight segments between polar knots. Choose the crossing nearest
the section zero-lift angle. Update the coupled lifts and repeat the
construction with the individual strip responses $D_{jj}$. Try this
start first. For the remaining starts, keep the common estimate only
on strips past their inviscid stall boundary. Set the other corrections
to zero. Increase the minimum angle past stall at each start.

Newton uses the original polar interpolation and strip residual at
each step. A usable root ends the search. The result note says
`trajectory starts`. If no start gives a usable root, try the second
method with its full budget.

### Second method. Stall tags

Start with the last clean correction in this sweep direction,
if available. Reuse the stall tags of a tagged solution. For other
solutions use the tags from their section angles. At each Newton step
solve for the angle $\alpha_t$ [rad] where the individual strip
trajectory intersects the interpolated polar $P_j$.

$$
 (1-d_j/a_j)P_j(\alpha_t)+d_j(\alpha_t-\alpha_{0,j})
 = c_j+d_j\delta_j .
$$

Use the same piecewise cubic and the same choice of circulation or
pressure lift as the strip equation. Check the range of each cubic,
including its interior extrema. Count a root at a shared knot once.
Keep the ordinary lift residual on a strip if the law does not use
PCHIP, the response is zero or the trajectory misses the table.

Apply the tag and contiguity rules of Wu, Gopalarathnam and Kim (p. 3).
Ventorum also handles negative stall and two crossings.

1. A single intersection sets the strip tag. Mark it as stalled past
   the angle of maximum lift or below the angle of minimum lift. Only
   an interior extremum counts.
2. For multiple intersections keep the previous tag. On each surface,
   switch a run of attached strips to stalled if each has multiple
   crossings and stalled strips bound the run on both sides. Include
   the mirror strips when the solver uses symmetry.
3. Count crossings from the zero-lift angle towards stall. This reverses
   the order at negative stall. Use the first for an attached tag and
   the third for a stalled tag. If only two exist, use the second for
   a stalled tag. Carry the tags to the next step.

Ventorum differentiates the selected target on its branch. With
$m_t=P'_j(\alpha_t)$ [1/rad], the residual is $c_j-P_j(\alpha_t)$.
Implicit differentiation of the intersection equation permits a row
scaling by $1-m_t/a_j+m_t/d_j$. The scaled Jacobian is the ordinary
strip Jacobian with $m_t$ in place of the slope at the current angle.
Backtracking still tests the original strip residual. Both that
residual and the unscaled trajectory residual must meet `tol`.

For further starts, estimate the effect of a common change of all
corrections. Update this estimate once with the coupled lifts.
Also try the wing incidence inside the inviscid stall boundary. Order
the strips by the angle past stall in the inviscid solution. Expand
the stalled start from the largest excess angle, with the margin of
the branch search. Alternate these starts with a contraction of the
common estimate towards zero. The last starts use the full stalled,
common, zero and individual strip estimates. Straight segments between
polar knots only supply initial estimates. A successful result note
says `stall tags`.

### Round-off and start order

The restart uses a margin of 64 times the machine epsilon of binary64.
Row sums, interpolation and subtraction of similar values can lose
several bits. The margin covers small differences in those operations
on the scale of one radian or one lift coefficient. It does not change
the polar, the Newton equations or the residual tolerance. The margin
and the tie rules below protect against ties that can occur on other
platforms or with other compilers and libraries. They do not change
the restart roots of the test cases on the reference machine.

For a straight segment, count a lift gap within the margin as zero
at a knot. Resolve ties in distance from zero lift in order of
increasing angle. Treat an angle within the margin of the stall angle
as on the boundary when setting a start tag. Sort the positive excess
angles above the margin. Group adjacent values within the margin
and move the entire group at once. This keeps a tied group from
consuming the budget in a different order. Keep the first acceptable
start in the prescribed order, subject to the continuation check.

### Acceptance and work limit

Both methods reject a held polar endpoint and a root that trips the
circulation oscillation rule of the trust score. That rule can miss
an isolated strip. Ventorum also checks the resolution of each interior
strip on the full span. Both steps to its neighbours must belong to
one surface. Exclude steps at control edges as in the circulation rule.

Use the conservative side of a tie. Exclude a restart within the
round-off margin of either table end. Count a circulation step at
the relative cutoff of the trust check as active, including steps
within the margin below it. Keep the same integer run limit.
Within the angular margin of an interior lift extremum, use the
post-stall flag at the knot, where the interpolated slope is zero.
Primary results keep their original stall flags in
`details["post_stall_strips"]`. The trust score applies the same
strip-spike test to the converged primary lifting-line root when it has
at least one post-stall strip. Alternative branches and attached-flow
results get no strip-spike test. For that test it resolves a post-stall flag
within the angular margin of an interior lift-extremum knot to the flag
at the knot, as the restart checks do. It adds the numerical penalty
0.40 (the same value as the saw-tooth penalty) with a warning that names
the full-span strip indices at the centre of
each spike. See `details["strip_spike"]` and
`details["strip_spike_strips"]`. The saw-tooth and strip-spike
penalties are independent numerical indicators: both add to the
`numerical` factor if both rules apply. The check changes no load and
no convergence flag. Thus at an exact tie with an interior
lift-extremum knot, a restart root can have a stored post-stall flag
that the primary result's stored mask does not set. The comparison
with the adjacent stored mask can then set a false `branch_change`.
This needs an angle within the margin of the knot, so the risk is low.

**One-strip regions.** Let $s_j$ be the final post-stall flag, either
zero or one. Reject the root if
$|s_{j-1}-2s_j+s_{j+1}|=2$. This is the largest possible second
difference of a binary flag. It identifies a single stalled strip
between attached strips or a single attached strip between stalled
strips. There is no second sample inside the region to resolve its
spanwise variation.

**Angle spikes.** A peak or dip can also occur within one stall state.
Let $w_j$ and $c_{j,\mathrm{chord}}$ be the strip width and chord [m].
Use centre spacing $h_{j+1/2}=(w_j+w_{j+1})/2$ [m] and calculate

$$
 g_{j+1/2}=\frac{\alpha_{v,j+1}-\alpha_{v,j}}{h_{j+1/2}},
 \qquad
 G_j=\frac{\max P_j-\min P_j}{a_j c_{j,\mathrm{chord}}}
 \quad [\mathrm{rad/m}].
$$

Here $P_j$ is the lift table used in the residual. Its full lift
range divided by the linear section slope $a_j$ gives an equivalent
angle range [rad]. Use one chord as the spanwise reference length.
Reject a turn when the two gradients have opposite signs and
$\min(|g_{j-1/2}|,|g_{j+1/2}|)>G_j$. On **both** sides the linear
section would traverse its entire tabulated lift range in less than
a chord. A monotone change at the stall boundary can be steep on one
side without triggering this test. A smooth extremum has smaller
gradients as the mesh resolves it. A spike of fixed amplitude on a
single strip gives larger gradients as the spacing decreases. Skip
this gradient test when the centre strip has no lift table. In the
comparison of each angle step with $hG_j$ [rad], count a tie within
the angular margin as a sharp step.

These are Ventorum resolution checks. They can reject a real narrow
stall region. They give no proof of physical accuracy. Apply them
to restart candidates, their continuation and the selection of a
clean start. After a rejection, try the next candidate. Keep the
original equations and primary roots. The trust score also applies
the same strip-spike test to the converged primary post-stall root, with
the same post-stall tie rule at an interior lift extremum. A spike
gives the penalty 0.40 in the `numerical` factor and a warning that
names the centre strip indices. It changes no load or convergence
flag. A restart root cannot have a spike because the restart rejects
it. A root that also trips the saw-tooth rule gets both independent
numerical penalties.

### Continuation at a restart

Check the first acceptable restart against the adjacent clean
solution in the sweep direction. Do not cross a failed condition
or a primary solution that fails a range or span check.
The tagged start can still use an earlier clean solution. For
the check, keep the new response matrix $D$ and polars. Let
$\delta_p$ [rad] and $C_p$ [-] be the previous correction and strip
lift vectors. Reconstruct $C_p$ from the previous linear section law.
The load offset $q=C_p-(C_0-D\delta_p)$ [-] restores that lift at
$\delta_p$, where $C_0$ is the new uncorrected strip lift vector.
Use ordinary Newton with the strip lift

$$
 C(\delta,t)=C_0-D\delta+(1-t)q,
 \qquad t=1/4,\ 1/2,\ 3/4,\ 1 .
$$

Start each increment at the preceding solution. This approximates
small steps in incidence without new lattice factorizations. The
last increment solves the exact new equations. Stop the check if
any increment fails. Retain the restart in that case.

Compare the continued root with the restart at the **same** incidence.
Use the larger of the absolute difference in wing lift coefficient
and $\max_j a_j|\Delta\alpha_{v,j}|$. The latter compares strip angles
in units of lift coefficient and detects differences that cancel in
the total. Keep the restart on a tie within the round-off margin.
If this measure exceeds `BRANCH_CL_DIFFERENCE` by more than the margin, set
`branch_change` and report the comparison in the notes. Prefer the
continued root if it passes all restart checks. Otherwise keep the
restart and report why the continued root failed. If both pass and
their wing lift coefficients differ by more than the branch threshold
plus the margin, include both in `branches`. The usual branch search
runs separately.

The primary solve and each restart method have separate limits of
`max_iter` steps. All starts of one method share its limit. A new start
costs one step. The continuation check has four increments of at most
eight Newton steps each. `continuation_iterations` gives the number of
accepted Newton steps in the check. `continuation_CL` gives the final
wing lift coefficient [-] if all increments converge, even if the
continued root fails a span or range check.

`iterations` and `details["viscous_iterations"]` count the primary steps,
the starts and the accepted steps of every restart attempt. If the
continued root replaces the restart, include all four increments and
their starts in the history and count. The upper bound is then
`3 * max_iter + 36`. Otherwise the bound is `3 * max_iter`. The count
excludes unused continuation checks, line search trials and the separate
branch search. The branch search can run two more solves of up to
`max_iter` steps each. If a live polar needs an extension, the primary
solve runs again. Only the run with the extended polar counts.

After a restart, see `primary_iterations`, `recovery_runs`,
`recovery_residual_histories`, `rejected_sawtooth` and `rejected_spikes`
in `details`. The rejection counts refer to restart attempts. Count
a root with both defects under circulation. On failure the history
describes the returned state. If the solver found an oscillating root
inside the table, it shows the first such root for diagnosis only.
In this case `primary_residual_history` gives the primary history and
the warning reports the last primary residual. Otherwise the solver
shows the failed primary iterate. Both failures have `converged=False`
and the non-convergence penalty. No rejected root supplies a sweep
start. A change in `post_stall_strips` between adjacent converged
conditions also sets `branch_change`. This can indicate the progress
of stall.

### Known limits on the rectangular wing

The regression uses `make_rectangular_wing()` and the completed section
in `tests/test_post_stall_polar.py`. With either section point, individual
conditions and sweeps can fail past stall. Refinement can reveal
isolated strips or steep turns. On the reference machine, a change
of the incidence by a few ulp gives the same set of converged angles
and the same roots with and without the round-off margins and tie
rules above. All differences that remain come from the primary
Newton path.

The primary Newton iteration can amplify round-off before a restart
begins. On the coarse quarter-chord mesh, a few ulp of incidence
can change whether the primary solve converges at 22 deg. The
converged primary root has oscillating circulation and a strip spike.
The restart checks exclude that root. If the primary solve fails,
the sweep can then fail through 25 deg and reach different primary
roots at higher angles. The restart does not change a converged
primary result or the start of the next primary solve. Check the
trust warnings even when all angles converge.

In the Weissinger sweep, the roots at 23 and 24 deg are on different
branches. Both are restart roots, both pass the circulation check and
both have the same post-stall strip pattern. A continuation of the
23 deg root in small steps of incidence reaches a different root at
24 deg, and one strip angle moves in the opposite direction. The mask
of post-stall strips cannot detect this type of branch change. The
continuation check reports it. The continued root fails the circulation
check, so the solver retains the restart. Inspect the strip angles even
when `branch_change` is false. Primary solves do not run this check,
and a short continuation can fail or reach another branch.

Compare lift only on meshes that have a solution. A failed search
does not prove that a solution is absent. A small residual does not
establish physical accuracy.

## Post-stall branches and honesty

The trust score uses the error model of the base solver. The stall
warning identifies the viscous coupling and the risk that different
starting angles give different solutions. When a polar has no stall
limit for the loaded side, the fixed limits still apply. At severe
stall risk with linear section polars, the warning states that the
polar has no stall and the coupling over-predicts lift.

A strip with $m_j \le 0$ at the solution has the flag `"post-stall, non-unique"`. Then the solver also runs from a stalled start (every strip $5$ deg above the angle of the Cl maximum of its polar) and from an attached start (every strip $5$ deg below it). Only an interior Cl maximum of a table is a stall. A maximum at an end of the table is not a stall: the table can stop before the stall, for example a ground polar that stops where the section touches the ground. A strip with such a polar keeps its angle in the two starts. These starts take the largest lift of the table as the stall. The trust score takes the first real lift peak instead (see [Stall of a tabulated section polar](trust_score.md#stall-of-a-tabulated-section-polar)).

A tabulated polar gives its end values outside its table, so the slope there is zero. A strip whose angle is outside its table, and that did not pass an interior Cl maximum (or minimum) of the table, has the flag `"outside polar table"`, not the post-stall flag. The minimum is the negative stall, so it must be at a smaller angle than the maximum, or the lift there must be negative. In a table that starts above its zero-lift angle, the lift past the stall can be smaller than at the first point. This minimum is not a stall of the strips below the table. `details["outside_table_strips"]` marks these strips. Such strips alone do not start the branch search. The trust score warns about them (the polar note of the trust score). Every other converged solution whose CL differs by more than $10^{-3}$ (`BRANCH_CL_DIFFERENCE`) is a branch: `details["branches"]` holds all of them (the first is the main result), `details["non_unique"]` is true, and the trust score gets the penalty `POST_STALL_BRANCH_PENALTY`.

Only converged solutions form branches. When the main iteration and its restarts do not converge, the result has `converged=False`, a warning and a note, no branch search and no branch verdict.

**Policy when the coupling does not converge.** The coupling does not raise
an error or fall back to the inviscid result. Except for the diagnostic
lifting-line root above, it returns the last accepted iterate of the primary
solve. Each accepted step of this solve lowers
$\frac{1}{2}\|\mathbf{r}\|_2^2$. A pass stops at its iteration limit or when
it cannot find a step that lowers the residual. The vortex lattice then
restarts when a strip is past a stall (see
[Vortex-lattice restart past stall](#vortex-lattice-restart-past-stall)). The
result has the following data.

- `converged=False`, and the residual history in `details["viscous_residual_history"]`;
- one `RuntimeWarning` and a note in `details["notes"]` that give the iteration count, the largest strip residual and the tolerance;
- the trust penalty of a solver that did not converge (`evaluate_aerodynamic_trust` with `converged=False`), with its warning in the trust report;
- no branch search and no branch verdict.

A state that the [limit of the correction](#limit-of-the-correction)
refuses has the same data. Its residual is below the tolerance, and its
warning and note also give the largest correction and the number of strips.

The thick-surface coupling first tries the stalled and the attached starts within the remaining iterations when a strip of the last iterate is post-stall, and then the continuation past the table ends when a strip is outside its table (see [Pressure residual and Jacobian](#pressure-residual-and-jacobian)); if one of them converges, it is the result. In a sweep, a condition that did not converge does not give the start of the next condition. This is the policy of all V1 couplings (vortex lattice, lifting line and thick surface): use such a result only with its warning.

## Profile drag

The profile drag comes from the polar Cd of each strip at its viscous section angle $\alpha_{v,j}$ and Reynolds number, with the local speed $|\mathbf W_j|$ of its section ([Speed of the profile drag](forces_and_moments.md#speed-of-the-profile-drag)), integrated over the span:

$$C_{D_p} = \frac{1}{S_\text{ref}} \sum_j \frac{|\mathbf W_j|^2}{V_\infty^2} \, C_{d,j}(\alpha_{v,j}, Re_j) \, c_j \, \Delta y_j.$$

It is reported as `totals.CDp`, apart from the induced drag `totals.CDi` (Trefftz plane); `totals.CD_total` is their sum.

## Section polars

- `PolarTable`: the polar at the strip Reynolds number and flap deflection [deg] (and the strip height h/c [-] with a height axis). The flap hinge of the table must be the hinge of the control.
- A section polar source (XFOIL or Ventorum-2D): the strip section comes from `WingSection.shape` or from a NACA designation in the name of the section airfoil. A strip without a section shape is refused: there is no default section. The flap is `(hinge_x_c, 0.5, deflection_deg)` of the control (hinge height at half the local thickness). A source with ground support also gets the strip height. Between two sections with different shapes, the two polars are blended linearly. A section shape with a stored reference geometry (for example a pre-flapped shape, whose reference is the chord line of the section before the deflection) goes to Ventorum-2D as the shape, mapped to unit chord with its reference; a source that takes points only (XFOIL) gets the points.
- **Alpha frames of a source polar.** The vortex-lattice mean line and the 2D source measure the angle of attack from two different lines. The lattice section is the mean line of the section after `AirfoilShape.normalized`: its chord line runs from the point farthest from the trailing-edge midpoint to that midpoint, and the map turns this line onto the x axis. The 2D source gets the section after `AirfoilShape.to_unit_chord`: the map moves and scales the section but does not turn it, so the source measures the angle from the x axis of the section as given (for a NACA section, the chord line of the NACA definition from (0, 0) to (1, 0)). When the farthest point is not on the x axis, the two frames differ by the angle of the lattice chord line to the x axis. For the 161-point NACA sections of the generator this angle is 0.199 deg for NACA 4412 and 0.197 deg for NACA 6412 and NACA 23012 (the lattice chord line is nose up against the x axis, so a source polar has its zero-lift angle about 0.2 deg more negative than the lattice section); it is zero for NACA 0012 and NACA 2412, whose farthest point is the origin. The coupling does not correct this difference: it is part of the section data of the source.
- A single `TabulatedAirfoil` or `LinearAirfoil`: used on every strip, with the Glauert flap shift on a deflected strip.
- A dict: maps a strip index, a surface name, a section airfoil name or `"default"` to one of the polars above. A key that matches none of them (for example a misspelt surface name) raises a `ValueError` that lists the valid keys. A strip without an entry uses the airfoil of its wing section; the result then has a trust note (and the lattice paths a `RuntimeWarning`).

### Optional post-stall completion

Use `ventorum.aero.polars.complete_post_stall` on a single section
table. This operation is off by default. It builds a fixed table and
keeps the sorted input knots and the original gap mask. The two end
points must be near stall. The method does not find stall or solve a
separated boundary layer.

**Deep stall.** L. A. Viterna and R. D. Corrigan give the
[post-stall force model](https://ntrs.nasa.gov/citations/19830010962)
in NASA CP-2230 (1982). The drag coefficient at normal incidence is

$$D=1.11+0.018\min(AR,50).$$

Here $AR$ is the supplied aspect ratio [-]. The finite blade correlation
is an estimate for a wing. A measured `cd_max` [-] replaces $D$.
The original model ends at 90 deg. It gives no reverse-flow branch.

Apply the equations separately at the negative and positive ends.
Let $\sigma$ be the sign of the angle, $a=|\alpha|$ [rad] and
$a_s=|\alpha_s|$ [rad] at the last input point on this side. Use the
signed input lift $C_{l,s}$ and the input drag $C_{d,s}$. Then

$$
\begin{aligned}
A &= (C_{l,s}-\sigma D\sin a_s\cos a_s)\sin a_s/\cos^2 a_s,\\
B &= (C_{d,s}-D\sin^2 a_s)/\cos a_s,\\
C_{l,V} &= \sigma D\sin a\cos a + A\cos^2 a/\sin a,\\
C_{d,V} &= D\sin^2 a+B\cos a .
\end{aligned}
$$

For a separate circulation lift, repeat the lift equation with the
circulation lift at the same end. This use of the equation is an
estimate. It does not model the influence of a wall on separated flow.

**Moment.** Use the centre of pressure of an inclined plate with free
streamlines from [Lord Rayleigh (1876)](https://doi.org/10.1080/14786447608639132).
Apply the normal force of the Viterna and Corrigan model at this point.
The moment about the quarter chord is positive nose up.

$$
\begin{aligned}
x_p/c &= \frac12-\frac{3\cos a}{4(4+\pi\sin a)},\\
C_{m,V} &= (1/4-x_p/c)(C_{l,V}\cos a+\sigma C_{d,V}\sin a).
\end{aligned}
$$

At 90 deg the resultant acts at mid-chord. Without input moment data,
the table keeps `Cm_data=None`. The ordinary section lookup then gives
zero. Do not infer a torsion load from that value.

**Transition.** B. Thwaites, *Incompressible Aerodynamics* (1960), and
[J. G. Leishman and T. S. Beddoes (1989)](https://doi.org/10.4050/JAHS.34.3.3)
relate the static normal force to a separation location $f$ in chord
fractions. Here $f=1$ means attached flow and $f=0$ means full
separation. The Kirchhoff multiplier is $K(f)=(1+\sqrt f)^2/4$.
Approximate the attached normal-force slope by the linear lift slope
$a_0$ [1/rad] of the input. Invert the relation at the matching point.

$$
C_{n,s}=C_{l,s}\cos a_s+\sigma C_{d,s}\sin a_s,\qquad
r=\sqrt{f_s}=2\sqrt{\operatorname{clip}\left(
\frac{C_{n,s}}{a_0(\alpha_s-\alpha_{L0})},1/4,1\right)}-1 .
$$

Ventorum uses this static relation as a blend. The transition width
$\Delta$ [rad] is `blend_deg` converted to radians. Set
$t=\operatorname{clip}((a-a_s)/\Delta,0,1)$, $h=(1-t)^2(1+2t)$ and
$\sqrt f=rh$. Normalise the part of $K$ above full separation.
For each coefficient $C$ use

$$
w=\frac{K(f)-K(0)}{K(f_s)-K(0)}=\frac{h(2+rh)}{2+r},\qquad
C=wC_s+(1-w)C_V .
$$

The last form also gives the limit $w=h$ at $r=0$. This interpolation
is a Ventorum choice. It uses no dynamic stall terms. The added points
include the end of each transition and both normal incidences. Their
spacing is at most 0.5 deg. A single shape-preserving cubic interpolant
(PCHIP) per coefficient makes the lookup $C^1$ at both joins and at
every interior knot. The slope can change in the last original interval.
The held value beyond each outer limit is only $C^0$ at the limit.

**Trust.** An exact end point of the input counts as input. The first
interval past it already uses the model. A blend counts each component
with positive weight. For each solution branch use the final angles,
including the final iterate of a failed solve. The `polar_completion`
penalty is $0.30\max(F_b,F_L)$ with the fractions of span and absolute
lift defined below. This is an uncalibrated cap rule. It is separate
from stall, gaps and a hold beyond 90 deg. The V1 lattice uses the
strip widths. If a result supplies only strip centres, the note marks
the shares as estimates. The estimate uses the spacing of the centres
on each surface, with equal weights for coincident centres. The
Fourier solver reads drag and moment at zero lift. The stall limits
of Cl for the stall rule come from the input points only. A maximum
at an input end counts as the stall limit. A model value never sets it.

### Coverage of the section angles

The load falls towards zero at a free tip. A section table can stop at
positive lift even when it includes negative angles. In this case a
constant end value can prevent the strip from unloading. The error can
change circulation and induced drag across the wing.

The coupling first solves with the supplied data. It checks the final
strip reads, including those of a stopped iteration. A trial step alone
does not change a polar. If a read lies outside a table or in a failed
interval, the coupling can request more points from a live source.
This includes a polar from the section source and an in-memory table
from `build_polar_table`. A file without the provider remains a fixed
table. The coupling does not infer settings from an airfoil name.

A live polar or table keeps its source link in memory. `copy.copy`,
`copy.deepcopy` and `clone()` keep the link, for a source polar and for
a table. A pickled, saved or loaded table, a polar made from new data
(for example with `dataclasses.replace`) and a table made with the
constructor hold data only. These are fixed. `PolarTable.at` of a live
table and the `polar` method of the Ventorum-2D and XFOIL sources return
a private subclass of `TabulatedAirfoil` that keeps the link. It has the
same data, the same interpolation and the same vectorised lookup as a
`TabulatedAirfoil`.

The source repeats the section calculation at the same Reynolds number,
flap, height and transition settings. The request uses the source angle
grid on the missing side. It includes the branch through zero lift and
angles for continuation from zero incidence. When a read lies past the
end of the source grid, the request continues at the grid step up to
that read. Thus no long interval without a solution enters the table.
A table repeats the solves at its grid nodes before interpolation in
Reynolds number, flap and height. The solver keeps the original valid knots. Ventorum-2D drops
failed points and rejects results with a near-wake sawtooth or a
transition rule violation. See [](ventorum_2d.md).

The extra section solves run in a thread pool with one worker less
than the CPU count. With Ventorum-2D sources and a measured
`panel2d_batch` plan in the machine profile, they use that plan. The
split does not change a result. A source failure that is a convergence
failure keeps the hold or the gap. Any other error of the source (for
example a missing executable) stops the solve and goes to the caller.

With new data the coupling repeats the iteration from the original
start. It reuses the wing response. A solve with all reads inside valid
intervals keeps its original interpolants. This matters because a new
knot can change the cubic slope in an adjacent interval.

An angle outside the available range uses the end values. An interval
across a failed request uses interpolation. `PolarTable.at` marks each
interval that bridges a missing grid point. A flap shift keeps the mask.
A blend counts a gap in either component with positive weight. The polar
warns once on a read in a gap. The existing diagnostic gives the strip,
polar and dropped angle counts, even if no final read lies in the gap.

Each branch reports `outside_table_strips` and `polar_gap_strips` in
full strip order. A read at an exact knot counts as neither. A hold
counts even when the stall flag takes precedence. The four fractions
in `details["polar_coverage"]` are dimensionless.

| Read | Fraction of span | Fraction of absolute lift |
| --- | --- | --- |
| Held at an end | `held_span` | `held_lift` |
| Inside a failed interval | `gap_span` | `gap_lift` |

Span uses the sum of strip widths [m]. Lift uses the sum of the
absolute local lift [N/m] times strip width [m]. This keeps opposite
loads from cancelling. With zero absolute lift the lift fractions are
zero. A refused pressure solve has no strip solution and reports
`None` for coverage.

When the coupling extends a polar, the result has a note and
`details["polar_extended"]`: one entry for each extended polar with its
name, its Reynolds number and the new knots `new_alpha_deg` [deg]. The
list is empty when no extension occurred. The data of the user's polar
or table object do not change.

The [trust score](trust_score.md) gives the full range penalty of 0.30
when any strip holds an end value. A held tip can change the
circulation and the induced drag of the whole wing, so a small held
span fraction does not give a small error. Reads inside failed intervals
alone give 0.30 times the larger of `gap_span` and `gap_lift`. There the
value comes from an interpolation between two solved neighbours. A
converged iteration can still have a coverage penalty.

### Optional mesh refinement for missing section data

If a section solve fails before its lift reaches zero, a finer section
mesh can recover data for the outer strips. A held lift value changes
the circulation. Thus the effect can appear in the Trefftz drag as well
as in the integral of section drag. See [J. C. Sivells and R. H. Neely
(1947), NACA Report 865](https://ntrs.nasa.gov/citations/19930091938)
for the section loads and the profile drag integral.

Supply a live polar from `Ventorum2DPolarSource`. Set `n_panels` to a
larger section panel count. Use the retry for a polar that misses zero
lift or when a strip reads inside a gap. Pass the result to the wing
solver.

```python
from ventorum.viscous.polar_refinement import refine_polar_coverage

polar = refine_polar_coverage(polar, n_panels=240)
```

The function checks the pressure lift and the circulation lift
separately. For each lift coefficient it measures the distance from
zero to the range of the solved values. If both ranges include zero
and no interior gap exists, it returns the input without a solve.
Otherwise it repeats the original angle requests on the finer mesh.
It keeps the same Reynolds number, transition settings, flap and
height. For a NACA designation, the retry generates the analytic shape
at the finer count. For a coordinate section, the retry repanels the
same points. The viscous
section method follows [M. Drela and M. B. Giles
(1987)](https://people.maths.ox.ac.uk/~gilesm/files/aiaa87b.pdf).

The new polar must retain every solved angle. Neither lift range can
lose coverage of zero. If a lift range misses zero, the new polar must
add an angle on the side where the distance decreases. Otherwise it
must recover a knot inside a gap. If the checks pass, all coefficients
come from the finer mesh. Otherwise the function returns the original
polar. Both polars keep their own source link and gap flags. To
compare fixed grids without further source requests, use
`dataclasses.replace(polar)`
on each result before the wing solve.

This is a coverage check only. A finer mesh can change the loads at
angles that both meshes solve. It can also leave a hold or a gap.
Compare the wing loads and the coverage fractions on both meshes.
The wing solver does not select this option automatically.

## Hardware

With [GPU execution](../user/how_to_gpu.md#viscous-coupling-v1), the
device assembles the influence matrix and solves the onset and strip
right-hand sides. The strip Newton iteration, section polar reads and
polar extension stay on the CPU. A new polar read uses the same wing
response. Fixed lift uses the one-variable strip response and
applies the section couple on the CPU. The moment-only panel
option uses the inviscid solve without a strip response matrix.

The GPU uses the selected precision for LU factorization. In float32,
the solver forms the residual $r=b-Ax$ in float64, solves for a correction
with the same float32 factors and updates $x$ in float64
([E. Carson and N. J. Higham, 2018, Algorithm 1.1](https://doi.org/10.1137/17M1140819)).
The lattice uses the matrix from its vortex kernels. The panel method
evaluates the original float64 influences in blocks of rows.

For float32, `details["dispatch"]["refinement_residual"]` gives the
largest relative residual $\|b-Ax\|/\|b\|$ of the checked columns, and
`details["dispatch"]["refinement_floor"]` gives the floor of the method.
Refinement with a float32 LU and float64 residuals converges when
$\kappa(A)\,u_{32}$ is well below 1, where $\kappa(A)$ is the condition
number of the system and $u_{32}\approx 6\times10^{-8}$ is the unit
round-off of float32. Each step then reduces the error by a factor of
about $\kappa(A)\,u_{32}$, until the residual reaches the float64
round-off level of the stored solution (Carson and Higham, 2018). The
floors are design constants and regression bounds:

| Path | Floor of the relative residual |
| --- | --- |
| Vortex lattice and linear lifting line with strip responses | $10^{-12}$ |
| 3D panel coupling (strip and wake columns) | $10^{-8}$ |
| 3D panel, `"moment_only"` | $10^{-4}$ |

The floors leave a wide margin over the refined residuals that the GPU
tests measure. Without refinement, the float32 residual is above the
floors of the lattice and of the panel coupling. The tests
`test_batch_lu_and_responses`, `test_ground_flap_rates`,
`test_auto_gpu_and_live_extension` and
`test_lattice_refinement_reaches_its_floor` in
`tests/test_viscous_gpu.py` assert that each float32 solve reaches the
floor of its method.

The moment-only option checks the unit solutions of the inviscid panel
solver. That solver rounds the refined solution to float32, so the option
keeps the float32 residual limit of the inviscid panel solve. A residual
above the floor shows that refinement did not converge, for example
because $\kappa(A)\,u_{32}$ is near 1. The result then gets a trust
warning and the rating is at most MODERATE. A residual above $10^{-3}$, or
a nonfinite residual, makes the rating UNRELIABLE. The factor
`float32_refinement` of the trust score records the score change. This
check concerns the linear solve. It cannot bound the error in the loads or
establish convergence of the strip iteration.

## Thick-surface panel coupling

By default, `solve_viscous(..., model="panel3d")` matches the pressure-integrated lift of
each reporting strip. It uses the existing body panel partition, including
tip and control closure panels. Its area-weighted strip lift is the lift
reported in `totals.CL`. The vortex-lattice and lifting-line paths keep
their own section models.

The panel coupling uses these published methods:

- M. J. Lighthill, "On Displacement Thickness", *Journal of Fluid
  Mechanics*, 4(4), 1958, pp. 383-392: the normal transpiration equivalent
  of a displacement of the flow boundary.
- L. Morino and C. C. Kuo, "Subsonic Potential Aerodynamics for Complex
  Configurations: A General Theory", *AIAA Journal*, 12(2), 1974,
  pp. 191-197: the interior Dirichlet formulation.
- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., 2001,
  chapters 11 and 12: source and doublet panels, surface pressure, and
  the Kutta condition. The method of images supplies the ground boundary.
- S. A. Kinnas and C. Y. Hsin, "Boundary Element Method for the Analysis
  of the Unsteady Flow Around Extreme Propeller Geometries", *AIAA
  Journal*, 30(3), 1992: iterative pressure Kutta closure.

### Source response and reuse of the factorization

The interior system is $A\mu=-B\sigma$, with
$\sigma_i=-\mathbf n_i\cdot\mathbf V_i$. A positive strip correction
$\delta_k$ [rad] reduces the section angle of strip $k$. To first order,

$$\Delta\mathbf V_i=-V_\infty\mathbf u_k\delta_k,
\qquad S_{ik}=V_\infty\mathbf n_i\cdot\mathbf u_k,
\quad i\in\mathcal P_k,$$

where $\mathbf u_k$ is the onset change per unit section angle of the
reporting section of strip $k$ (see "Section plane of a strip"). For a
planar strip $\mathbf u_k=\cos\beta[-\sin\alpha,0,\cos\alpha]^T$.
The change is applied to both the source boundary condition and the
tangential onset used for pressure. On a half mesh the mirrored panels
get the mirrored change. The ground images have the same source
strengths and reflected doublet geometry as the inviscid solver.

During each bounded source-matrix chunk, the assembly also accumulates

$$R_{x,:,k}=\sum_{i\in\mathcal P_k}B_{:,i}\sigma_{\mathrm{unit},i,0},
\qquad
R_{z,:,k}=\sum_{i\in\mathcal P_k}B_{:,i}\sigma_{\mathrm{unit},i,2},$$

and, when a span axis is not $+y$ (dihedral, fins), also
$R_{y,:,k}=\sum_{i\in\mathcal P_k}B_{:,i}\sigma_{\mathrm{unit},i,1}$.

No source matrix is retained and no influence pair is evaluated again
for the strip response. Before the Morino factors are released, the same
LU factors solve $U_x=-A^{-1}R_x$, $U_z=-A^{-1}R_z$ (and
$U_y=-A^{-1}R_y$). Then column $k$ of the doublet response is

$$G_{:,k}=-V_\infty\left(u_{k,x}U_{x,:,k}+u_{k,y}U_{y,:,k}
+u_{k,z}U_{z,:,k}\right),
\qquad \mu(\delta)=\mu_0+G\delta.$$

For planar strips this is
$G=V_\infty\cos\beta\left(\sin\alpha\,U_x-\cos\alpha\,U_z\right)$.

For a fixed free-air configuration, $\sum_kG_{:,k}=-\partial\mu/\partial\alpha$.
Every angle of a sweep uses these unit responses without another body
triangular solve. Response arrays count toward the factor pool budget
and are released with their configuration. The shared body source sums
also count toward that budget. As for the inviscid factor pool, a running
configuration may exceed the budget until its condition group finishes.
Only one condition's velocity-response columns are formed at a time.

### The thick section reference

The reporting section plane cuts the actual upper and lower mesh panels.
The resulting polygon is expressed in the clean chord frame. In free
air a 2D Morino solve on this polygon gives the lift slope at zero
incidence $a_{j,2D}$ [1/rad]. A Newton iteration on the pressure lift
curve gives the zero-lift angle $\alpha_{0,j,2D}$ [rad]. This is a
constant-source/doublet Dirichlet solve with the logarithmic 2D Green
function and a semi-infinite wake. It does not use the slope of the
viscous polar, a prescribed thin-airfoil slope, or a finite-span substitute.
Two unit onsets share one section factorization. Section factorizations
are separate from the 3D body factorization count.

The line and the lift curve of the cut polygon are properties of the
mesh. Their slope differs from the slope of the converged section by a
discretization error that falls about in proportion to the panel size
(first order in the mesh). The 3D strip lift has the same error. If the
polar were read directly, an identity polar (the polar equals the
converged inviscid 2D section) would not give zero correction on a
finite mesh: it would replace the mesh lift of the section by the
converged lift.

**Owner decision: the reference of the coupled 3D panel result is the
inviscid 3D panel result at the same mesh**, as for the vortex-lattice
coupling (see "Reference of a flapped vortex-lattice strip"). The
coupling therefore reads the departure of the polar from the converged
inviscid 2D section and adds it to the same-mesh 2D section (a defect
correction; the decambering idea of Mukherjee and Gopalarathnam 2006).
The target lift of strip $j$ is

$$c_{l,\mathrm{target},j}(\alpha_v)=C_{l,\mathrm{visc},j}(\alpha_v)
-C_{l,\mathrm{conv},j}(\alpha_v)+C_{l,\mathrm{mesh},j}(\alpha_v).$$

$C_{l,\mathrm{mesh},j}$ is the 2D Morino lift curve of the cut polygon
(the pitch curve with images when the polar holds the ground height).
$C_{l,\mathrm{conv},j}$ is the converged inviscid 2D lift of the same
cut section: the section plane cuts a mesh of the same surfaces (same
spanwise mesh, controls and root treatment) with
`SECTION_REFERENCE_PANELS` (128) cosine-spaced chordwise panels per
side, and Ventorum-2D (`ventorum.panel2d.solver.solve_inviscid`,
linear-strength vortex panels, second order in the panel size) solves
this polygon with the unit chord and the pivot and moment reference at
the quarter chord. Its `Cl` gives the pressure lift at every height.
In ground effect, the section pitches about the quarter chord at the height of the strip
section (the same pitch curve as the same-mesh reference). The solves
are at knots every `SECTION_REFERENCE_STEP` (0.5 deg) when they are first
needed, joined by a cubic Hermite interpolation with central-difference
knot slopes, so the curve and its slope are continuous. Outside the knots
at which the section clears the ground by 0.01 chord (and at most
60 deg), the curve is the tangent continuation. 128 panels per side give
$C_l$ within $10^{-4}$ of 256 panels per side, and the interpolation is
within $10^{-5}$ of a direct solve (NACA 0012, 10.25 deg, free air and
$h/c$ = 0.5; `tests/test_panel3d_v1_ground_reference.py` checks both).

Both 3D Kutta options use the same two section references. The Morino
solve on the actual cut supplies the inverse lift curve and the moment
about the quarter chord. Pressure Kutta adjusts the 3D wake. The fine
cut supplies only the lift and its slope in the target and its Jacobian.
At a closed edge, [Ventorum-2D](panel2d.md) keeps one stream-function
equation and extrapolates the mean outgoing speed. A change to this
condition can change the coupled loads even with a fixed polar. The
moment-only option skips the fine cut.

The resolution check for NACA 0012 applies to that section. On a
cambered section, a new cosine grid can change the polygon near the
trailing edge. To isolate the error of the lift solve,
`test_cambered_wing_section_references` bisects each panel of the
reference polygon and keeps all its corners.

A polar that equals the converged inviscid 2D section then gives zero
correction on any mesh, up to the difference between that polar and the
reference of the coupling. The tests check a CL correction below 0.1 %
at 72, 264 and 1056 panels in ground effect and at 8 and 40 chordwise
panels in free air, with the Ventorum-2D curves of a 100-point NACA 0012
in a 0.5 deg table as the polar. A polar that is the same-mesh section
itself now gets the mesh-error correction: its lift is that of the
coarse cut section, lower than the converged lift, so the coupled CL is
lower than the inviscid 3D panel CL by about the section mesh error.
The details `cl_polar`, `cl_section_converged` and `cl_section_mesh`
give the three parts of the target lift at $\alpha_{v,j}$, and
`cl_viscous` gives the target lift.

Surface gradients use adjacent panel values and least-squares node
values. The upper and lower trailing-edge connections are cut.
The same two unit responses give the inviscid section moment as a
quadratic in the sine and cosine of the section angle. If a polar has a
ground-height axis, the section reference includes the corresponding
source and doublet images. A free-air polar uses the free-air reference.

**Attitude of the ground reference.** The ground line of the section
plane is tilted by the attitude $\theta_j$ of the strip: the onset is
parallel to the ground at the angle $\theta_j$ from the chord. The
section line must not come from the onsets 0 and 1 deg with this tilted
ground line: those onsets cross the ground, and the line does not give
the section at its own attitude (its value there was too high, the more
so near the ground and at high attitude). The reference is the pitch
curve $C_l(\alpha; h)$ of a polar with a height axis: the section
pitches about its quarter chord at the fixed quarter-chord height $h$,
with its own ground line and an onset parallel to it. Three 2D solves
at $\theta_j-\varepsilon$, $\theta_j$ and $\theta_j+\varepsilon$
($\varepsilon$ = `GROUND_SECTION_STEP`, 0.5 deg) give the tangent at
the attitude,

$$a_{j,2D}=\frac{C_l(\theta_j+\varepsilon)-C_l(\theta_j-\varepsilon)}{2\varepsilon},
\qquad
\alpha_{0,j,2D}=\theta_j-\frac{C_l(\theta_j)}{a_{j,2D}},$$

and the moment quadratic $A+B\cos2\alpha+C\sin2\alpha$ through the
three pitch-curve moments. The tangent is exact at the attitude. Away
from it, its error grows with the square of $\alpha_{e,j}-\theta_j$
and with the curvature of the pitch curve, which is large near the
ground. Strips with a large downwash (near the tips) have their
effective angle far from the attitude. With the tangent, an identity
polar therefore left a local correction there that did not fall with
the mesh.

**Inversion of the section curve.** The effective angle of a strip does
not come from the tangent or the line. It is the angle $\alpha_{e,j}$
at which the same-mesh lift curve of the cut section has the strip lift,

$$C_{l,\mathrm{mesh},j}(\alpha_{e,j}) = c_{l,j}.$$

In ground effect this is the pitch curve $C_l(\alpha; h_j)$, with one
2D Morino solve with images per attitude (the same solve that gives the
three points of the tangent). In free air one Morino factorization gives
the lift at any onset angle and its exact derivative. A bracketed root
finder (Brent 1973) solves this equation to the round-off of the curve
(absolute tolerance $10^{-15}$ rad). The search follows the attached
branch from zero incidence. It brackets the first zero of the lift
slope before it searches for a lift root in an interval that contains
an extremum. This selects the attached root when two angles give the
same lift. The Newton Jacobian uses
$\partial\alpha_{e,j}/\partial c_{l,j}=1/C_l'(\alpha_{e,j})$, with a
central difference of $10^{-5}$ rad on the pitch curve
(`GROUND_CURVE_STEP`) and the exact derivative in free air. The search stays at the attitudes between $-90$
and $+90$ deg at which the cut section clears the ground. At a lift
extremum the angle stays at the extremum for any further increase in
the requested lift magnitude. The Jacobian uses the zero derivative
of this constant continuation. When ground contact comes first, the
solver continues the last clear tangent. If the slope vanishes in the
last search interval before contact, the solver uses the section-line
slope for the continuation from that extremum. If the section touches
the ground at zero incidence, or if its lift slope there is not
positive, the solver uses the section line alone.
A request outside the branch gives a trust note. The reported section line
(`lift_slope_section`, `alpha0_section`) and the moment quadratic stay
those of the tangent; the inviscid section moment is read at the
inverted angle.

With the tangent, the converged identity polar left a local
correction at the tip strips that did not fall with the mesh; with the
inversion and the converged reference, the correction is zero up to the
difference between the polar and the reference
(`tests/test_panel3d_v1_ground_reference.py`).

### Pressure residual and Jacobian

With body rates, the strip pressure lift and its Jacobian use the local
onset dynamic pressure at the strip quarter chord. The panel Cp and the
pressure Kutta jump stay on the free-stream dynamic pressure. The strip
polar Reynolds number uses the same local onset speed. The correction
response uses the derivative of this local onset, as in the lattice
coupling. The section moment uses the local dynamic pressure
too. The profile drag follows the local onset, with the dynamic pressure of the local speed of each section. Its wind-axis lift
and side-force components enter the totals with its moment. Zero rates
keep the free-stream arithmetic.

At a sealed control side edge, the polar flap deflection follows the
partial deflection at the cut section. The panel metadata uses the same
transition rule as the thick mesh. It does not use a full-deflection
step at the control limit.

The strip lift is the pressure force of the strip panels along the
section lift direction $\mathbf l_j$ (see "Section plane of a strip"),

$$C_{l,p,j}=-\frac{1}{S_j}\sum_{i\in\mathcal P_j}C_{p,i}A_i\,
\mathbf n_i\cdot\mathbf l_j,$$

with the strip area $S_j$ [m^2] and the panel areas $A_i$ [m^2]. This
is the lift of the 2D section reference: the 2D Morino lift is the
force in the section plane normal to the in-plane onset. For a planar
strip, $\mathbf l_j=[-\sin\alpha,0,\cos\alpha]^T$ is the global lift
axis. On a strip with dihedral the global lift axis would give only
about $\cos\Gamma$ of the section lift, and on a fin no lift at all.
The spanwise `Cl` of the panel result keeps the global lift axis;
`details["cl_inviscid"]` holds $C_{l,p,j}$.

The coupled strip equations are

$$r_j=C_{l,p,j}(\delta)-c_{l,\mathrm{target},j}(\alpha_{v,j}),
\qquad
\alpha_{v,j}=C_{l,\mathrm{mesh},j}^{-1}\left(C_{l,p,j}\right)+\delta_j.$$

There is no thin-airfoil flap offset in the thick-surface coupling. The
rule is that an identity polar gives zero correction. The converged and
the same-mesh references of a strip with a deflected control are both
the flapped cut section (the reference mesh has the same controls), so
the departure of a flapped polar from the converged flapped section
already holds the flap. The offset of the vortex-lattice coupling
(see "Reference of a flapped vortex-lattice strip") would count the flap
a second time; no path of the thick-surface coupling has an unflapped
reference. A polar equal to the converged flapped section gives a CL
correction below 0.1 %
(`tests/test_panel3d_viscous_coupling.py::test_converged_flapped_section_polar_gives_zero_correction`).
The details `flap_offset` (zero) and `alpha0_thin_airfoil` (equal to
`alpha0_section`) stay in the result.

Let $H_{jk}=\partial C_{l,p,j}/\partial x_k$, where $x$ holds the strip
angles and, for pressure Kutta, the wake shifts. The surface gradient
columns of the body response are computed once per condition. The
velocity is affine in $x$, so its exact pressure derivative is

$$\frac{\partial C_{p,i}}{\partial x_k}
=-\frac{2}{V_\infty^2}\mathbf V_i\cdot
\frac{\partial\mathbf V_i}{\partial x_k}.$$

Strip pressure integration gives $H$. If
$t_j=dc_{l,\mathrm{target},j}/d\alpha$ at $\alpha_{v,j}$ and
$s_j=C_{l,\mathrm{mesh},j}'(\alpha_{e,j})$, then the lift rows of the
Jacobian are

$$J_{jk}=\left(1-\frac{t_j}{s_j}\right)H_{jk}
-t_j I_{jk},$$

where $I$ selects the strip-angle columns. The Newton solve uses a
backtracking line search and a damped step on the inviscid response when
the Newton step fails. At a sharp stall turnover, the attached and
stalled seeds can restart a failed primary iteration within its remaining
iteration budget. Only converged solutions form reported branches.
`recovery_runs` and `branch_search_runs` report the two kinds of attempts.

**Strips past their polar tables.** A strip past an end of its table holds the
end lift of its polar. Its target keeps the section correction
$C_{l,\mathrm{mesh},j} - C_{l,\mathrm{conv},j}$ at $\alpha_v$. The lift slope of
the same-mesh section is lower than that of the converged section, so this
target falls slowly as the angle of the strip rises. At the table end, its slope
jumps from that of the polar to this small negative value. The strip equations
are then not monotone. A solution can have strips that hold and do not hold
their end values in turn, and the line search of the Newton iteration can stop
at a table end, at a minimum of the residual norm that is not a solution. When a
solve with strips past their tables fails, the coupling continues (Allgower and
Georg 1990) in a share of the correction past the end. With the share $s$,

$$c_{l,\mathrm{target},j}(\alpha_v)=C_{l,\mathrm{visc},j}(\alpha_v)
+e_j(\alpha_{\mathrm{end},j})+s\,\left[e_j(\alpha_v)-e_j(\alpha_{\mathrm{end},j})\right],
\qquad e_j=C_{l,\mathrm{mesh},j}-C_{l,\mathrm{conv},j},$$

past the end $\alpha_{\mathrm{end},j}$ of the table. $s = 0$ gives a flat target,
and $s = 1$ the equation above. Each increment of $s$ takes Newton steps with the
line search of the primary solve. A failed increment is halved. The continuation
takes at most `max_iter` steps. A converged result
has a note, and it does not change the start of a later angle of a sweep. When
the continuation fails, the result keeps the state of the failed solve, and its
note says that the strip equations can have no solution.

With `panel_kutta="pressure"`, the body doublets are

$$\mu=\mu_0+G\delta+Z\Delta\mu_w,\qquad Z=-A^{-1}D^w.$$

The Newton residual also contains $C_{p,\mathrm{up}}-C_{p,\mathrm{lo}}$
at each wake strip. Its Jacobian is the difference of the corresponding
pressure derivatives. Thus lift matching and pressure Kutta closure are
solved together. The wake response uses the same body LU and is cached
once per configuration. Corrected wake strengths supply the Trefftz drag.

### Profile drag and moment with one-variable decambering

Profile drag is $\sum_j S_j C_{d,j}(\alpha_{v,j})/S_\mathrm{ref}$.
The profile drag of strip $j$ is a force $q_\infty S_j C_{d,j}\,\mathbf d$
along the free-stream direction $\mathbf d(\alpha, \beta)$. It acts at the
quarter-chord point $\mathbf x_{qc,j}$ of the strip, as in the lattice loads
([](forces_and_moments.md)). Its moment
$(\mathbf x_{qc,j} - \mathbf x_\mathrm{ref}) \times \mathbf F_j$ about the
moment reference point is added to `Cl`, `Cm` and `Cn` with the signs of
the conventions. `SpanwiseResult.Cd_profile` holds $C_{d,j}$ of each strip
(`tests/test_panel3d_viscous_coupling.py::test_profile_drag_force_adds_its_moment_about_the_reference_point`).
The lumped section moment correction is

$$\Delta C_{m,j}=C_{m,\mathrm{visc},j}(\alpha_{v,j})
-C_{m,2D,\mathrm{inv},j}(\alpha_{e,j}).$$

Here $\alpha_{e,j}$ is the angle from the attached branch above. If
the polar has no moment data, $\Delta C_{m,j}=0$. The strip keeps its
pressure moment, including the effect of a deflected flap. A supplied
zero moment is a valid target and differs from missing data.
The strip moment receives this correction about its local span axis.
With flow along the span, the body moment of the correction is normal to
the onset, as that of the
[section couple](forces_and_moments.md#section-couple-of-a-strip).
The area-and-chord integral corrects the total body moments. The pressure
distribution itself keeps its one-variable correction. A polar with the
section lift line gives zero angle correction; matching the inviscid
moment and zero profile drag also reproduces all inviscid loads.

### Section moment at fixed pressure loads

Use `solve_viscous(..., model="panel3d", decambering="moment_only")` to
estimate the change in pitch from the section couple alone. This option
is a published post-process that keeps the lift. It is not a better
pitch prediction: no improvement against reference data is shown yet.
The panel
solver first computes the inviscid pressure loads with the selected
Kutta condition. The pressure field, wake, strip forces and induced drag
stay fixed. There is no profile drag force or drag arm. `CDp` and
`Cd_profile` stay `None`. The convergence flag and residuals refer to the
inviscid solve.

[S. Düssler and R. Palacios (2024)](https://doi.org/10.2514/1.J063174),
[Eqs. 11 and 12](https://spiral.imperial.ac.uk/server/api/core/bitstreams/6bee5a8b-bdfe-4577-a682-f4dc2d051022/content#page=11)
and [Eq. 15](https://spiral.imperial.ac.uk/server/api/core/bitstreams/6bee5a8b-bdfe-4577-a682-f4dc2d051022/content#page=12),
infer the effective angle from the strip lift of a vortex lattice.
They separate the quarter-chord couple from the drag arm and make the
lift change optional. Their Eq. 15 adds the full polar moment to the
lattice moment. Ventorum adapts the couple to a thick wing. It uses the
same cut section as the panel coupling in place of the thin-airfoil
lift line. The pressure load already includes an inviscid section
moment. Thus Ventorum subtracts the inviscid 2D moment of the same-mesh
cut section once. This keeps the 3D part of the moment, including the
effect of sweep. The subtraction is a Ventorum step. It is not in the
paper.

For each strip $j$, invert the attached inviscid curve at its original
pressure lift. Read both moments at that angle [rad].

$$
C_{l,\mathrm{mesh},j}(\alpha_{e,j})=C_{l,\mathrm{pressure},j},\qquad
\delta_j=0,\qquad
\Delta C_{m,j}=C_{m,\mathrm{polar},j}(\alpha_{e,j})
              -C_{m,2D,\mathrm{inv},j}(\alpha_{e,j}).
$$

Add $\Delta C_{m,j}$ to `Cm_section`, with the factors of the
[section couple](forces_and_moments.md#section-couple-of-a-strip) on a
swept or sideslipping strip. The change in body moment [N m] is

$$
\Delta\mathbf M=\sum_j q_j S_j c_j\,\Delta C_{m,j}\,\mathbf e_{s,j}.
$$

Here $q_j$ [Pa] is the onset dynamic pressure of strip $j$. Without
body rates, $q_j = q_\infty = \tfrac12\rho V_\infty^2$. With body rates,
$q_j = \tfrac12\rho\,|\mathbf U_j|^2$, where $\mathbf U_j$ [m/s] is the
onset velocity (free stream and rotation) at the strip quarter chord.
$S_j$ is the strip area [$\mathrm{m}^2$], $c_j$ the chord at the
reporting station [m] and $\mathbf e_{s,j}$ the unit span axis. With
flow along the span, each couple turns normal to the onset (see
[section couple](forces_and_moments.md#section-couple-of-a-strip)). The
coefficient changes are

$$
\Delta C_l=-\frac{\Delta M_x}{q_\infty S_\mathrm{ref} b_\mathrm{ref}},\qquad
\Delta C_m=\frac{\Delta M_y}{q_\infty S_\mathrm{ref} c_\mathrm{ref}},\qquad
\Delta C_n=-\frac{\Delta M_z}{q_\infty S_\mathrm{ref} b_\mathrm{ref}}.
$$

The signs follow the body axes (x aft, y right, z up): $C_l > 0$ right
wing down, $C_m > 0$ nose up, $C_n > 0$ nose right. A couple has no
force arm. It cannot change lift.

`details["delta_cm"]` gives the applied increments. A false entry in
`moment_applied` means the strip keeps its pressure moment. Check
`strip_flags` for missing moment data, a gap, a read outside the table,
a nonpositive polar lift slope or an invalid section inversion.
Reverse flow at the trailing edge suppresses the correction for the
condition. A measured zero moment remains valid. Thus a polar with
`Cm0 = 0` (the `LinearAirfoil` default) removes the inviscid 2D moment
of a cambered section. Use the correction
only for attached flow. It cannot predict changes in separation or in
the span load. The inviscid trust score does not quantify the error in
the polar moment. The moment-only coupling records no two-solution
strips, note or trust factor: its result keeps the inviscid trust
assessment, so a section polar with a two-solution flag does not lower
the trust of a moment-only result.

An alternative by [J. C. Sivells and R. H. Neely (1947), NACA Report 865,
Eqs. 18 and 19](https://ntrs.nasa.gov/api/citations/19930091938/downloads/19930091938.pdf#page=11)
reads the polar moment at the prescribed strip lift. That read can give
a different angle when the lift slopes differ. The option here uses
the inviscid angle. It does not invert a viscous polar across stall.
Two-variable decambering matches the viscous lift target as well as
the moment. A displacement model also changes the flow boundary and
can change lift, as in [M. Drela and M. B. Giles (1987)](https://doi.org/10.2514/3.9789).

### Supported execution

Both Kutta conditions support the NumPy and Numba CPU backends and the GPU.
In ground effect with one-variable decambering, `auto` selects one direct LU per configuration and
records this choice in the dispatch report. An explicit `krylov` request
raises an error because that mode does not supply the required direct
strip responses. Different ground attitudes can have different wakes and
therefore different factorizations. Free-air sweeps share one body LU.
The viscous call owns its solver for the sweep; it does not share an
inviscid solver from the global cache.

When a polar dict gives a strip and its mirror strip different polars,
`solve_viscous` uses the full mesh, also with `use_symmetry=True`: the half
mesh resolves the right strips only and would give their polars to the
left strips. The vortex-lattice and lifting-line couplings use the full
system in the same case (`tests/test_viscous_asymmetric_strip_polars.py`).

A direct `PanelSolver` call with viscous strips on a half mesh rejects
asymmetric flow. Use a full mesh for that flow. Only symmetric half-mesh
responses or full-mesh responses are stored. The pressure-response cache
applies the same restriction, including when a response is already cached.

The optional `panel_estimate_mesh_error=True` setting raises `ValueError`
with this coupling because its refinement driver uses inviscid panel
solves. Run the mesh study inviscid. Keep this setting at its default value,
`False`, for the coupled solve.
