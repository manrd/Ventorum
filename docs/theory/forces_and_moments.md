# Forces and moments

## Model

The lattice solvers (vortex lattice and numerical lifting line) give the circulation of each horseshoe. The forces and moments come from four parts: the Kutta-Joukowski force on the bound vorticity (near field), the induced drag in the Trefftz plane far downstream (far field), the profile drag of the sections, and the pitching moment of the sections. The induced drag of the Trefftz plane is the reference value `CDi`; the drag component of the near-field force is kept as the diagnostic `CDi_nearfield`. The classical lifting line has its own closed forms (see [Classical lifting line](classical_lifting_line.md)).

## Near-field forces

The Kutta-Joukowski law gives the force [N] on a straight vortex segment $\mathbf l$ [m] with circulation $\Gamma$ in the local velocity $\mathbf W$ (Katz and Plotkin 2001, chapter 12; Drela 2014):

```{math}
\mathbf F = \rho\, \Gamma\, \mathbf W \times \mathbf l, \qquad \mathbf W = \mathbf V_\infty + \mathbf v .
```

$\mathbf v$ is the velocity that all horseshoes (and their images) induce at the force point.

- **Bound vortex.** The force point is on the bound vortex at the same span fraction as the control point.
- **Chordwise legs (vortex lattice only).** The legs from the bound vortex to the trailing edge lie on the surface and are bound vorticity too. Their force, taken at the mid-point of each leg, is not zero in sideslip, on non-planar surfaces and near the ground. Each leg lies on a strip edge, and the velocity that acts on it depends on the edge (`ventorum.aero.loads.leg_force_rules`; the derivation and its limits are in [Leg forces: derivation](#leg-forces-derivation)):
  - *Shared edge* (the leg coincides with a leg of the neighbour strip, of the mirror strip at the root, or of a strip of a joined surface, in one core group; the strips meet without a fold). Only the velocity tangent to the strip surface acts, $\mathbf W_t = \mathbf W - (\mathbf W\cdot\hat{\mathbf n})\,\hat{\mathbf n}$ with $\hat{\mathbf n}$ the strip normal. The surface is impermeable, so its bound vorticity carries no force from a normal velocity. The lattice enforces the zero normal velocity only at its control points; at the leg points the normal velocity is a leak of the discretisation, and its force would be a spurious force in the plane of the surface (for example a side force from an aileron on a flat wing that disagrees with the far field). The force of the tangential velocity stays: it gives the rolling moment due to sideslip of a flat wing, in agreement with the measurements of Goodman and Brewer (1948).
  - *Kink edge* (a shared edge where the strips meet with a fold about the edge line: the root of a wing with dihedral, a dihedral break, a fin on a tail tip, a winglet). The velocity is projected on the edge line, so the legs of the edge carry no force and the coincident legs carry no net force. With the strip normal of each leg, the normal velocity at the kink, which is tangential to the other strip, does not cancel between the coincident legs. Their force is then spurious and grows with the number of spanwise panels: at the root of a dihedral wing in sideslip it gave a false side force, and at a fin on a tail tip a `CY_beta` that did not converge with the panels (`tests/test_farfield_lateral.py`, `tests/test_junction_legs.py`). The kinks come from the geometry definition, not from the strip normals: a change of dihedral between the sections of one surface, the root of a symmetric surface with dihedral, or the angle between two joined surfaces. Each strip has the spanwise direction of its untwisted reference line, without node displacements, in the plane normal to the untwisted chord (`SurfaceSlice.strip_span_def`); the fold of an edge is the angle between the strips that meet there. Twist, taper and sweep do not change these directions, so they never make a kink (the piecewise-flat strips of a swept, twisted wing fold slightly about every edge, by an amount that falls with the mesh size, and a rule on the strip normals made these edges kinks on fine meshes). For a fold below `LEG_KINK_BLEND_RAD` the leg keeps the tangential rule with its force scaled by one minus the fold divided by `LEG_KINK_BLEND_RAD`, so the loads are continuous in the dihedral angle, also through zero. The interior leg weight next to a joined end moves continuously with the gap, the strip width and the chord. The gradient model and its adjoint differentiate this joint weight. The leg kinds stay a property of the mesh.
  - *Free edge* (no other leg of the core group lies on the edge: a tip, or the root of a surface that is not mirrored or joined). The full velocity acts. Its in-plane component gives the side-edge force of the edge, the discrete form of the force on the chordwise vortex of a free edge in the Kutta-Joukowski law (Katz and Plotkin 2001, chapter 12). With it, the near-field side force of a dihedral wing in sideslip agrees with the Trefftz-plane value (`tests/test_farfield_lateral.py`).

  Two legs of different strips share an edge when they lie on each other by the measure and the tolerance of the join rule of the core groups (see [Vortex filaments](vortex_kernels.md)): the end points of each leg are near the line of the other, and the offset of the end points along that line is small. The strips of one surface share their nodes, so legs of one surface use the lower limit of the join tolerance only. At a joint of surfaces with different chords the legs do not match, and they have [their own rule](#legs-at-a-joint-of-different-chords). A leg that matches no other leg is free only on a boundary edge of its surface that is not joined. On an interior edge (for example at the end of a control, where the chordwise panels of the two strips differ) it keeps the tangential rule; on a joined edge it keeps the tangential rule too, and the result gets a note that the model does not resolve this junction. The GPU loads use the same rules, and the gradient model (`ventorum.sensitivity.reference`) and its adjoint follow them. The lifting line has no chordwise extent, so it uses the bound vortex only, as in Phillips and Snyder (2000), and it gives almost no rolling moment due to sideslip on a flat wing.
- **Legs with hinge nodes.** In chordwise control mode the legs of a panel ahead of the hinge have a node at the hinge point of the strip edge (see [Control surfaces](control_surfaces.md)). Each leg is then two straight segments, and each segment gets its own force at its mid-point (`ventorum.aero.loads.leg_segments`). Both segments get the rule of the whole leg, found without the node. The rules of a lattice with a chordwise control come from the lattice before the flap turn (same topology) and stay fixed for every deflection; only the normal of the shared-edge rule turns with the edge node on the leg segments aft of the hinge (the legs of the panels aft of the hinge, and the segments from the hinge node to the trailing edge or, on a leg chain, to the next bound point), so the velocity tangent to the deflected surface acts there. On a leg chain the segments of the panels ahead of the last panel ahead of the hinge stay on the fixed surface, and their rule normal does not turn. In the joins at the side edges of a control the warped surface tilts the bound vortices, which gives a small side force, as a dihedral does. In the matching of legs, the copies of the shared aft segment of one strip are not a fold.
- **Legs on a mean surface.** On a strip with geometric camber the legs of the panels form chains (see [Vortex kernels](vortex_kernels.md)): the own segments of a panel (from its bound point to the next node, and from there to the bound point of the next panel) are on the legs of every panel ahead of it on the strip edge. Their force uses the sum of the circulations of these panels (`ventorum.aero.loads.leg_strength`) and the induced velocity at the segment mid-point, and it is added to the panel that owns the segments. The rule of each segment is the rule of the whole straight leg of its panel, found without the nodes, as for the hinge nodes. A strip without camber that shares edges with a cambered strip also takes the chain. The two sides of each edge then divide the leg line in the same way.
- **In-plane edge forces.** The free edges carry their side-edge force through the leg rule above. In chordwise control mode, flap points and trailing edges turn about the hinge axes of the edge nodes, and a join of 0.2 local chords seals each control side edge, so neighbouring strips share their edge points. External free edges retain their full velocity. The flat rectangular wing test gives a finite positive near-field side force for right flap down at positive incidence; the force changes sign with the deflection. The Trefftz plane uses the moved trailing edges; with the joins the trace of an aileron has a continuous step at its inboard end, which gives a positive far-field side force too. DATCOM (section 6.2.3) neglects this side force for plain wings. The reported induced drag is the Trefftz-plane value; the in-plane edge forces affect only the diagnostic `CDi_nearfield`.

The total near-field force $\mathbf F_\text{near}$ is the sum over all panels. The lift and side-force coefficients use the total force with the profile drag:

```{math}
C_L = \frac{\mathbf F_\text{total}\cdot\hat{\mathbf L}}{q_\infty S_\text{ref}}, \qquad
C_Y = \frac{\mathbf F_\text{total}\cdot\hat{\mathbf Y}}{q_\infty S_\text{ref}}, \qquad
C_{Di,\text{near}} = \frac{\mathbf F_\text{near}\cdot\hat{\mathbf u}}{q_\infty S_\text{ref}} .
```

The near-field induced drag needs the leading-edge suction, which a lattice of discrete vortices resolves poorly on swept wings. It is a diagnostic only.

### Leg forces: derivation

This subsection derives the leg-force rules above from the force on a thin vortex sheet. It also tells which parts are strict results of potential flow and which parts are modelling choices of the lattice. We found no published statement of the shared-edge rule or of the kink rule: these rules are derived here. The numerical checks at the end were made with check scripts that use only the public functions of the package; the statements give the trend, not values.

**1. Force on a thin vortex sheet.** A thin lifting surface is a vortex sheet $S$ with the unit normal $\hat{\mathbf n}$ and the sheet strength $\boldsymbol\gamma$ [m/s], a vector tangent to $S$. The flow is steady, incompressible and irrotational on each side of the sheet, in the axes of the surface. The velocity on the two sides is

```{math}
\mathbf W_\pm = \mathbf W_m \pm \tfrac12\, \boldsymbol\gamma \times \hat{\mathbf n},
```

with $\mathbf W_m$ the mean of the two sides and $\hat{\mathbf n}$ toward the side "+". (With $x$ aft, $y$ right, $z$ up, $\hat{\mathbf n} = \hat{\mathbf z}$ and $\boldsymbol\gamma$ along $+\hat{\mathbf y}$, the upper side is faster: this is positive lift, and positive $\Gamma$ from $A$ to $B$ in the lattice.) The Bernoulli equation on each side gives the pressure jump, and the force per unit area [N/m^2] on the sheet is the pressure jump along the normal:

```{math}
\mathbf f = (p_- - p_+)\,\hat{\mathbf n} = \rho\,\big[\mathbf W_m\cdot(\boldsymbol\gamma\times\hat{\mathbf n})\big]\,\hat{\mathbf n} .
```

Write $\mathbf W_m = \mathbf W_t + W_n\hat{\mathbf n}$, with $\mathbf W_t$ tangent to the sheet and $W_n = \mathbf W_m\cdot\hat{\mathbf n}$. The vector $\boldsymbol\gamma\times\hat{\mathbf n}$ is tangent to the sheet, so $\mathbf W_m\cdot(\boldsymbol\gamma\times\hat{\mathbf n}) = \mathbf W_t\cdot(\boldsymbol\gamma\times\hat{\mathbf n})$, and $\mathbf W_t\times\boldsymbol\gamma$ is along $\hat{\mathbf n}$. Thus

```{math}
\mathbf f = \rho\,\mathbf W_t\times\boldsymbol\gamma = \rho\,\mathbf W_m\times\boldsymbol\gamma \;-\; \rho\, W_n\,\hat{\mathbf n}\times\boldsymbol\gamma .
```

The first form is the pressure force. The second form is the Kutta-Joukowski law for a vortex element in the local mean velocity, minus a force in the plane of the sheet that is proportional to the normal velocity. The surface is impermeable on both sides, so $W_n = 0$ on the exact solution, and the two forms are equal: the force on each element of the sheet is $\rho\,\mathbf W_m\times\boldsymbol\gamma$, and it is normal to the surface. Inside the surface the sheet has no force in its own plane. The only in-plane forces of a thin surface in potential flow are concentrated at its edges, where the velocity is singular (it grows as $r^{-1/2}$ with the distance $r$ from the edge): the leading-edge suction and, at a free side edge, the side-edge suction. The pressure integral does not contain these edge forces.

**2. The legs carry force.** The lattice puts the sheet strength on straight segments: the spanwise bound vortices and the chordwise legs. The legs are the chordwise (trailing) part of the sheet strength on the surface; their circulation on an edge is the difference of the strip circulations on the two sides of the edge (the conservation of vorticity in the sheet). For a leg with the unit direction $\hat{\mathbf l}$ and length $l$, let $\hat{\mathbf s} = \hat{\mathbf n}\times\hat{\mathbf l}$ be the in-plane direction across the leg, and $\mathbf W = W_l\hat{\mathbf l} + W_s\hat{\mathbf s} + W_n\hat{\mathbf n}$. The Kutta-Joukowski force is

```{math}
\rho\,\Gamma\,\mathbf W\times\mathbf l = \rho\,\Gamma\, l\,\big(-W_s\,\hat{\mathbf n} + W_n\,\hat{\mathbf s}\big) .
```

The velocity along the leg gives no force. The velocity across the leg in the plane of the surface, $W_s$, gives a normal (pressure) force. $W_s$ is not zero when the flow has a spanwise component: in sideslip, on a surface with dihedral (the sideslip has a component across the legs of the inclined surface), near the ground (the image system induces a spanwise velocity under the wing), near a tip (the spanwise flow of the tip vortex), and with body rates. This is the force of the lifting pressure that comes from the sideslip velocity and the streamwise vortex density in the lifting-surface method of Lan (1981, section 3.3, item (2)). On a flat wing in sideslip it gives the rolling moment of the legs; without the leg forces the check scripts give a rolling moment due to sideslip of the wrong sign for a flat rectangular wing. The force of $W_n$ is the in-plane force of item 1, which is zero on the exact solution.

**3. Shared edge: only the tangential velocity.** The lattice enforces $W_n = 0$ only at its control points, one per panel, at the middle of the strip. A leg on a strip edge is half a strip width from the nearest control points, and the vortices of the neighbour strips are at a distance of the order of the strip width. The normal velocity at the leg is therefore the residual of the collocation between control points, and it does not fall with the strip width. Its in-plane force is a discretisation artefact. The check scripts show this on a flat rectangular wing in symmetric flight: the in-plane force of all shared legs of one half wing, with the full velocity, converges with the mesh to a value that is not zero, and it is of the same size as the side-edge force of the tip. A force in the plane of the surface is not a property of the impermeable sheet, so this value has no physical meaning.

The rule therefore discretises the pressure form $\rho\,\mathbf W_t\times\boldsymbol\gamma$ of item 1, not the Kutta-Joukowski form: on a shared edge the leg force is $\rho\,\Gamma\,\mathbf W_t\times\mathbf l$, with $\mathbf W_t = \mathbf W - (\mathbf W\cdot\hat{\mathbf n})\hat{\mathbf n}$. This is the same as to enforce the impermeability at the force point of the leg. The two forms are equal in the continuous limit, but only the pressure form does not need $W_n = 0$ at the leg.

This is a modelling choice, not a strict result:

- The equality of the two forms holds for the continuous sheet. Which form a lattice discretises is a choice, and the lattice result changes with it. The rule is justified by its consequences (see the checks below), not by a proof of convergence.
- The bound vortices keep the full velocity. Their in-plane (chordwise) force is the discrete form of the leading-edge suction, and the near-field drag of the lattice depends on it. So the rule does not treat the two directions of the sheet strength in the same way. The basis of this asymmetry is that the leading edge, where the singular suction acts, is crossed by every chordwise row of bound vortices, while an interior shared edge is not an edge of the sheet. The agreement of the near-field drag with the Trefftz plane supports it; we have no proof that the in-plane forces of the bound vortices converge to the leading-edge suction.
- The normal $\hat{\mathbf n}$ is the normal of the strip of each leg. On a smooth curved surface the two strips at an edge have slightly different normals. On a fold this is not small: see item 5.
- On a flat wing in sideslip the near-field side force is a second-order quantity (of the order of the induced drag times the sideslip angle), and the Trefftz value of a flat trace is zero. The lattice does not resolve it with or without the rule: the check scripts give a small, mesh-converged near-field side force for every leg rule, and the tangential rule makes it a little larger than the full velocity on the shared legs does.

**4. Free edge: the full velocity.** A free edge (a tip) is an edge of the sheet. There the sheet has the singular side-edge suction of item 1, which acts outward in the plane of the surface. The leg on a free edge is the discrete edge, so its in-plane force, $\rho\,\Gamma\,l\,W_n\hat{\mathbf s}$ with the full velocity, is the discrete form of this side-edge force. The free-edge rule is also a modelling choice: the side-edge suction of the continuous sheet is a limit at the edge, and the lattice puts all of it on the tip legs.

An estimate that does not use the leg rule follows from the local flow at the edge. Near a free side edge the cumulative bound circulation of the sheet, from the leading edge to the chordwise station $x$, behaves as $\Gamma_c(x, y) = B(x)\sqrt{d}$, with $d$ the distance from the edge. The streamwise sheet strength is then $\gamma_x = B/(2\sqrt d)$. In the plane normal to the edge the flow near the edge is the flow around the edge of a semi-infinite plate, the same local flow as at the leading edge of a thin airfoil. There the suction per unit length of the edge is $\tfrac{\pi}{4}\rho A^2$ for a sheet strength $A/\sqrt{d}$. (This follows from the flat plate: $\gamma = 2V\alpha\sqrt{(c-x)/x}$ has $A = 2V\alpha\sqrt c$, and $\tfrac{\pi}{4}\rho A^2 = \pi\rho V^2\alpha^2 c = L\,\alpha$, the leading-edge suction that cancels the drag of the flat plate.) The side-edge force is therefore

```{math}
T_\text{edge} = \frac{\pi}{16}\,\rho \int B(x)^2\,\mathrm dx ,
```

with $B(x)$ found from the lattice circulation of the strips near the tip. The same idea, a tip suction from the edge behaviour of the spanwise derivative of the circulation, is in Lan (1981, section 3.3, item (c)). On flat rectangular wings in symmetric flight the check scripts give:

- The force on the tip legs is outward and converges with the spanwise and chordwise panels.
- It has the same direction and the same order of size as $T_\text{edge}$, but it is smaller, by the same fraction on the two aspect ratios of the check. $T_\text{edge}$ does not depend on the fit of $B(x)$ when the strips nearest to the tip are not used in the fit.
- The in-plane force of all legs of the half wing with the full velocity is larger than $T_\text{edge}$. On the wing of the larger aspect ratio it is clearly further from $T_\text{edge}$ than the tip-leg force; on the wing of the smaller aspect ratio the two are about equally far from it.

Thus the free-edge rule gives an approximation of the side-edge suction, not the exact value, and it underestimates it. The estimate alone does not show that the free-edge rule is the best discrete form. Its main support is the side force in sideslip: in sideslip on a wing with dihedral, the near-field side force agrees with the Trefftz-plane side force only with the full velocity on the free edges; with the tangential rule there too, the difference is many times larger.

**5. Kink edge.** At a fold of the surface about the edge line, the two strips have different normals $\hat{\mathbf n}_1$ and $\hat{\mathbf n}_2$. If the surface is impermeable on both strips, $\mathbf W\cdot\hat{\mathbf n}_1 = \mathbf W\cdot\hat{\mathbf n}_2 = 0$ at the edge, so $\mathbf W$ is along the edge line, and $\mathbf W\times\mathbf l = 0$: the vorticity on the fold line carries no force. The rule projects the velocity on the edge line, which gives zero force on each leg (scale 0). The tangential rule with the normal of each strip does not give this: the normal velocity of one strip is a tangential velocity of the other strip, the forces of the coincident legs do not cancel, and they grow with the number of spanwise panels (`tests/test_farfield_lateral.py`, `tests/test_junction_legs.py`). The kink rule is a modelling choice too: the potential flow on the convex side of a fold has a weak singularity at the fold, and the rule assumes that it carries no concentrated force.

At a fold angle of zero the kink rule (no force) and the shared rule (the normal force of item 2) are different, so a step from one rule to the other would make a jump in the loads when a dihedral angle goes through zero. The blend scales the force of the shared rule by one minus the fold divided by `LEG_KINK_BLEND_RAD`. The width of 1 deg is a code setting. It has no published source and no study behind it. At the root of a symmetric surface the fold is twice the dihedral angle, so the blend acts for a dihedral below 0.5 deg. A check of a rectangular wing in sideslip with dihedral from 0 to 5 deg shows that the rolling moment and the yawing moment due to sideslip stay linear in the dihedral through the blend; only the side force due to sideslip changes its trend inside the blend, by a small amount.

**6. Legs on a mean surface and flap legs.** On a cambered mean surface the chordwise sheet strength at a chordwise station is the spanwise difference of the cumulative bound circulation from the leading edge to that station (the conservation of vorticity in the sheet, as in Lan 1981, section 3.2). The leg chains discretise this: a chain segment between two bound points carries the sum of the circulations of the panels ahead of it (`ventorum.aero.loads.leg_strength`), and its force is the Kutta-Joukowski force at its mid-point with the rule of item 3 or 4. The chain follows the mean surface, so the force acts where the vorticity is. The rule normal is the normal of the strip, not the local normal of the mean line at each segment; a check with the local normal of each segment changed the side force of a cambered wing in sideslip very little, so this choice is not a large error.

Aft of a flap hinge the surface is the deflected surface, and the impermeability holds with respect to its normal. The rule normal of the leg segments aft of the hinge therefore turns with the edge node, and only the velocity tangent to the deflected surface acts there. The rules themselves (the kind and the scale of each leg) come from the lattice before the flap turn, so that they do not change with the deflection (see [Control surfaces](control_surfaces.md)).

**7. Checks.** The checks compare the near-field force with the Trefftz-plane force of the same lattice (the total force on the surfaces equals the momentum flux through the far field in steady potential flow with a force-free wake). They also compare each rule with variants: the full velocity on the shared legs (the tangential rule off), the full velocity on all legs without the kink rule, the tangential rule also on the free edges, no turn of the flap normal, and no leg forces.

- *Flat wing, free air and ground effect.* In symmetric flight the in-plane leg forces of a flat wing are spanwise and cancel between the two halves, so the rule does not change the lift or the drag. The near-field and Trefftz induced drag agree closely in free air. The difference grows slowly as the height falls, and it stays small down to the lowest height of the check (0.2 chords); it does not grow with the mesh.
- *Wing with dihedral, free air and ground effect.* Here the in-plane leg forces have a vertical component. With the tangential rule the near-field induced drag is several times nearer to the Trefftz value than with the full velocity on the shared legs, in free air and in ground effect, and the difference falls with the chordwise panels.
- *Side force in sideslip.* For a wing with dihedral in free air, the side force agrees closely with the Trefftz value with every rule that keeps the full velocity on the free edges. In ground effect the tangential rule gives a much smaller difference than the full velocity on the shared legs, and the difference with the full velocity grows with the spanwise panels.
- *Aileron.* With the full velocity on the shared legs the near-field side force of an antisymmetric aileron grows with the spanwise panels; with the tangential rule it converges. The converged near-field value is smaller than the Trefftz value; the model does not resolve the flow at the side edges of the flap (see [Control surfaces](control_surfaces.md)). Without the turn of the rule normal aft of the hinge the side force is further from the Trefftz value and also grows with the panels.
- *Two surfaces.* For a wing and a separate V-tail in sideslip, the total near-field drag and side force of the system approach the Trefftz values of the whole trailing sheet as the mesh is refined. The drag difference is smaller with the tangential rule than with the full velocity on the shared legs.
- *Free edge.* See item 4.

Open point: on a cambered mean-line wing in sideslip the near-field side force differs from the Trefftz value, also without leg forces. The leg rule does not explain this difference, and it is not resolved.

### Legs at a joint of two surfaces

The strips of two surfaces that share an edge have their legs [on one line](vortex_lattice.md#edges-of-a-joint-on-one-line). Together these legs are one vortex with the circulation $\Gamma^A - \Gamma^B$. The force between two parts of one vortex is internal. For two straight vortices at the distance $d$ [m] the Biot-Savart law gives equal and opposite forces, so their sum is zero.

The lattice does not keep this balance when two such legs part. This can occur when the chord grids of the two sides do not match, for example at a flat joint of [different chords](#legs-at-a-joint-of-different-chords) or between two controls with other hinge fractions. The lattice takes the force of each leg segment at one point. Let $\Gamma^A_i$ and $\Gamma^B_j$ [m$^2$/s] be the circulations of the chordwise rows on the two sides, and $l_i$ [m] the length of the leg of the row $i$. The leg of the row $j$ induces the velocity $\Gamma_j k_j$ beside itself, with

```{math}
k_j = \frac{1}{2\pi}\,\frac{d}{d^2 + r_j^2}
```

and the core radius $r_j$ [m]. It induces almost no velocity ahead of its bound point. Let $h_{ij}$ be 1 when the force point of the row $i$ is aft of the bound point of the row $j$, and 0 otherwise. The sum of the internal forces is then

```{math}
F = \rho \sum_{i,j} h_{ij}\, l_i \left(\Gamma^A_i \Gamma^B_j k^B_j - \Gamma^B_i \Gamma^A_j k^A_j\right) .
```

It is zero when the two edges coincide ($d = 0$). With an offset it is zero only when the two sides have the same cores, the same force points and the same chordwise distribution of the circulation. The velocity is large: at $d = r$ it is $\Gamma/(4\pi r)$, many times the flight speed on a usual mesh. An offset normal to the surface turns this velocity along the span, and the force on each leg is then a lift. So each of the two strips has a large false lift, also with equal cores. The total lift is wrong when one of the three conditions fails: strips of different width, a tapered wing (the panel length sets the core), or a flap that ends at the joint (the legs have a hinge node on one side only). Two different sections change the chordwise distribution too, but the error of the total lift is then small.

The rule (`ventorum.aero.joint_legs`) leaves out the internal part of the velocity. A strip of another surface at the joint acts on a leg at the joint with its velocity at the corresponding point of its own edge:

```{math}
\mathbf W(\mathbf x_r) = \mathbf V_\infty + \mathbf v(\mathbf x_r)
- \sum_j \Gamma_j \left[\mathbf u_j(\mathbf x_r) - \mathbf u_j(\mathbf x'_r)\right] .
```

Here $\mathbf x_r$ is the force point of a leg segment. $\mathbf x'_r$ is the point on the leg line of the other strip at the same fraction of the length of the line. (At a [joint of different chords](#legs-at-a-joint-of-different-chords) it is another point.) $\mathbf u_j$ [1/m] is the velocity for unit circulation of the vortices of the row $j$ of the other strip that touch the joint: its leg there, its wake leg there and its bound vortex. The rule has these properties:

- A leg induces no velocity on its own line. So the rule removes the singular part of the velocity, and it keeps the regular part, for example of a leg with a bend.
- With equal rows on both sides, the two legs get the same velocity. The sum of their forces is $\rho(\Gamma^A - \Gamma^B)\,\mathbf W\times\mathbf l$, the force on one vortex.
- When the two edges coincide, the two points are the same, and the rule changes nothing. A joint with an offset below the round-off of the coordinates, a fold (its legs carry no force) and a single surface keep every bit.
- It needs no equal cores and no equal leg nodes.

The same rule acts at a strip edge inside a surface where the chord grids of the two strips need more than one intermediate node on a common leg segment (`geom_cache["leg_split"]`). An example is the edge where two controls with other hinge fractions meet on a cambered wing. The two legs then stay apart, and without the rule their forces on each other did not cancel: the near-field lift could be many times the right one. A deflected flap that ends at an edge with equal chord grids keeps its legs, and the rule does not act there.

The rule is a Ventorum rule. We found no published statement of it. It applies to the steady loads on the CPU and on the GPU, to the viscous coupling on the lattice, to the march in time and to the harmonic solver. The unsteady solvers use the straight wake leg with the circulation of the last ring for the wake part of the rule. The gradients differentiate the rule. A lifting line has no leg forces.

The rule concerns the force only, on the two legs at the joint. The legs on the next lines still see two parted legs. At the distance $w$ [m] from two opposite vortices at the distance $d$ [m] from each other, the velocity is about $\Gamma d/(2\pi w^2)$, so it is large when the strips are narrow. A deflected control does not open the two legs of a joint: its edge is closed at each joint (see [A control that ends at a joint of two surfaces](control_surfaces.md#a-control-that-ends-at-a-joint-of-two-surfaces)).

### Legs at a joint of different chords

At a [joint of surfaces with different chords](vortex_lattice.md#joints-of-surfaces-with-different-chords) the edge of the longer surface can have a free part ahead of the other surface. The force on the leg line is

```{math}
\mathbf F = \rho \int \mu(x)\, \mathbf W(x) \times \mathrm d\mathbf x ,
```

with the circulation $\mu(x)$ [m$^2$/s] of the strip ahead of the station $x$ [m]. The free part has the rule of its own surface, for example the full velocity of a free edge. The rest of the line has the rule of the joint, which comes from the largest fold between the strips there: no force at a fold, and the tangential velocity at a flat joint. The velocity changes much at the leading edge of the other surface, so one force point for each leg is not sufficient. The leg gets a node that divides it into a forward and an aft segment (`ventorum.geometry.chord_joints`).

The place of the force point matters. Discrete bound vortices with the distance $h$ [m] and the density $\gamma$ [m/s] give at the position $u$ between two of them ($0<u<1$) a velocity with the error

```{math}
\Delta w = \frac{\gamma}{4}\cot(\pi u)
```

at the edge of the sheet. It is zero in the middle, $u = 1/2$. So the node is a bound point of the own strip an odd number of rows behind the leg, the one nearest to the start of the common part. The middle of the forward segment is then in the middle between two bound points. A force scale gives the segment the length of the free part of the leg. A segment to the next bound point takes part only when its middle is ahead of the other surface, and its share grows linearly from there. So the force is continuous in the chords. On a leg chain (a cambered strip) the segments between the bound points already have their force points in this way, and the scales give the same lengths.

The wake leg of a shorter edge along the longer one also has a force at a flat joint in sideslip. This force belongs to the longer surface. With a constant velocity $\mathbf W$ along the sheet, the pressure difference is $\rho\,\mathbf W\cdot\nabla\mu$, and its integral over the longer surface behind the shorter one has the term $\rho W_y \Gamma\, l$ at this edge, with $\Gamma$ the circulation of the wake there and $l$ [m] the length. In the table of the strips this force is at the strip of the shorter surface, so in sideslip its strip load is not exact. The total force and the moments have it at the right place.

At a flat joint the bound vortices of the other surface end between the force points, and next to such an end the velocity is very large. A camber or a small offset turns it into the strip. The [rule above](#legs-at-a-joint-of-two-surfaces) therefore takes the corresponding point $\mathbf x'_r$ in the middle of the interval between the two bound points of the other strip that contains the station of $\mathbf x_r$. There the discrete sum has no error.

### Loads at a fold

At a fold the bound vortex has a corner. The part on the other side of the fold induces a velocity on the bound vortex near the corner. For a fold angle $\theta$ (zero for a flat joint) and the distance $s$ [m] from the corner it is

```{math}
v = \frac{\Gamma \tan(\theta/2)}{4\pi s} .
```

The force on the strips next to the fold thus grows with the logarithm of the smallest strip width $w$ [m]. For chordwise rows with the circulations $\Gamma_i$ the change of the normal force on each side of the fold is

```{math}
\Delta N = \frac{\rho \tan(\theta/2)}{4\pi} \sum_i \Gamma_i^2 \, \ln\frac{w_1}{w_2}
```

between two meshes with the widths $w_1$ and $w_2$. This is a limit of bound vortices without a chordwise extent. The near-field lift, side force and lateral moments do not converge when only the strips become narrower: each halving of the width adds the same step. With $n$ chordwise panels the sum of the squares falls about with $1/n$. So more chordwise panels make the step smaller, and narrower strips at the fold do not help. The leg force does not cause this, because the legs at a fold carry no force. The induced drag of the Trefftz plane and `CY_farfield` converge.

The table gives the near-field side force divided by the far-field value for a wing with vertical winglets in a sideslip of 5 deg. The spacing is `cosine` on all parts.

:::{include} ../_measured.inc
:start-after: <!-- fold-loads:start -->
:end-before: <!-- fold-loads:end -->
:::

## Trefftz-plane induced drag

Far downstream the wake is a sheet of trailing vortices in a plane normal to the wake direction $\hat{\mathbf d}$ (the Trefftz plane; E. Trefftz 1921). In the code each strip sends two trailing vortices from its trailing-edge nodes, with $+\Gamma_s$ at the right node and $-\Gamma_s$ at the left node, where $\Gamma_s$ is the sum of the circulations of the chordwise panels of strip $s$. The nodes are projected onto the plane. Each projected vortex induces the two-dimensional velocity

```{math}
\mathbf w(\mathbf q) = \frac{\Gamma}{2\pi}\, \frac{\hat{\mathbf d}\times(\mathbf q - \mathbf p)}{|\mathbf q - \mathbf p|^2 + r_c^2}.
```

The VLM uses [one core per physical wake node](vortex_kernels.md#vlm-wake-nodes-in-the-trefftz-plane).
Its radius $r_c$ [m] is a fraction of the smallest adjacent strip width.
The numerical lifting line uses the width of the source strip.
Between a vortex and a point of different core groups, $r_c^2$ becomes $r_c^2 + r_{c,\text{target}}^2$, the same cross-surface core as in [Vortex filaments](vortex_kernels.md). For each strip, the normal wash $w_{n,s}$ is evaluated at the point of the projected strip segment at the span fraction of the control point, along the in-plane normal of the segment. The induced drag [N] is (Katz and Plotkin 2001, chapter 8; Drela 2014, chapter 5)

```{math}
D_i = -\frac{\rho}{2} \sum_s \Gamma_s\, w_{n,s}\, \ell_s, \qquad C_{Di} = \frac{D_i}{q_\infty S_\text{ref}},
```

where $\ell_s$ [m] is the length of the projected strip segment. The section induced drag is $C_{d,i} = -\Gamma_s w_{n,s} \ell_s / (V_\infty^2 c_s w_s)$, with the strip chord $c_s$ and width $w_s$. The span efficiency is $e = C_L^2/(\pi\,AR\,C_{Di})$. In ground effect the image vortices are added in the same plane (see [Ground effect](ground_effect.md)).

## Far-field lateral diagnostics

Each lattice result also gives two far-field lateral values, next to the near-field `CY` and `Cn`. They are diagnostics: the near-field values stay the result values.

- **Side force of the trailing vortex sheet, `CY_farfield`.** Each projected strip segment $\mathrm d\mathbf s_s$ (from the left to the right trailing-edge node, on the Trefftz plane) carries the circulation $\Gamma_s$. Its Kutta-Joukowski force in the far field is $\mathbf F_s = \rho V_\infty \Gamma_s\, (\hat{\mathbf u}\times \mathrm d\mathbf s_s)$ [N], with $\hat{\mathbf u}$ the free-stream direction (Katz and Plotkin 2001, chapter 8; Drela 2014, chapter 5). `CY_farfield` is the sum of the components along the wind-axis side direction $\hat{\mathbf y}_w = \hat{\mathbf L}\times\hat{\mathbf u}$ (positive to the right), divided by $q_\infty S_\text{ref}$.
- **Yawing moment of the induced drag, `Cn_trefftz`.** The induced drag of each strip, $D'_s = -\tfrac{\rho}{2}\Gamma_s w_{n,s}\ell_s$ [N] (the distribution of the induced drag above, along $\hat{\mathbf u}$), acts at the evaluation point $\mathbf q_s$ of its segment. With the arm $\mathbf a_s$ from the reference point to $\mathbf q_s$, both projected on the Trefftz plane, the moment is $\mathbf M_T = \sum_s \mathbf a_s \times D'_s\hat{\mathbf u}$. In stability axes, $C_{n,T} = -\mathbf M_T\cdot\hat{\mathbf z}_s/(q_\infty S b)$ with $\hat{\mathbf z}_s = \hat{\mathbf L}$ (up in the geometry axes). With the lateral arm $y_s = \mathbf a_s\cdot\hat{\mathbf y}_w$ this is $C_{n,T} = \sum_s D'_s y_s/(q_\infty S b)$: more drag on the right wing gives $C_n > 0$ (nose right), the sign of `Cn`.

The trace is the trace of the induced drag. A deflected control in section mode turns only the strip properties, so the trace of a flat wing with a deflected aileron stays flat and `CY_farfield` is 0 there. In chordwise mode the control moves the trailing edge, and the trace of an antisymmetric aileron has a step (smoothed by the join) at the inboard end of each aileron: `CY_farfield` is then not 0. In ground effect the normal wash includes the image wake, as in the induced drag. A symmetric case (the half evaluation of the Trefftz plane) gives 0 exactly for both values. The GPU pipelines compute both values on the host from the strip circulation and the normal wash of the GPU, with the same equations.

The Trefftz plane has no chordwise position. A side force that acts at a chordwise distance from the reference point gives a near-field yawing moment that `Cn_trefftz` does not contain, so in sideslip the two yawing moments can differ for this reason too.

**Trust warning.** The near-field `CY` (already relative to the free stream) and the near-field `Cn`, expressed in stability axes, are compared with the far-field values. The result gets a warning when $|\text{near}-\text{far}| > 0.05\,|\text{far}|$ and $|\text{near}-\text{far}|$ is larger than a floor: 0.001 for `CY` and 0.0002 for `Cn`. The `Cn` pair is compared only when each available (finite) side force, near and far, is at or below the `CY` floor, because of the missing chordwise arm described above. Probable causes of a difference: a junction of surfaces that the mesh does not resolve (for example a fin on a tail tip, a winglet, or joined edges with chordwise grids or strip widths that do not match), or a deflected control in section mode, whose trailing-edge displacement the Trefftz-plane trace does not include (see *In-plane edge forces* above). The warning does not change the score. The stability tool of the agent interface (`stability_derivatives`) reports the warnings of all its cases (the reference case and the four perturbed cases), the score of the weakest case, and a warning when `CY_beta` of the near field and `CY_beta` of the Trefftz plane do not agree by the same rule (5 %, and a difference of the side-force change over the sideslip step above the `CY` floor).

## Section quantities

For each strip, the section lift coefficient is $c_l = 2\Gamma_s/(V_\infty c_s)$ (lower case, to keep it apart from the rolling moment $C_l$). With body rates, $V_\infty$ becomes the speed of the local onset at the quarter-chord mid-point of the strip, and the free-stream value is kept as `Cl_freestream` (see [Body rates](rotation_rates.md)). The effective angle of attack $\alpha_\text{eff}$ comes from the nonlinear solver, or else from the linear section: $\alpha_\text{eff} = \alpha_{L0} + c_l/a_0$. The linear lifting line has its own [equation of the section angle](numerical_lifting_line.md#section-angle): it uses the speed of the onset in the section plane in place of the speed of $c_l$. With $\hat{\mathbf n}$ the geometric unit normal of the strip and $\hat{\mathbf a}$ its unit chord direction, the geometric angle of the strip is $\alpha_\text{geo} = \operatorname{atan2}(\hat{\mathbf u}\cdot\hat{\mathbf n}, \hat{\mathbf u}\cdot\hat{\mathbf a})$ and the induced angle is $\alpha_i = \alpha_\text{geo} - \alpha_\text{eff}$. The lifting lines measure $\alpha_\text{eff}$ from the axis $\mathbf a_s$ of their [section relation](numerical_lifting_line.md#section-relation). Their geometric angle uses the same axis in place of $\hat{\mathbf a}$.

- **Profile drag.** $D_p = \tfrac12\rho\,|\mathbf W|^2 c_s w_s C_d(\alpha_\text{eff})$ [N] along the free stream, applied at the quarter-chord point of the strip ($C_{d0}$ for a linear airfoil). $\mathbf W$ [m/s] is the local velocity at the section (see [Speed of the profile drag](#speed-of-the-profile-drag)). It is added to the total force and to the moments.
- **Section couple.** The pitching moment of the section polar, $C_m(\alpha_\text{eff})$ about the quarter chord ($C_{m0}$ for a linear airfoil), is a pure couple about the span axis of the strip. With flow along the span, it turns normal to the onset (see [Section couple of a strip](#section-couple-of-a-strip)).

## Section couple of a strip

A strip without a mean-line mesh takes the pitching moment of its section polar as a pure couple. These are the strips of the lifting lines, of a vortex lattice with one chordwise panel and of a lattice surface without a mean line. The viscous couplings, the harmonic solver, the time march and the relaxed wake add their couples in the same way (`ventorum.aero.section_couple`). The couple of strip $s$ is

```{math}
:label: eq-section-couple
\mathbf M_s = \tfrac{1}{2}\rho\,|\mathbf U_s|^2 c_s^2 w_s\,C_{m,\text{eff}}\,
\frac{(\mathbf U\cdot\hat{\mathbf a}_s)\,\hat{\mathbf e}_s - (\mathbf U\cdot\hat{\mathbf e}_s)\,\hat{\mathbf a}_s}{\mathbf U_s\cdot\hat{\mathbf a}_s},
\qquad
C_{m,\text{eff}} = C_m(\alpha_s) - (1 - \cos\Lambda_s)\,C_m(\alpha_{L0}) + (\cos\Lambda_{h,s} - \cos\Lambda_s)\,\Delta C_{m,\text{flap}},
```

with $\mathbf U$ the onset of the strip (free stream, body rates and body wash), $\mathbf U_s$ the onset in the section plane (without the part along the bound vortex, see [the section relation](numerical_lifting_line.md#section-relation)), $\hat{\mathbf a}_s$ the unit chord direction, $\hat{\mathbf e}_s$ the span axis (the direction in the strip plane that is normal to the chord), $\Lambda_s$ the sweep of the mid-chord line of the strip, $\Lambda_{h,s}$ that of the hinge line, $\alpha_{L0}$ the zero-lift angle of the polar of the strip, and $\Delta C_{m,\text{flap}} = (dC_m/d\delta)\,\delta$ the thin-airfoil flap moment inside $C_m(\alpha_{L0})$ of a [section-mode control](control_surfaces.md#lifting-line-thin-airfoil-flap-theory). The couple uses no induced velocity, so it also has no ground image velocity.

**Derivation.** On an infinite swept wing, only the flow normal to the wing span makes pressure (the independence principle, R. T. Jones, NACA Report 863, 1947). The section normal to the span has the chord $c\cos\Lambda$, camber slopes $1/\cos\Lambda$ times those of the streamwise section, and the speed of the normal flow. Thin-airfoil theory on this section gives the couple of a streamwise strip per unit span about $\hat{\mathbf e}$:

```{math}
m = q_s c^2 \cos\Lambda\,C_{m0}, \qquad q_s = \tfrac{1}{2}\rho |\mathbf U_s|^2 .
```

The part of $C_m$ that follows the lift is a shift of the load point on the chord. Its couple is the shift times the lift of the streamwise strip, and this lift has its cosine already: the section angle of a lifting line on a swept wing is $\alpha_s - \alpha_{L0} = \cos\Lambda\,(\alpha - \alpha_{L0})$. Thus this part gets no second cosine, and past the stall it keeps the factor 1. The two parts give $C_{m,\text{eff}}$. A thick section is relatively thicker in the normal plane, which moves its aerodynamic centre a little; the form neglects this.

**Direction.** A couple is a load without net force: its vortices are closed loops. The Kutta-Joukowski forces of a uniform stream $\mathbf U$ on a closed loop of strength $\Gamma$, area $A$ and normal $\hat{\mathbf n}$ have the torque $\rho \Gamma A\,\hat{\mathbf n} \times \mathbf U$, which is normal to the stream. For a loop in the strip plane, $\hat{\mathbf n} \times \mathbf U = (\mathbf U\cdot\hat{\mathbf a})\,\hat{\mathbf e} - (\mathbf U\cdot\hat{\mathbf e})\,\hat{\mathbf a}$. The flow along the span axis acts on the chordwise sides of the loops. For example, at the side edges of a wing in sideslip it gives a rolling moment. The section theory gives the strength of the loops from the speed in the section plane, $|\mathbf U_s|$. The division by $\mathbf U_s\cdot\hat{\mathbf a}$ gives the value of the derivation above when no flow is along the span: then $\mathbf U\cdot\hat{\mathbf e} = 0$, $\mathbf U_s = \mathbf U$ and the couple is about $\hat{\mathbf e}$. `Cm_section` of a result holds the part about $\hat{\mathbf e}$; the totals hold the whole couple.

On a tapered wing, the camber couple of the lattice follows the sweep of the mid-chord line, and the flap couple that of the hinge line. The pitch damping of a lattice with one chordwise panel (see [Body rates](rotation_rates.md)) keeps its form, about the axis normal to the onset and without a sweep factor. The lattice with many chordwise panels does not follow a cosine law for it:

:::{include} ../_measured.inc
:start-after: <!-- section-couple-damping:start -->
:end-before: <!-- section-couple-damping:end -->
:::

With a Mach number, the $C_{m0}$ of a linear airfoil has the factor $1/\beta$ of the free stream (see [Compressibility](compressibility.md)). The normal section of a swept wing has a smaller Mach number, and the lattice on the mean line follows it approximately. The table gives the ratio of the camber couple at mid-span at Mach 0.3 to that at Mach 0, of a long wing. The lifting lines do not take a Mach number.

:::{include} ../_measured.inc
:start-after: <!-- section-couple-mach:start -->
:end-before: <!-- section-couple-mach:end -->
:::

### Comparison with the vortex lattice

The script `validation/section_couple.py` compares the couples and the moments at zero lift with the vortex lattice on the mean line. All the comparisons are with other calculations, not with measurements.

:::{include} ../_measured.inc
:start-after: <!-- section-couple-errors:start -->
:end-before: <!-- section-couple-errors:end -->
:::

### What a lifting line cannot give

A lifting line puts the whole lift of a strip on its quarter-chord line and reads one two-dimensional section per strip. This lifting line does not have these effects of a finite wing:

- the shift of the load point of the finite wing, aft at the centre of a swept-back wing and forward at its tips;
- the basic load of a swept cambered wing: the camber vortices wash the wing near the kink at the root and near the tips, and this wash changes the local lift. This lifting line reads each section with the zero-lift angle of its polar and does not add the wash. Lifting-surface methods treat the local lift and the local moment of each section as unknowns (Multhopp, ARC R&M 2884, 1950);
- the smaller camber couple of a short wing.

:::{include} ../_measured.inc
:start-after: <!-- section-couple-limits:start -->
:end-before: <!-- section-couple-limits:end -->
:::

:::{include} ../_measured.inc
:start-after: <!-- section-couple-lateral:start -->
:end-before: <!-- section-couple-lateral:end -->
:::

## Speed of the profile drag

$\mathbf W$ is the onset at the section (free stream, body rates and the wash of the bodies) plus the velocity that the vortices and their ground images induce at the section point. The speed $|\mathbf W|$ is that of the whole velocity, not only of its part in the section plane.

**Why the whole speed.** The skin friction of a section acts with the speed of the flow over it. Near the ground, the images of the vortices slow the flow at a lifting wing, so the friction falls. A comparison with the two-dimensional viscous panel method with its ground image supports the factor $|\mathbf W|^2$: it agrees well for heights of one chord and more. Below about half a chord the difference is larger. At the section point of the model, at three quarters of the chord, the median absolute difference of $C_d$ from the two-dimensional ground solution is 0.4 % at a height of two chords, 0.9 % at one chord, 2.6 % at half a chord and 4.3 % at 0.3 chord, with the polar read at the incidence of the vortex lattice (at the incidence of the lifting line: 0.8, 1.6, 3.4 and 4.6 %). With the free-stream dynamic pressure it is 2.7, 5.4, 8.5 and 9.6 %. The sections are NACA 0012, 2412 and 4412 at a Reynolds number of 3e6 with free transition, and NACA 2412 with transition at 5 % of the chord, at $c_l$ up to 1.3. At an equal lift, both surfaces of the section have a lower speed near the ground, the lower surface more than the upper surface. In sideslip and on a swept wing, the boundary layer of a section grows along the stream, and its drag follows the whole speed. For a laminar boundary layer on a yawed flat plate the drag lies along the velocity (R. T. Jones, NACA Report 884, 1947). A numerical study of a yawed wing section found the drag close to that of the unyawed section at the whole speed (J. Hodara and M. J. Smith, 40th European Rotorcraft Forum, 2014). The speed in the section plane alone would lower the drag by $\cos^2\beta$ at a sideslip angle $\beta$, which these sources do not support. A. D. Young and T. B. Booth (Aeronautical Quarterly 3, 1951; only the abstract was read) find that the profile drag of a yawed section falls about with the square root of the cosine of the yaw angle. The model does not include this decrease. Against that result it is about 3 % high at 20 deg of yaw, 7.5 % at 30 deg and 19 % at 45 deg, the same as the drag with the free-stream dynamic pressure. With separated flow the error is larger, because pressure drag falls faster with yaw: for a section with large separation (in reverse flow), Hodara and Smith give the cube of the cosine. For a drag that is all pressure drag, the model is then about 20 % high at 20 deg of yaw.

**The section point.** A lifting line takes $\mathbf W$ at the section points of its [section relation](numerical_lifting_line.md#section-relation). A vortex lattice has no section relation, so its strips make a lifting line for this speed: one horseshoe per strip with the strip circulation, the bound vortex on the quarter chord, the legs to the trailing edge and into the wake, and the section point at three quarters of the chord on the surface of the legs, without the two-dimensional velocity of the section's own vortex (J. Weissinger, NACA TM 1120, 1947; O. Cayon, M. Gaunaa and R. Schmehl, Energies 16, 3061, 2023). This is the default point of the lifting lines, so a lattice and a lifting line of one wing give about the same speed. The velocity at the force points of a lattice is not usable for the speed: where the bound vortices of two strips meet at an angle (sweep, dihedral, a winglet), it grows without limit when the strips become narrow. The section points also have a limit at a kink of the lattice: there the speed of a strip can depend on the mesh. Where two strips of very different widths meet, this happens also in symmetric flow. On a wing with a winglet at 89.4 deg and strips of 0.69 m and 0.018 m at one node (40 strips per side), $|\mathbf W|/V$ of the narrow strip is 1.32 in symmetric flow and 3.45 at 20 deg of sideslip, and $C_{D_p}$ of this case changes by 2 % between 40 and 80 strips. At a dihedral break in sideslip, it happens also with equal widths: on a wing with 30 deg of dihedral at 20 deg of sideslip, $|\mathbf W|/V$ of the root strip is 1.04 with 12 strips per side and 1.51 with 96, while $C_{D_p}$ converges. The lifting line does not show this in these cases (at most 1.04). It is rare: in 60 random wings with winglets (cant 60 to 89.5 deg) at 0 and 10 deg of sideslip with 80 strips per side, 5 of the 120 cases had a strip above 1.1 (at most 1.97), and $C_{D_p}$ differed from that of the lifting line by at most 0.17 %. The trust rating does not test this speed.

**Ground polars.** A polar of a ground height holds the velocity of the two-dimensional image of its section. $\mathbf W$ leaves this image out, as the nonlinear lifting line does, so the two-dimensional ground effect acts once. The images of the wing then give the speed at the height of each strip.

**Limits.** The induced velocity is that of the incompressible vortex system, also in compressible flow. The section polar is read at $\alpha_\text{eff}$, which the circulation sets. The model does not change the pressure distribution of the section near the ground, so it cannot give the full change of the pressure drag. Code: `ventorum.aero.drag_speed`.

## Moments

The moment about the reference point $\mathbf r_\text{ref}$ is

```{math}
\mathbf M = \sum (\mathbf r - \mathbf r_\text{ref}) \times \mathbf F + \sum \mathbf M_\text{section},
```

over all force points (bound vortices, chordwise legs, profile drag). The coefficients follow from the signs in [Conventions](conventions.md): $C_l = -M_x/(q_\infty S b)$, $C_m = M_y/(q_\infty S c)$, $C_n = -M_z/(q_\infty S b)$.

## Static stability derivatives

The agent tool `stability_derivatives` gives the static derivatives about the centre of gravity $x_{cg}$ [m] by central differences: $\pm$0.5 deg in $\alpha$ and $\pm$1 deg in $\beta$, on one mesh for all cases. The neutral point and the static margin are

```{math}
x_{np} = x_{cg} - c_\text{ref}\, \frac{C_{m\alpha}}{C_{L\alpha}}, \qquad
SM = \frac{x_{np} - x_{cg}}{c_\text{ref}},
```

with $C_{m\alpha}$ in the body axes. This is a small-angle form: it takes the lift as the force normal to the body x axis, and it ignores the drag and a vertical offset of the centre of gravity. Thus the computed neutral point moves a little with $x_{cg}$. It follows from $C_m(x) = C_m(x_{cg}) + C_L (x - x_{cg})/c_\text{ref}$ for a moment taken about a point a distance $x - x_{cg}$ aft (x aft, $C_m$ nose up), and from the definition of the neutral point, $\partial C_m / \partial\alpha = 0$ about it.

## Full aerodynamic derivative matrix

The function `derivative_matrix` combines the static, control, rate, and height derivatives into one matrix:

```{math}
\mathbf{M} = \begin{bmatrix}
\frac{\partial C_L}{\partial \alpha} & \frac{\partial C_L}{\partial \beta} & \cdots & \frac{\partial C_L}{\partial \delta_k} & \cdots & \frac{\partial C_L}{\partial \hat{p}} & \frac{\partial C_L}{\partial \hat{q}} & \frac{\partial C_L}{\partial \hat{r}} \\
\frac{\partial C_D}{\partial \alpha} & \frac{\partial C_D}{\partial \beta} & \cdots & \frac{\partial C_D}{\partial \delta_k} & \cdots & \frac{\partial C_D}{\partial \hat{p}} & \frac{\partial C_D}{\partial \hat{q}} & \frac{\partial C_D}{\partial \hat{r}} \\
\frac{\partial C_Y}{\partial \alpha} & \frac{\partial C_Y}{\partial \beta} & \cdots & \frac{\partial C_Y}{\partial \delta_k} & \cdots & \frac{\partial C_Y}{\partial \hat{p}} & \frac{\partial C_Y}{\partial \hat{q}} & \frac{\partial C_Y}{\partial \hat{r}} \\
\frac{\partial C_l}{\partial \alpha} & \frac{\partial C_l}{\partial \beta} & \cdots & \frac{\partial C_l}{\partial \delta_k} & \cdots & \frac{\partial C_l}{\partial \hat{p}} & \frac{\partial C_l}{\partial \hat{q}} & \frac{\partial C_l}{\partial \hat{r}} \\
\frac{\partial C_m}{\partial \alpha} & \frac{\partial C_m}{\partial \beta} & \cdots & \frac{\partial C_m}{\partial \delta_k} & \cdots & \frac{\partial C_m}{\partial \hat{p}} & \frac{\partial C_m}{\partial \hat{q}} & \frac{\partial C_m}{\partial \hat{r}} \\
\frac{\partial C_n}{\partial \alpha} & \frac{\partial C_n}{\partial \beta} & \cdots & \frac{\partial C_n}{\partial \delta_k} & \cdots & \frac{\partial C_n}{\partial \hat{p}} & \frac{\partial C_n}{\partial \hat{q}} & \frac{\partial C_n}{\partial \hat{r}}
\end{bmatrix}
```

The matrix has six fixed rows: $C_L, C_D, C_Y, C_l, C_m, C_n$.

The columns follow group order:
1. Static variables: $\alpha$ and $\beta$. With the height group (ground effect only), $\phi$ and $h/c_\text{ref}$ follow.
2. Control deflections: $\delta_k$ for each control name.
3. Nondimensional rates: $\hat{p} = p b / (2 V)$, $\hat{q} = q c / (2 V)$, $\hat{r} = r b / (2 V)$.

The units of each column are:
- $1/\text{rad}$ for angle and control variables ($\alpha, \beta, \phi, \delta$).
- Dimensionless ($-$) for height $h/c_\text{ref}$ and body rates $\hat{p}, \hat{q}, \hat{r}$.

Forces $C_L, C_D, C_Y$ are relative to the free stream in body, stability, and wind axes. The axes of the base condition stay fixed while the variables change. $\mathbf{R}$ is the rotation from the body axes to the target axes, and $\mathbf{L} = \operatorname{diag}(b_\text{ref}, c_\text{ref}, b_\text{ref})$.

In the static, height and control columns the variables do not depend on the axes. Only the moment rows turn, with the reference lengths:

```{math}
\begin{bmatrix} C_l \\ C_m \\ C_n \end{bmatrix}_\text{target} = \mathbf{L}^{-1} \mathbf{R} \mathbf{L} \begin{bmatrix} C_l \\ C_m \\ C_n \end{bmatrix}_\text{body}.
```

In the rate columns the rates are components of the angular velocity, so the rates turn together with the moments, as in `rate_derivatives`. With $\mathbf{F}$ the $3 \times 3$ force block (rows $C_L, C_D, C_Y$) and $\mathbf{J}$ the $3 \times 3$ moment block (rows $C_l, C_m, C_n$) of the rate columns:

```{math}
\mathbf{F}_\text{target} = \mathbf{F}_\text{body} \, \mathbf{L} \mathbf{R}^{T} \mathbf{L}^{-1}, \qquad
\mathbf{J}_\text{target} = \mathbf{L}^{-1} \mathbf{R} \mathbf{L} \, \mathbf{J}_\text{body} \, \mathbf{L} \mathbf{R}^{T} \mathbf{L}^{-1}.
```

Thus every column equals the result of its source function (`static_derivatives`, `height_derivatives`, `control_derivatives` and `rate_derivatives`) in the same axes.

## Assumptions

- The wake is straight and parallel to $\hat{\mathbf d}$ up to the Trefftz plane (no roll-up). The Trefftz plane is normal to $\hat{\mathbf d}$.
- The sections act at their quarter chord; profile drag and section moments come from two-dimensional data at $\alpha_\text{eff}$ (strip theory). The profile drag uses the local speed $|\mathbf W|$, the section moment the onset speed.

## Envelope

- `CDi_nearfield` is not reliable on swept wings; use `CDi`.
- With `wake_alignment="body"`, the Trefftz plane is normal to the body x-axis, not to the free stream; at large angles the two drag definitions differ.
- Profile drag from section data does not include interference or three-dimensional viscous effects.
- In sideslip the Trefftz-plane `CY_farfield` and `Cn_trefftz` of a planar wing are zero or nearly zero: the wake trace does not see the yaw and the side force of the sideslip. The near-field `Cn` of a planar wing passes the floor of the near/far rule at about 5 deg of sideslip, so the near/far warning is then expected; its text says so when the condition has sideslip.
- The viscous couplings compare the side force only, not `Cn`. The section profile drag of the two wing halves differs in sideslip and with a yaw rate, and gives a real near-field yawing moment that the inviscid far field cannot contain.

## Implementation

- `ventorum.aero.loads.compute_loads` and `compute_loads_batch` (near field, section data, moments).
- `ventorum.aero.loads.trefftz_induced_drag` and `trefftz_induced_drag_batch`; the kernel `ventorum.aero.vortex.trefftz_normalwash`.
- `ventorum.aero.loads.trefftz_lateral_batch` (`CY_farfield`, `Cn_trefftz`); `ventorum.core.trust.near_far_lateral_warnings` (the near/far warning).
- `ventorum.agent.tools.stability_derivatives`.

## Verification

- [V1](../verification_report.md), [V2](../verification_report.md): $C_{L\alpha}$ and $e$ against closed forms.
- [V8](../verification_report.md): section pitching moment at zero lift.
- `tests/test_section_couple.py` and `validation/section_couple.py`: the [section couple](#section-couple-of-a-strip).
- [V9](../verification_report.md): signs of $C_{l\beta}$, $C_{Y\beta}$ and $C_{n\beta}$.

## References

- R. T. Jones, [Effects of sweepback on boundary layer and separation](https://ntrs.nasa.gov/citations/19930091953), NACA Report 884, 1947.
- J. Hodara and M. J. Smith, [Improvement of crossflow aerodynamic predictions for forward flight at all advance ratios](https://dspace-erf.nlr.nl/server/api/core/bitstreams/6cf8b67f-f721-4824-b10d-5812e82ce08d/content), 40th European Rotorcraft Forum, Southampton, 2014.
- A. D. Young and T. B. Booth, [The profile drag of yawed wings of infinite span](https://doi.org/10.1017/S0001925900000640), *Aeronautical Quarterly* 3, 1951 (only the abstract was read).
- J. Weissinger, [The lift distribution of swept-back wings](https://ntrs.nasa.gov/citations/20030064148), NACA TM 1120, 1947.
- O. Cayon, M. Gaunaa and R. Schmehl, [Fast aero-structural model of a leading-edge inflatable kite](https://doi.org/10.3390/en16073061), *Energies* 16, 3061, 2023.
- M. W. Kutta, "Auftriebskräfte in strömenden Flüssigkeiten", *Illustrierte Aeronautische Mitteilungen* 6, 1902, p. 133; N. E. Joukowski, "Sur les tourbillons adjoints", *Travaux de la Section Physique de la Société Impériale des Amis des Sciences Naturelles* 13(2), 1906. (Cited as given in Katz and Plotkin 2001.)
- E. Trefftz, "Prandtlsche Tragflächen- und Propeller-Theorie", *Zeitschrift für Angewandte Mathematik und Mechanik* 1, 1921, pp. 206-218.
- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001, chapters 8 and 12.
- M. Drela, *Flight Vehicle Aerodynamics*, MIT Press, 2014, chapter 5.
- A. Goodman and J. D. Brewer, "Investigation at low speeds of the effect of aspect ratio and sweep on static and yawing stability derivatives of untapered wings", NACA TN 1669, 1948.
- R. D. Finck, *USAF Stability and Control DATCOM*, McDonnell Douglas Corporation for the Air Force Flight Dynamics Laboratory, Wright-Patterson Air Force Base, revised 1978 (AFWAL-TR-83-3048), section 6.2.3 (side force due to asymmetric deflection of control devices).
- C. E. Lan, *Calculation of lateral-directional stability derivatives of wings by a nonplanar quasi-vortex-lattice method*, NASA CR-165659, Kohlman Aviation Corporation, 1981, sections 3.1 to 3.3 (boundary condition, edge suction and streamwise vortex density, forces in sideslip). Only these theory sections are used here.
- W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic lifting-line theory", *Journal of Aircraft* 37(4), 2000, pp. 662-670.
