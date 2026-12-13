# Airfoil geometry

This chapter gives the coordinate convention, the file formats and the geometry checks of the 2D airfoil tools.

## Coordinate convention

A section is a numpy array of shape (N, 2), float64, in Selig order: from the trailing edge along the upper surface to the leading edge, then along the lower surface back to the trailing edge. The order is counterclockwise, so the signed shoelace area is positive. Unit chord has the leading edge at (0, 0) and the trailing-edge midpoint at (1, 0). A closed trailing edge repeats the same point at the start and the end. The `normalized` method moves any shape to this frame: it translates the leading edge to the origin, rotates the trailing-edge midpoint onto the x axis and scales the chord to one.

The `upper` and `lower` methods each return one surface from the leading edge to the trailing edge, both with the leading-edge point first. The leading edge is the stored point farthest from the trailing-edge midpoint (`ventorum.airfoil.geometry.leading_edge_index`); this is the one leading-edge definition of the package, and {doc}`airfoils` explains where each tool uses it. Thickness is the upper y minus the lower y at one chord station, and camber is the mean of the two, both by linear interpolation on each surface. `max_thickness` and `max_camber` search along x of the stored frame from the leading edge to the trailing edge of the reference geometry (`reference_geometry`: the stored one, for example the section before a flap deflection, or else the leading edge and the trailing-edge midpoint of the points). They give the station as a fraction of that chord from the leading edge, and `max_camber` measures the camber from the chord line. A translated section therefore gives the same values as the section before the translation.

## File formats

Three plain-text formats are read. The reader detects the format from the first lines.

- Selig: an optional name line, then x y pairs in Selig order (M. S. Selig and co-workers, *Summary of Low-Speed Airfoil Data*, 1995).
- Lednicer: a name line, a line with the point counts of the upper and lower surfaces (two numbers larger than 1, for example `61 61`), then the upper surface from the leading edge to the trailing edge, a blank line, and the lower surface from the leading edge to the trailing edge. The reader merges the duplicated leading-edge point. A Lednicer file without the name line is also read: its first line holds two whole numbers of at least 2 whose sum equals the number of data lines that follow. Two numbers that fail this count stay a data point.
- Plain: x y pairs with no header. The name then comes from the file stem.

Separators are spaces, tabs or commas. Lines that start with `#` are comments and blank lines are skipped. A file in reverse order (lower surface first, clockwise) is reversed to Selig order, so its signed area is positive.

The writers store the same point order with a fixed number of digits (`precision`, default 6). A file written and read again returns the same points to the written precision.

## Geometry checks

`problems()` lists hard defects and advisory notes. A valid shape can
have notes. An empty list means that none of the checks found a problem.
The checks do not change the polygon.

`validate()` raises `AirfoilGeometryError` for any of four hard defects.

- The polygon has fewer than 10 points.
- Two consecutive points are at most 1e-12 chord units apart.
- The order is clockwise (negative signed area).
- Two edges that do not share a vertex cross or touch. The closing edge
  across the trailing-edge gap is part of this test.

### Surface order and nose shape

The input order check reports a decrease of more than 1e-12 chord units
in x on either surface from nose to tail. This tolerance also excludes
round-off in normalized x. A rotation can give an input order note.
For example, the point farthest from the trailing-edge midpoint has
minimum x in chord axes. A different point can have minimum x in input
axes. The difference alone gives no additional note.

The other checks use a normalized copy with two surfaces and no repeated
consecutive points. The nose region ends at $x/c = 0.05$. It includes
the displaced stations in the nose tests and excludes the main part of
the section, where a designed change of curvature is common.

- **Order.** A panel with both ends in this region can still run forward
  in chord axes. The check gives its index in the surface order note.
  If a slope jump occurs at the split, the note can also give the two
  minimum-x locations.
- **Spacing.** Compare the lengths of the two panels at each vertex.
  Give a note if the larger exceeds four times the smaller. Cosine
  spacing alone gives a ratio near three at the nose. The higher limit
  leaves room for this clustering. A short panel inserted on a straight
  segment can affect convergence even if the outline stays the same.
- **Curvature sign.** The signed turn $\theta_i$ from one panel to the
  next is positive on a convex nose in Selig order. Use the cross product
  and dot product in `atan2` so a vertical tangent needs no special case.
  Require turns above 2 deg and below -2 deg. This excludes small changes
  on the smooth controls but detects a displaced upper point that makes
  a local hollow.
- **Slope jump.** For consecutive points $P_{i-1},P_i,P_{i+1}$, the
  signed inverse radius of their circle is
  $K_i=2\sin(\theta_i)/|P_{i+1}-P_{i-1}|$ [1/chord]. Require a turn
  above 25 deg and $K_i$ greater than twice both adjacent magnitudes.
  Also require $K_{i-1}<K_{i-2}$ or $K_{i+1}<K_{i+2}$. The last condition
  tests for a local dip beside the peak. On a smooth, coarse nose the
  curvature can rise rapidly to a large peak without this dip.

### Mean line

The check requires strictly increasing x on both normalized surfaces.
It skips a shape if the stored reference trailing edge differs from the
current midpoint by more than 1e-12 chord. This detects a deflected flap
from its reference geometry. A hinge changes the slope by design.
Files that store only the points lose this information.

Use the stations of each surface in turn. Interpolate the opposite
surface linearly within the common x range. Two almost coincident
stations from opposite surfaces thus stay on separate grids. Omit the
nose. Start both grids at or beyond the later of the first two surface
stations. Use the first retained point only as a neighbour. This avoids
the apparent peak caused by interpolation across a straight nose panel.

For the mean ordinate $m_i$ at station $x_i$, form the second difference
relative to the line between its neighbours on the same grid.

```{math}
r_i = m_i - m_{i-1} -
\frac{x_i-x_{i-1}}{x_{i+1}-x_{i-1}} (m_{i+1}-m_{i-1}).
```

The checks treat first stations within 1e-12 chord as coincident and
residuals within 1e-12 chord of zero as zero. This keeps rotation
round-off from creating a sign change on a straight mean line.
An isolated peak or trough gives a residual of opposite sign to each
available adjacent residual. There must be at least one such neighbour.
Require $|r_i|$ to exceed both 0.5 percent of the maximum thickness
on this grid and 0.75 percent of the local thickness. Report the largest
ratio to the larger limit. The first limit keeps the test finite at
thin ends. The second distinguishes the same displacement on thin and
thick sections near mid-chord. Neighbouring stations preserve the full
height of a one-point bump when the mesh changes.

### Basis and limitations

Campbell (1992) modifies the surface curvature and smooths the surface
and the nose camber line. Li and Krist (2008) discuss oscillations in
the curvature near the ends of an airfoil. Ventorum uses these geometric
indicators to locate points for inspection. The numerical limits are
Ventorum screening criteria. Neither source specifies these cutoffs.
See {doc}`/user/how_to_check_airfoil` for a reproducible example.

The limits were chosen to clear the smooth controls and to flag the
listed defects. In the Ventorum-2D sweeps (3 angles × 3 Reynolds numbers
per case), some defects below the limits and some smooth coarse sections
also lost convergence. A note marks a point to inspect, not a predicted
failure. The sweeps used free transition at Reynolds numbers of 0.5, 2
and 7.6 million and angles of -2, 0 and 4 deg.

- **Spacing and order.** The four-to-one limit leaves the cosine meshes
  clear and catches a split at 5 percent of a nose panel. A split at
  25 percent of the panel gives no note. Both splits reduced convergence
  by the same amount, so this limit does not predict convergence.
  Swapping points can also make the polygon cross
  itself. A reversal in chord axes identifies the panel even when a
  rotation hides it in the input axes.
- **Turns.** On a NACA 0009 with 161 points, moving the first upper
  ordinate by 0.0005 chord left the peak below 25 deg. A displacement
  of 0.001 chord crossed both the angle and the two-to-one curvature
  limits and reduced convergence. Moving the tenth ordinate by the
  same amount caused a turn below -2 deg within the first 5 percent
  of the chord. The sign test caught this defect without a slope jump.
- **Camber.** The maximum-thickness limit catches a displacement of
  0.001 chord on just one surface at the second NACA 0009 station.
  The local limit separates a 0.001 chord change of the mean line
  on NACA 0009 and 0018 at the same station near $x/c = 0.15$.
  At $x/c$ near 0.3, increasing the displacement on both NACA 0009
  surfaces from 0.0005 to 0.001 chord crossed the local limit and
  reduced convergence.

Smaller changes can also affect a solution. Some smooth thin sections
on coarse grids failed to converge without a local shape defect.
Check mesh resolution and convergence separately.

A smooth section can also get a note. Uniform spacing or about 20
panels per surface can give a slope-jump or mean-line note, for example
at a change of curvature in a five-digit mean line or near the camber
peak of a NACA 9906. The tests list these cases as known limits.
Tabulated historical coordinates with few digits often give the
mean-line note near the nose or the trailing edge. There, rounding
and coarse stations can change the sign of the second difference.
Compare such a note with the source of the coordinates before you
change the points.

## Implementation

- `ventorum.airfoil.geometry.AirfoilShape`: storage, `normalized`, `upper`, `lower`, `thickness`, `camber`, `max_thickness`, `max_camber`, `area`, `problems`, `validate`.
- `ventorum.airfoil.io.parse_airfoil`, `read_airfoil`, `write_selig`, `write_lednicer`.

## References

- M. S. Selig, J. J. Guglielmo, A. P. Broeren and P. Giguere, *Summary of Low-Speed Airfoil Data*, Vol. 1, SoarTech Publications, 1995.
- I. H. Abbott and A. E. von Doenhoff, *Theory of Wing Sections*, Dover, 1959, chapter 6.
- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001, chapter 11.
- R. L. Campbell, [An Approach to Constrained Aerodynamic Design with Application to Airfoils](https://ntrs.nasa.gov/citations/19930003133), NASA TP-3260, 1992.
- W. Li and S. Krist, [Spline-Based Smoothing of Airfoil Curvatures](https://ntrs.nasa.gov/citations/20080048204), NASA Tech Briefs, September 2008.
