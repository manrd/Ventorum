# Check an airfoil before a polar sweep

Call `problems()` on the original points. Check each message before you
repanel the section. The following example moves two points on a NACA 0009.
It changes the mean line and keeps the thickness at every station.

```python
from ventorum.airfoil import AirfoilShape

section = AirfoilShape.naca("0009", n_points=161)
k = section.leading_edge_index
section.coords[[k - 2, k + 2], 1] += 0.0013  # chord units
for message in section.problems():
    print(message)
section.validate()
```

Messages that start with `note:` are warnings. The checks do not change
the points. `validate()` raises `AirfoilGeometryError` for too few points,
repeated consecutive points, clockwise order or self-intersection.
The agent tool `ventorum_airfoil_geometry` returns the messages in
`problems` for its output section. It normalizes the input first.
Check the original file separately if its orientation matters.

## Interpret the warnings

The following limits are Ventorum screening criteria. They are independent
of the unit of length. Point and panel indices start at zero. Panel `i`
joins points `i` and `i + 1`.

- **Point order.** The leading edge is the point farthest from the
  trailing-edge midpoint. Check its location if its stored x exceeds
  the minimum x by more than 0.000001 chord. A rotated section can give
  this note. Check for a reversal if x decreases by more than 0.000001
  chord on either surface as you go aft from the leading edge.
  The existing monotonicity check covers the full surface.
- **Spacing.** Check for a missing or misplaced point if one panel is
  more than four times as long as its neighbour.
- **Curvature.** The signed angle between consecutive panels gives the
  turn even at a vertical tangent. A turn above 2 deg and another below
  -2 deg indicate a change in the sign of curvature.
- **Slope.** A kink can cause an isolated large turn. The absolute turn
  must exceed 25 deg and the sum of the two adjacent absolute turns.
  Each panel at the kink must be at most 0.01 chord long. These conditions
  let a smooth nose turn through a large angle on a coarse mesh.

The spacing, reversal and turn checks use the first 5 percent of the
chord along the stored x axis. The reversal check requires both ends
of the panel in this region.

## Check the mean line

The check uses a copy with unit chord. It requires both surfaces to
increase strictly in x from the leading edge. Correct any reversal first.
The check uses all stations from both surfaces in their common x range.
It interpolates each ordinate linearly. The mean line is the average of
the ordinates. The maximum thickness is the largest difference between
the upper and lower ordinates.

At each station, compare the mean line with its values 0.01 chord ahead
and aft. Use the end of the range if a comparison point falls outside it.
When the first two surface stations after the nose differ by more than
1e-12 chord, start the comparison at the later station. This avoids a
false peak from interpolation across the nose.

The check reports the largest peak or trough if it differs from **both**
neighbours in the same direction by more than 0.5 percent of the maximum
thickness. A smooth, highly cambered section can have a large camber
without a local oscillation.

Inspect the original points near the reported station. Compare them with
the section definition. `repanel()` redistributes points on a spline.
It can retain a kink or change the peak. Check the new points and the
convergence of each angle before you use the polar. An empty list of
warnings does not guarantee convergence.

## Sources

- M. S. Selig, A. Gopalarathnam, P. Giguère and C. A. Lyon,
  [Systematic Airfoil Design Studies at Low Reynolds Numbers](https://m-selig.ae.illinois.edu/pubs/SeligGopalarathnamGiguereLyon-2001-AIAA-Fixed-and-Flapping-Wing-MAVs-HiRes.pdf),
  AIAA, 2001, chapter 8. The authors describe close spacing near the nose.
- R. L. Campbell, [An Approach to Constrained Aerodynamic Design with
  Application to Airfoils](https://ntrs.nasa.gov/citations/19930003133),
  NASA TP-3260, 1992, pp. 3-4. The method checks surface curvature and
  smooths the nose camber line.
- W. Li and S. Krist, [Spline-Based Smoothing of Airfoil Curvatures](https://ntrs.nasa.gov/citations/20080048204),
  NASA Tech Briefs, September 2008. The authors discuss curvature
  oscillations near the ends of a section.
