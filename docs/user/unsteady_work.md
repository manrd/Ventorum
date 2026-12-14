# Estimate unsteady work and follow progress

Set `estimate_only=True` to compare two proposed runs before you start
either solve. The return value is an integer in equivalent kernel pair
evaluations. One pair gives the influence of one ring or panel at one point.
The estimate also assigns work to matrix factorisations and solves.
Use it to compare the work on different meshes or for different histories.
It gives no duration in seconds.

```python
import ventorum as vt

wing = vt.LiftingSurface(
    name="wing", semi_span=3.0,
    sections=[vt.WingSection(y_frac=0.0, chord=1.0),
              vt.WingSection(y_frac=1.0, chord=0.3)],
)
condition = vt.FlightCondition(V_inf=20.0, alpha=0.0)
settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=8)
case = (wing, condition, settings)

for steps in (10, 20):
    print(steps, vt.time_response(*case, n_steps=steps, estimate_only=True))
print(vt.dynamic_derivatives(*case, k=[0.0, 0.2], estimate_only=True))
print(vt.indicial_response(*case, kind="gust", s_end=4.0, estimate_only=True))
```

The functions use the agent tools' work formulas with the mesh selected
for the Python call. They build the mesh and skip the steady and
unsteady solves. A time-response estimate checks the motion, control
and gust inputs and the wake memory limit as a solve does. It does not
call a motion, control or gust callable. A panel estimate checks the
deflection limits of supplied arrays. Neither method checks the
flight path for ground contact in an estimate.

## Panel time marches

For `solver_type="panel3d"`, `time_response` and `indicial_response` use
the full surface count with tips and control stations. The estimate
counts body and wake influences, ground images, dense factorizations
and triangular solves. It allows one extra right-hand side per strip
for each attached wake row. A steady start uses a compressed sheet.
Each control movement can change the body matrix. Each change in
height or attitude can change the image matrix. The estimate allows
these changes at every step. Symmetry or a fixed pose can reduce the
actual work.

Morino sets the wake strength from the doublet jump. With
`panel_kutta="pressure"`, the estimate also reserves the full Newton
iteration limit at each sample, including time zero. Each iteration
allows for the strip sensitivities, the pressure Jacobian solve and
the trailing-edge updates during the line search. It also allows for
the singular value check of the Jacobian and a least-squares step.
The solver can reuse the sensitivities and stop early.

A disturbed steady start can require a separate pressure solve on the
initial sheet. The estimate includes that solve and the steady reference
work. The free-flight tools also allow for an initial sheet in the trim
probe. For an indicial response the estimate counts Newton iterations
in both histories and allows for the steady perturbations.

A steady pressure solve applies the sparse surface gradient at each
evaluation. Its stencil is not known before the mesh operator is
built, so the estimate bounds the operator by a dense matrix. This
bound can be much larger than the actual work.

At fixed end time, a larger `resolution` increases both the chord
count and the number of steps. An explicit `dt` [s] sets the step
independently and can give a trust note. The panel indicial response
always subtracts a second history, including at zero mean lift.

## What increases the work on the lattice

Let $S$ be the total strip count, $C$ the chordwise count and $N = SC$
the bound panel count. Include both halves of a symmetric wing in $S$.
The default wake row length $d$ [m] is the strip-width-weighted mean
trailing-edge panel length. The default time step is $d/V_\infty$ [s].
Short trailing-edge panels can increase the work even at fixed $N$.

- **Dynamic derivatives.** The discrete wake has about
  $R = \mathtt{wake\_chords}\,c_\text{ref}/d$ rows of $S$ rings each.
  The wake term grows as $NSR$. The estimate assumes a loaded mean state.
  It includes bound work proportional to $N^2$, two dense factorisations
  of order $N^3$ and a solve term proportional to $(K+2)N^2$ for $K$
  requested frequencies, the zero limit and the probe. Each control mode
  adds work. Ground images add work that includes a term of order $N^2 C$.
- **Time response.** With $M$ steps and $R_0$ initial rows, the wake
  ends with $R_0+M$ rows. The wake term grows as
  $NS[(M+1)R_0 + M(M+1)/2]$. Doubling a long impulsive march thus
  gives about four times the wake work. A steady start adds
  $R_0=\lceil L_0/(V_\infty\Delta t)\rceil$ rows for length $L_0$ [m].
  The estimate counts one bound factorisation in free air without
  controls. In ground effect or with control surfaces it allows one
  per sample, even if the solver can reuse a matrix.
- **Indicial response.** The end time is
  $s_\text{end} c_\text{ref}/(2 V_\infty)$ [s]. The estimate allows
  two time marches. A loaded case subtracts a second history without
  the step. An unloaded case needs only the first march.

## Follow a solve

Progress is off by default. Set `progress=True` to write and flush a line
on stderr after each requested frequency or time step. To use your own
display, pass a function that accepts two integers.

```python
def report(completed, total):
    print(f"{completed}/{total}", flush=True)

derivatives = vt.dynamic_derivatives(*case, k=[0.0, 0.2], progress=True)
history = vt.time_response(*case, n_steps=10, progress=report)
gust = vt.indicial_response(*case, kind="gust", s_end=4.0, progress=report)
print(gust.trust.warnings)
```

The count starts at one. A time history excludes the initial sample at
0 s. An indicial run counts both marches together when it needs two.
Repeated steps after a GPU restart do not advance the count twice.
The harmonic count includes repeated requests and excludes an extra
internal probe. GPU batch assembly and solution can precede the first
frequency update. The solver can still have work after the last update.

Check `trust.warnings` even for a HIGH rating. If any lattice strip has
`dx_TE/dx_w` outside `[0.8, 1.25]`, the warning gives the range.
The warning alone leaves the score and rating unchanged. A sharp gust
can give alternating lift increments as the front crosses a tapered wing.
See [gust front sampling](../theory/unsteady_time_domain.md#gust-front-sampling)
and the [harmonic wake](../theory/unsteady_vortex_rings.md#harmonic-wake-and-3d-far-wake-tail).
