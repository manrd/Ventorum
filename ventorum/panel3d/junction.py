# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Closed wing-body mesh for the 3D panel method.

A wing that passes through a body and the body itself become one closed
surface. The nodes of the wing root section lie on the exact body surface and
are nodes of the body mesh, the body has no panel inside the root section, and
the wing has no root cap. So the internal Dirichlet condition holds in one
volume, and no panel of one component is inside the other one. Maskew (1987,
section 4.6) uses this form for the first wing-body case of the report ("the
wing and body form one complete volume") and does not recommend two separate
overlapping models.

Envelope
--------
:func:`check_junction` accepts one body of revolution with pointed ends, its
axis parallel to x in the plane y = 0, and one symmetric mid wing without root
twist, root dihedral or deflected control. The chord line of the root lies on
the body axis plane, so the trailing-edge node of the root is on the side
meridian of the body (within about 1e-5 chord for a cambered section, whose
closed trailing edge the wing mesher puts that near to the chord line). Every
other contact of a lifting surface and a body is refused with its reasons. An
analysis also needs a body radius of at most ``JUNCTION_RATIO_LIMIT`` times the
semi-span. This limit is not in the mesher, so that the validation script can
measure larger bodies.

Junction curve
--------------
Each chord station of the wing gives one line along the span on the upper and
one on the lower surface. The junction node is the point where this line meets
the body surface, y^2 + z^2 = r(x)^2 (bisection to round-off). A line that
enters the body again outboard of this point is refused: the mesh has only one
junction on each side. The exposed wing starts at the outermost junction node.
Its spanwise stations are those of a wing with the span of the exposed part,
so a strip has the same width as on the two exposed halves joined without the
body, except when the root strip would be too narrow (next section).

Width of the root strip
-----------------------
The automatic spacing of a swept wing puts narrow strips at the root, because
the two halves of a wing alone meet there at a kink. On a body the two halves
do not meet. The doublet of the body is constant on each panel, so a root strip
that is much narrower than the body panel beside it gets a wrong strength: the
jump of the body doublet behind the wing then differs from the strength of the
root wake, and the lift is too low. So the automatic spacing keeps the
clustered strips only while the root strip is at least
``JUNCTION_ROOT_STRIP_LIMIT`` times the width of the body panel beside it, as on
a coarse mesh. Below this limit the exposed wing has the half-cosine stations,
which are wide at the root and narrow at the tip. A spacing rule that the
caller gives is used as it is. validation/panel3d_wing_body.py measures both
rules (option --root-strip-table).

Body rings
----------
The body has one ring at each chord station of the root section. On such a
ring the circle is split into an upper and a lower arc that end on the
junction nodes. The rings of :func:`ventorum.panel3d.body_mesh.mesh_body`
outside the root chord stay, except next to the wing. The cosine chord stations
are very close at the leading and trailing edges, so the ring steps outside the
root chord grow from the end step of the chord stations by a ratio of at most
``JUNCTION_RING_GROWTH`` until they reach the steps of the body stations. The
corners of a body table with straight lines between its stations stay in this
zone. A corner inside the root chord is not kept: the body is cut there by less
than one chord step.

Jump line
---------
Behind the trailing edge the wake of the wing root lies against the body side
along the meridian z = 0 (measured from the body axis). The doublet of the
body jumps across this line by the strength of the root wake strip. The mesh
has a node line there, and ``PanelMesh.cut_edges`` lists its edges from the
trailing-edge node to the last ring and then on the tail disk to the axis.
Maskew (1987, sections 3.1.3 and 3.4) ends the neighbour relations of the
surface gradient "where a wake surface butts up to the fuselage side". The
wing-body junction line needs no list: the two sides have different panel
kinds, and the gradient does not use values across a kind boundary.

Published sources
-----------------
* Maskew, B., 1987, Program VSAERO Theory Document, NASA CR-4023, sections
  3.1.3, 3.4, 3.5 and 4.6 (one closed volume, neighbour relations at a
  potential jump, the rigid wake line on the fuselage side).
* Hess, J. L. and Smith, A. M. O., 1967, Calculation of potential flow about
  arbitrary bodies, Progress in Aeronautical Sciences, Vol. 8, pp. 1-138
  (panel layout of closed bodies).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from ventorum.bodies.geometry import SlenderBody, _touching_pairs, validate_body
from ventorum.core.errors import InputError, ValidityError
from ventorum.geometry.lattice import _surface_eta, resolve_spacing, surface_reference_line
from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS, _pointed_ends, _ring_stations, _section_axes
from ventorum.panel3d.images import reconstruct_full_mesh
from ventorum.panel3d.mesh import (
    PanelMesh,
    _active_controls,
    _as_coord_list,
    _check_no_node_displacements,
    _close_trailing_edge,
    _resample_section,
    _target_x,
    mesh_lifting_surface,
)

__all__ = [
    "JUNCTION_RATIO_LIMIT",
    "JUNCTION_RING_GROWTH",
    "JUNCTION_ROOT_STRIP_LIMIT",
    "check_junction",
    "mesh_wing_body",
]

#: Largest ratio [-] of the largest body radius to the semi-span of the wing
#: that :func:`check_junction` accepts. All checks of
#: validation/panel3d_wing_body.py pass at the measured ratios up to this value,
#: and two of them fail at 0.3.
JUNCTION_RATIO_LIMIT = 0.2

#: Largest ratio [-] of two neighbour ring steps of the body next to the root
#: chord. A smaller ratio gives more rings. validation/panel3d_wing_body.py
#: measures the effect of the ratio on the loads.
JUNCTION_RING_GROWTH = 2.0

#: Smallest width of the root strip over the width of the body panel beside it
#: [-] for which the automatic spacing keeps strips that are clustered at the
#: root. Below it the exposed wing gets the half-cosine spacing. A mesh choice
#: from the measurements of validation/panel3d_wing_body.py (option
#: --root-strip-table) on wings with a sweep up to 45 deg. A smaller value leaves
#: root strips for which the jump of the body doublet is outside the limit of the
#: acceptance table. With a larger value the rule changes between the levels of
#: this table at the largest body: the neutral point then moves by more than its
#: limit between two levels, although it converges with each of the two rules.
#: The joined exposed wing, the reference of the drag check, also needs the
#: clustered strips at its centre kink on a coarse mesh.
JUNCTION_ROOT_STRIP_LIMIT = 0.2

#: Largest height of the root section over the local body diameter [-]. At
#: this limit the arc of the body above the section still spans 120 deg, so
#: the panels around the body keep at least two thirds of their size. A mesh
#: choice, not a calibrated value.
_ROOT_HEIGHT_LIMIT = 0.5

#: Tolerance of the mid-wing, root-twist and root-dihedral tests: distance of
#: the root chord line from the body axis plane over the largest body
#: diameter [-], and twist [rad].
_ON_AXIS_TOL = 1e-6

#: Chordwise count [-] of the junction curve in the envelope check.
_CHECK_N_CHORD = 40


class _JunctionScopeError(InputError, ValidityError):
    """A wing and a body touch outside the envelope of the wing-body mesh.

    It is an ``InputError``. It is also a ``ValidityError``, the class that
    ``check_body_support`` raises for a wing that touches a body, so a caller
    that catches that class works for both.
    """


@dataclasses.dataclass(frozen=True)
class _JunctionCurve:
    """Junction nodes of the right half wing on the body surface.

    Attributes
    ----------
    upper, lower : numpy.ndarray
        Nodes [m] from the leading to the trailing edge, shape (nc + 1, 3).
        The first and the last node are common to the two sides.
    eta_root : float
        Largest span fraction of the junction nodes [-]: the exposed wing
        starts there.
    """

    upper: np.ndarray
    lower: np.ndarray
    eta_root: float


def _axis_height(body: SlenderBody) -> float:
    """Return the height z [m] of the straight axis of a body in geometry axes."""
    offset = 0.0 if body.centerline_z is None else float(body.centerline_z[0])
    return float(body.position[2]) + offset


def _radius_squared(body: SlenderBody, x: np.ndarray) -> np.ndarray:
    """Return the squared section radius [m^2] at geometry stations x [m], -1 outside the body length."""
    local = np.asarray(x, dtype=float) - float(body.position[0])
    x0, x1 = float(body.x[0]), float(body.x[-1])
    radius = _section_axes(body, np.clip(local, x0, x1))[0]
    return np.where((local >= x0) & (local <= x1), radius**2, -1.0)


def _section_rows(surface, section_coords, xt: np.ndarray):
    """Return the section stations, chords [m] and closed section ordinates of a wing.

    Returns
    -------
    tuple of numpy.ndarray
        Span fractions of the sections [-] and chords [m], shape (n_sec,),
        and the upper and lower ordinates in chord units, shape
        (n_sec, nc + 1). The two sides have common first and last values, as
        the nodes of the wing mesh.
    """
    order = sorted(range(len(surface.sections)), key=lambda i: float(surface.sections[i].y_frac))
    coords = _as_coord_list(section_coords, len(surface.sections))
    upper, lower = [], []
    for i in order:
        yu, yl = _close_trailing_edge(xt, *_resample_section(coords[i], xt))
        for end in (0, -1):
            yu[end] = yl[end] = 0.5 * (yu[end] + yl[end])
        upper.append(yu)
        lower.append(yl)
    fractions = np.array([float(surface.sections[i].y_frac) for i in order])
    chords = np.array([float(surface.sections[i].chord) for i in order])
    return fractions, chords, np.vstack(upper), np.vstack(lower)


def _junction_curve(surface, section_coords, body: SlenderBody, xt: np.ndarray) -> _JunctionCurve:
    """Return the points where the chord-station lines of the right half wing meet the body surface.

    The root chord line is on the axis plane of the body (no twist and no
    dihedral inboard of the junction). The height z of a line is measured
    from the axis. The junction is the first span fraction where the distance
    from the axis is larger than the radius.

    Raises
    ------
    _RootOutside
        If a chord station of the centre section is outside the body, if a
        line does not leave the body before the tip, or if a line enters the
        body again outboard of its junction node.
    """
    fractions, chords, upper, lower = _section_rows(surface, section_coords, xt)
    ordinates = np.concatenate([upper, lower], axis=1)
    xi = np.concatenate([xt, xt])
    column = np.arange(xi.size)
    position = np.asarray(surface.position, dtype=float)

    def line(eta):
        """Return x [m], y [m] and the height over the axis [m] of each line at its span fraction."""
        i = np.clip(np.searchsorted(fractions, eta, side="right") - 1, 0, fractions.size - 2)
        t = (eta - fractions[i]) / (fractions[i + 1] - fractions[i])
        chord = (1.0 - t) * chords[i] + t * chords[i + 1]
        height = chord * ((1.0 - t) * ordinates[i, column] + t * ordinates[i + 1, column])
        x_le, y, _ = surface_reference_line(surface, eta)
        return position[0] + x_le + chord * xi, y, height

    def outside(eta):
        x, y, height = line(eta)
        return y**2 + height**2 - _radius_squared(body, x)

    if not np.all(outside(np.zeros(xi.size)) < 0.0):
        raise _RootOutside("centre")
    grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 257), fractions]))
    values = np.stack([outside(np.full(xi.size, eta)) for eta in grid])
    first = np.argmax(values > 0.0, axis=0)
    if not np.all(np.any(values > 0.0, axis=0)):
        raise _RootOutside("tip")
    again = np.any((values <= 0.0) & (np.arange(grid.size)[:, None] > first), axis=1)
    if np.any(again):
        raise _RootOutside("again", float(grid[np.argmax(again)]))
    lo, hi = grid[first - 1], grid[first]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        far = outside(mid) > 0.0
        lo, hi = np.where(far, lo, mid), np.where(far, mid, hi)
    eta = 0.5 * (lo + hi)
    x, _, height = line(eta)
    side = np.sqrt(np.maximum(_radius_squared(body, x) - height**2, 0.0))
    points = np.column_stack([x, side, _axis_height(body) + height])
    n = xt.size
    return _JunctionCurve(upper=points[:n], lower=points[n:], eta_root=float(np.max(eta)))


class _RootOutside(ValueError):
    """The wing has no single closed junction curve on the body.

    The first argument names the place ("centre", "tip" or "again"), and the
    second argument of "again" is the span fraction [-] of the second entry.
    """

    def reason(self) -> str:
        """Return the reason [text] for the refusal."""
        return _OUTSIDE_TEXT[self.args[0]].format(*self.args[1:])


def _body_reasons(body: SlenderBody) -> list[str]:
    """Return the reasons [text] why a body is outside the envelope of the junction."""
    reasons = []
    size = max(float(np.max(body.width)), float(np.max(body.height)))
    if not np.allclose(body.width, body.height, rtol=0.0, atol=_ON_AXIS_TOL * size):
        reasons.append("the body sections must be circular (equal width and height at every station)")
    pointed = _pointed_ends(body)
    blunt = [end for end, is_pointed in zip(("nose", "tail"), pointed) if not is_pointed]
    if blunt:
        reasons.append(f"the body must have pointed ends (it has a blunt {' and a blunt '.join(blunt)})")
    if body.centerline_z is not None and float(np.ptp(body.centerline_z)) > _ON_AXIS_TOL * size:
        reasons.append("the body axis must be straight (a constant centerline_z)")
    if any(float(getattr(body, name)) != 0.0 for name in ("roll", "pitch", "yaw")):
        reasons.append("the body axis must be parallel to x (zero roll, pitch and yaw)")
    if float(body.position[1]) != 0.0 or bool(body.mirror_y):
        reasons.append("the body axis must be in the plane y = 0 (position y zero, no mirror)")
    return reasons


def _wing_reasons(surface, body: SlenderBody) -> list[str]:
    """Return the reasons [text] why a wing is outside the envelope, without the junction curve."""
    reasons = []
    size = float(np.max(body.width))
    if not bool(surface.is_symmetric) or bool(surface.mirror_y):
        reasons.append("the wing must be one symmetric surface (is_symmetric=True) that passes through the body")
    height = float(surface.position[2]) + float(surface_reference_line(surface, np.zeros(1))[2][0])
    offset = height - _axis_height(body)
    if abs(offset) > _ON_AXIS_TOL * size:
        reasons.append(f"the wing must be a mid wing: its root chord line is {offset:g} m from the body axis")
    if _active_controls(surface):
        reasons.append("the wing must have no deflected control")
    return reasons


def _root_reasons(surface, body: SlenderBody, curve: _JunctionCurve) -> list[str]:
    """Return the reasons [text] why the root section of a wing is outside the envelope."""
    reasons = []
    order = sorted(surface.sections, key=lambda s: float(s.y_frac))
    fractions = np.array([float(s.y_frac) for s in order])
    twists = np.array([float(s.twist) for s in order]) + float(surface.incidence)
    root = curve.eta_root
    inboard = np.append(fractions[fractions < root], root)
    twist = np.interp(inboard, fractions, twists)
    if np.any(np.abs(twist) > _ON_AXIS_TOL):
        worst = float(twist[np.argmax(np.abs(twist))])
        reasons.append(
            f"the wing must have no root twist: the twist with the incidence is {math.degrees(worst):g} deg "
            f"inboard of or at the body side (span fraction {root:.4g}). Add a section without twist at the "
            "body side when the twist starts there"
        )
    # The first exposed row runs to the next section, so its dihedral counts too.
    beyond = np.append(inboard, fractions[fractions >= root][:1])
    height = surface_reference_line(surface, beyond)[2]
    if np.ptp(np.append(height, surface_reference_line(surface, np.zeros(1))[2])) > _ON_AXIS_TOL * np.max(body.width):
        reasons.append("the wing must have no root dihedral (from the plane y = 0 to the first section outboard "
                       "of the body side)")
    ratio = 0.0
    for side in (curve.upper, curve.lower):
        radius = np.sqrt(np.maximum(_radius_squared(body, side[:, 0]), 1e-300))
        ratio = max(ratio, float(np.max(np.abs(side[:, 2] - _axis_height(body)) / radius)))
    if ratio > _ROOT_HEIGHT_LIMIT:
        reasons.append(
            f"the height of the root section must be at most {_ROOT_HEIGHT_LIMIT:g} of the local body diameter "
            f"(it is {ratio:.3g})"
        )
    return reasons


_OUTSIDE_TEXT = {
    "centre": "the root chord must lie inside the body, behind the nose and ahead of the tail",
    "tip": "the wing tip must be outside the body",
    "again": "the wing must not enter the body again outboard of the body side (it does from the span fraction {:.2g})",
}


def _geometry_reasons(surface, section_coords, body: SlenderBody) -> list[str]:
    """Return the reasons [text] why a wing and a body are outside the envelope of the junction."""
    reasons = _body_reasons(body) + _wing_reasons(surface, body)
    if reasons:
        return reasons
    try:
        curve = _junction_curve(surface, section_coords, body, _target_x(_CHECK_N_CHORD, "cosine"))
    except _RootOutside as exc:
        return [exc.reason()]
    return _root_reasons(surface, body, curve)


def _refusal(surface, body: SlenderBody, reasons: list[str]) -> _JunctionScopeError:
    """Return the refusal of a junction with the names of the two components and its reasons."""
    return _JunctionScopeError(
        f"Body {body.name!r} and surface {surface.name!r} touch or intersect, and this wing-body junction is "
        f"outside the envelope of the 3D panel method: {'; '.join(reasons)}. The envelope is one body of "
        "revolution with pointed ends and one symmetric mid wing without root twist and root dihedral, with a body "
        f"radius of at most {JUNCTION_RATIO_LIMIT:g} of the semi-span. Change the geometry, move the surface away "
        "from the body, or use the vortex lattice (solver_type='vlm'), which has a slender-body model."
    )


def _radius_ratio(surface, body: SlenderBody) -> float:
    """Return the largest body radius over the distance of the wing tip from the plane y = 0 [-]."""
    tip = abs(float(surface_reference_line(surface, np.ones(1))[1][0]))
    return 0.5 * max(float(np.max(body.width)), float(np.max(body.height))) / tip


def _section_coords(surface) -> list[np.ndarray]:
    """Return the unit-chord coordinates [-] of the sections. A section without a shape is a NACA 0012."""
    from ventorum.airfoil import airfoil

    return [np.asarray(airfoil("0012" if s.shape is None else s.shape).coords) for s in surface.sections]


def check_junction(aircraft) -> tuple[int, int] | None:
    """Find the wing-body junction of an aircraft and check its envelope.

    Parameters
    ----------
    aircraft : Aircraft
        Geometry with lifting surfaces and bodies.

    Returns
    -------
    tuple of int or None
        Indices of the lifting surface and of the body that form the
        junction, or None when no lifting surface touches a body.

    Raises
    ------
    InputError
        If a lifting surface touches or enters a body outside the envelope,
        or if the largest body radius is more than ``JUNCTION_RATIO_LIMIT``
        times the semi-span of the wing. The message names the two components
        and gives each reason. The error is also a ``ValidityError``.
    """
    pairs = _touching_pairs(aircraft)
    if not pairs:
        return None
    i, j = pairs[0]
    surface, body = aircraft.surfaces[i], aircraft.bodies[j]
    reasons = []
    if len(aircraft.surfaces) != 1:
        reasons.append(f"a junction needs exactly one lifting surface (the aircraft has {len(aircraft.surfaces)})")
    if len(aircraft.bodies) != 1:
        reasons.append(f"a junction needs exactly one body (the aircraft has {len(aircraft.bodies)})")
    reasons.extend(_geometry_reasons(surface, _section_coords(surface), body))
    ratio = _radius_ratio(surface, body)
    if ratio > JUNCTION_RATIO_LIMIT * (1.0 + 1e-9):
        reasons.append(
            f"the largest body radius must be at most {JUNCTION_RATIO_LIMIT:g} of the semi-span of the wing (it is "
            f"{ratio:.3g})"
        )
    if reasons:
        raise _refusal(surface, body, reasons)
    return i, j


def _geometric_steps(gap: float, step: float, growth: float) -> np.ndarray:
    """Return the steps [m] that fill *gap* [m] after a step of length *step* [m].

    The steps form a geometric sequence: the smallest count for which a
    ratio of at most *growth* [-] fills the gap.
    """
    count, total = 1, growth
    while total * step < gap * (1.0 - 1e-12):
        count += 1
        total += growth**count
    powers = np.arange(1, count + 1)
    lo, hi = 0.0, growth
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if step * float(np.sum(mid**powers)) < gap:
            lo = mid
        else:
            hi = mid
    steps = hi**powers
    return steps * (gap / float(np.sum(steps)))


def _graded_distances(distance: np.ndarray, keep: np.ndarray, first: float, growth: float) -> np.ndarray:
    """Return the ring distances [m] from one end of the root chord with a limited growth of the steps.

    The steps grow outward from the end step *first* of the chord stations by
    a ratio of at most *growth*. They end on the first given station from
    which the next given station is at most *growth* times the last step
    away. The given stations beyond it stay, and those before it are replaced
    by the graded rings. A station with the flag *keep* is never replaced:
    the graded steps go through it.

    Parameters
    ----------
    distance : numpy.ndarray
        Distances [m] of the given stations from the end of the root chord,
        increasing, shape (n,).
    keep : numpy.ndarray
        True for each station that must stay, shape (n,).
    first : float
        End step of the chord stations [m].
    growth : float
        Largest ratio of two neighbour steps [-], above 1.

    Returns
    -------
    numpy.ndarray
        Distances [m] of all rings, increasing. A given station nearer than
        *first* to the root chord is dropped.
    """
    far = np.asarray(distance, dtype=float) >= first * (1.0 - 1e-9)
    given, fixed = np.asarray(distance, dtype=float)[far], np.asarray(keep, dtype=bool)[far]
    out: list[float] = []
    here, step = 0.0, float(first)
    for i, target in enumerate(given):
        steps = _geometric_steps(float(target) - here, step, growth)
        last = i + 1 == len(given) or float(given[i + 1] - target) <= growth * steps[-1] * (1.0 + 1e-9)
        if not (last or fixed[i]):
            continue
        out.extend((here + np.cumsum(steps)[:-1]).tolist())
        out.append(float(target))
        if last:
            out.extend(float(v) for v in given[i + 1:])
            break
        here, step = float(target), float(steps[-1])
    return np.asarray(out, dtype=float)


def _exposed_stations(surface, eta_root: float, n_span: int, spacing: str | None,
                      body_panel: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the span fractions [-] of the strip edges and control points of the exposed half wing.

    The spacing rule acts on the exposed part: the stations are those of a
    wing with the sections of the exposed part. The rule keeps a planform
    kink and a control limit on a strip edge, as on a wing alone. The
    automatic rule changes to half-cosine when the root strip is narrower
    than ``JUNCTION_ROOT_STRIP_LIMIT`` times *body_panel*, the width [m] of
    the body panel beside it (see the module notes).
    """
    scale = 1.0 - eta_root
    order = sorted(surface.sections, key=lambda s: float(s.y_frac))
    fractions = np.array([float(s.y_frac) for s in order])
    inner = int(np.searchsorted(fractions, eta_root, side="right")) - 1
    exposed = surface.clone()
    root = order[inner].clone()
    root.chord = float(np.interp(eta_root, fractions, [float(s.chord) for s in order]))
    root.twist = float(np.interp(eta_root, fractions, [float(s.twist) for s in order]))
    x_le, _, z_le = (float(v[0]) for v in surface_reference_line(surface, np.array([eta_root])))
    root.x_le = None if root.x_le is None else x_le
    root.z_le = None if root.z_le is None else z_le
    root.y_frac = 0.0
    sections = [root]
    for section in order[inner + 1:]:
        section = section.clone()
        section.y_frac = (float(section.y_frac) - eta_root) / scale
        sections.append(section)
    exposed.sections = sections
    exposed.semi_span = float(surface.semi_span) * scale
    controls = []
    for control in surface.controls:
        control = control.clone()
        control.eta_start = max((float(control.eta_start) - eta_root) / scale, 0.0)
        control.eta_end = (float(control.eta_end) - eta_root) / scale
        if control.eta_end > 0.0:
            controls.append(control)
    exposed.controls = controls
    rule = surface.spacing if surface.spacing is not None else spacing
    edges, mids = _surface_eta(exposed, n_span, resolve_spacing(rule, surface, "vlm"))
    automatic = (rule or "auto").lower() == "auto"
    if automatic and float(edges[1]) * exposed.semi_span < JUNCTION_ROOT_STRIP_LIMIT * body_panel:
        edges, mids = _surface_eta(exposed, n_span, "half-cosine")
    edges = eta_root + scale * np.asarray(edges, dtype=float)
    edges[0], edges[-1] = eta_root, 1.0
    return edges, eta_root + scale * np.asarray(mids, dtype=float)


def _closed_volume(points: np.ndarray, centre: np.ndarray) -> float:
    """Return the volume [m^3] inside panels with the corners *points* [m], shape (Np, 4, 3), about *centre* [m].

    Each panel gives two tetrahedra. The panels can be open on a plane that
    holds *centre*: that plane adds no volume.
    """
    p = points - centre
    triple = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]) + np.cross(p[:, 2], p[:, 3]))
    return float(np.sum(triple)) / 6.0


def _root_nodes(wing: PanelMesh) -> tuple[np.ndarray, np.ndarray]:
    """Return the upper and lower root node indices of a half wing, from the leading to the trailing edge."""
    out = []
    for side, corner in ((1, 1), (-1, 3)):
        row = np.flatnonzero((wing.strip == 0) & (wing.side == side))
        row = row[np.argsort(wing.chord_index[row])]
        out.append(np.append(wing.panels[row, 0], wing.panels[row[-1], corner]))
    return out[0], out[1]


def _build_wing_body(
    surface,
    section_coords,
    body: SlenderBody,
    n_chord: int,
    n_span: int | None,
    chord_spacing: str,
    spacing: str | None,
    n_rings: int,
    n_circ: int,
    body_spacing: str,
    growth: float,
) -> tuple[PanelMesh, dict]:
    """Build the right half of the wing-body mesh and its construction data.

    Parameters are those of :func:`mesh_wing_body`.

    Returns
    -------
    tuple
        Half mesh, and a dict with ``eta_e`` and ``eta_mid`` (span fractions
        of the strip edges and control points of the exposed wing [-]),
        ``n_wing`` (panels of the half wing [-]), ``stations`` (local ring
        stations of the body [m]), ``root_strip_ratio`` (width of the root
        strip over the width of the body panel beside it [-]) and
        ``body_volume`` (volume [m^3] of the full body mesh with the root
        section closed by flat panels between its upper and lower nodes).
    """
    n_chord, n_circ = int(n_chord), int(n_circ)
    if n_chord < 2:
        raise InputError(f"A wing-body mesh needs n_chord of at least 2, got {n_chord}.")
    if n_circ < 4 or n_circ % 4:
        raise InputError(
            f"A wing-body mesh needs a body panel count around the body that is a multiple of 4, got {n_circ} "
            "(panel_body_n_circ): the body needs a node line at the side of the body and at its top and bottom."
        )
    if not (math.isfinite(growth) and growth > 1.0):
        raise ValueError(f"growth must be above 1, got {growth}.")
    _check_no_node_displacements(surface)
    validate_body(body)
    reasons = _geometry_reasons(surface, section_coords, body)
    if reasons:
        raise _refusal(surface, body, reasons)

    # The exposed half wing, with its root section moved onto the body surface.
    try:
        curve = _junction_curve(surface, section_coords, body, _target_x(n_chord, chord_spacing))
    except _RootOutside as exc:
        # The chord stations of the mesh are not those of the envelope check.
        raise _refusal(surface, body, [exc.reason()]) from None
    count = (int(surface.n_panels) if surface.n_panels is not None else 20) if n_span is None else int(n_span)
    # Widest body panel beside the root chord: the root section is nearly at the side of the body.
    body_panel = 2.0 * math.pi * curve.eta_root * float(surface.semi_span) / n_circ
    eta_e, eta_mid = _exposed_stations(surface, curve.eta_root, count, spacing, body_panel)
    wing = mesh_lifting_surface(
        surface, section_coords, n_chord=n_chord, chord_spacing=chord_spacing, tip="flat", half=True,
        n_span=count, spacing=spacing, _stations=(eta_e, eta_mid),
    )
    nodes = np.array(wing.nodes, dtype=float, copy=True)
    root_up, root_lo = _root_nodes(wing)
    nodes[root_up] = curve.upper
    nodes[root_lo] = curve.lower

    # Ring stations: the body stations outside the root chord, graded from its ends.
    origin = float(body.position[0])
    stations, n_nose, n_tail = _ring_stations(body, int(n_rings), n_circ, body_spacing)
    x_up, x_lo = curve.upper[:, 0] - origin, curve.lower[:, 0] - origin
    x_le, x_te = float(x_up[0]), float(x_up[-1])
    step_le = min(float(x_up[1]), float(x_lo[1])) - x_le
    step_te = x_te - max(float(x_up[-2]), float(x_lo[-2]))
    if not (stations[n_nose] <= x_le - step_le and stations[-1 - n_tail] >= x_te + step_te):
        raise _refusal(surface, body, [
            f"the root chord must lie between the first and the last body station of the ring spacing "
            f"(local x from {stations[n_nose]:g} m to {stations[-1 - n_tail]:g} m with {int(n_rings)} body rings); "
            f"it runs from {x_le:g} m to {x_te:g} m"
        ])
    # The closure rings stay, and so do the corners of a body with straight lines between its stations.
    keep = np.isin(stations, body.x) if body.profile == "linear" else np.zeros(stations.size, dtype=bool)
    keep[:n_nose] = True
    keep[stations.size - n_tail:] = True
    fore, aft = stations < x_le, stations > x_te
    ahead = x_le - _graded_distances((x_le - stations[fore])[::-1], keep[fore][::-1], step_le, growth)[::-1]
    behind = x_te + _graded_distances(stations[aft] - x_te, keep[aft], step_te, growth)

    # Each ring is a lower and an upper arc from the side of the body (the
    # junction node inside the root chord) to the bottom and to the top.
    m = n_circ // 4
    z_axis = _axis_height(body)
    parts = [nodes]
    n_nodes = len(nodes)
    station_parts = [np.asarray(wing.node_station, dtype=np.int64)]
    lower_arcs, upper_arcs = [], []
    fraction = np.arange(1, m + 1) / m

    def add(points, ring: int) -> np.ndarray:
        """Append nodes [m] of one ring and return their indices."""
        nonlocal n_nodes
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        parts.append(points)
        station_parts.append(np.full(len(points), ring, dtype=np.int64))
        n_nodes += len(points)
        return np.arange(n_nodes - len(points), n_nodes)

    def arc(x: float, start: float, sign: float) -> np.ndarray:
        """Return the nodes [m] of a quarter arc from the angle *start* [rad] to the plane y = 0."""
        radius = float(_section_axes(body, np.array([x]))[0][0])
        angle = start + (0.5 * math.pi - start) * fraction
        y, z = radius * np.cos(angle), radius * np.sin(angle)
        y[-1], z[-1] = 0.0, radius
        return np.column_stack([np.full(m, origin + x), y, z_axis + sign * z])

    def close_ring(ring: int, x_low: float, x_high: float, low: int, high: int) -> None:
        """Add the two arcs of one ring that start at the nodes *low* and *high*."""
        for arcs, x, start, sign in ((lower_arcs, x_low, low, -1.0), (upper_arcs, x_high, high, 1.0)):
            point = nodes[start] if start < len(nodes) else None
            angle = 0.0 if point is None else math.atan2(sign * (point[2] - z_axis), point[1])
            arcs.append(np.concatenate([[start], add(arc(x, angle, sign), ring)]))

    def full_ring(ring: int, x: float) -> None:
        """Add one ring outside the root chord with a node at the side of the body."""
        radius = float(_section_axes(body, np.array([x]))[0][0])
        side = int(add([origin + x, radius, z_axis], ring)[0])
        close_ring(ring, x, x, side, side)

    rings = [*ahead, *(0.5 * (x_up + x_lo)), *behind]
    for ring, x in enumerate(ahead):
        full_ring(ring, float(x))
    for k in range(n_chord + 1):
        close_ring(len(ahead) + k, float(x_lo[k]), float(x_up[k]), int(root_lo[k]), int(root_up[k]))
    first_behind = len(ahead) + n_chord + 1
    for k, x in enumerate(behind):
        full_ring(first_behind + k, float(x))

    lower, upper = np.stack(lower_arcs), np.stack(upper_arcs)
    # Corner order of mesh_body: outward normals, from the bottom to the top.
    low = np.stack([lower[:-1, 1:], lower[:-1, :-1], lower[1:, :-1], lower[1:, 1:]], axis=-1)[:, ::-1]
    top = np.stack([upper[:-1, :-1], upper[:-1, 1:], upper[1:, 1:], upper[1:, :-1]], axis=-1)
    skin = np.concatenate([low, top], axis=1).reshape(-1, 4)
    disks = []
    centres = []
    for ring, flip in ((0, True), (len(rings) - 1, False)):
        centre = int(add([origin + rings[ring], 0.0, z_axis], ring)[0])
        rim = np.concatenate([lower[ring, ::-1], upper[ring, 1:]])
        p, q = (rim[1:], rim[:-1]) if flip else (rim[:-1], rim[1:])
        disks.append(np.column_stack([np.full(len(p), centre), p, q, q]))
        centres.append(centre)
    body_panels = np.concatenate([skin, *disks])

    # The jump line: the side nodes behind the trailing edge, then the centre of the tail disk.
    line = np.concatenate([upper[first_behind - 1:, 0], centres[1:]])
    n_wing, n_skin, n_body = len(wing.panels), len(skin), len(body_panels)
    mesh = PanelMesh(
        nodes=np.vstack(parts),
        panels=np.concatenate([np.asarray(wing.panels, dtype=np.int64), body_panels]),
        component=np.concatenate([np.zeros(n_wing, dtype=np.int64), np.ones(n_body, dtype=np.int64)]),
        kind=np.concatenate([np.asarray(wing.kind), np.full(n_skin, "body"), np.full(n_body - n_skin, "base")]),
        wake_edges=np.array(wing.wake_edges, dtype=np.int64, copy=True),
        half=True,
        tip="flat",
        strip=np.concatenate([wing.strip, np.full(n_body, -1, dtype=np.int64)]),
        chord_index=np.concatenate([wing.chord_index, np.full(n_body, -1, dtype=np.int64)]),
        side=np.concatenate([wing.side, np.zeros(n_body, dtype=np.int64)]),
        node_station=np.concatenate(station_parts),
        wake_cp_frac=wing.wake_cp_frac,
        cut_edges=np.column_stack([line[:-1], line[1:]]).astype(np.int64),
    )
    # The right half of the body with a cover of the root section (outward, towards the tip).
    cover = np.column_stack([root_up[:-1], root_up[1:], root_lo[1:], root_lo[:-1]])
    middle = np.array([origin + 0.5 * float(body.x[0] + body.x[-1]), 0.0, z_axis])
    return mesh, {
        "eta_e": eta_e, "eta_mid": eta_mid, "n_wing": n_wing, "stations": np.asarray(rings, dtype=float),
        "root_strip_ratio": float(eta_e[1] - eta_e[0]) * float(surface.semi_span) / body_panel,
        "body_volume": 2.0 * _closed_volume(mesh.nodes[np.concatenate([body_panels, cover])], middle),
    }


def _half_panel_count(surface, body: SlenderBody, n_chord: int, n_span: int, n_rings: int = BODY_N_RINGS,
                      n_circ: int = BODY_N_CIRC) -> int:
    """Return the number of panels [-] of the half mesh of an analysis.

    The rings at the root chord depend on the wing and on the body, so the
    function builds the mesh. It does not solve it. The defaults of the axial
    intervals *n_rings* [-] and of the panels around the body *n_circ* [-]
    are the default body counts.
    """
    half, _ = _build_wing_body(
        surface, _section_coords(surface), body, n_chord, n_span, "cosine", None, n_rings, n_circ, "cosine",
        JUNCTION_RING_GROWTH,
    )
    return int(len(half.panels))


def _junction_data(surface, body: SlenderBody, data: dict) -> dict:
    """Return the data of a junction for the mesh statistics of a result.

    Parameters
    ----------
    surface : LiftingSurface
        Wing of the junction.
    body : SlenderBody
        Body of the junction.
    data : dict
        Construction data of :func:`_build_wing_body`.

    Returns
    -------
    dict
        ``surface`` and ``body`` (names), ``radius_ratio`` (largest body
        radius over the semi-span [-]), ``fineness`` (length over the largest
        diameter of the body [-]), ``sweep_deg`` (smallest and largest sweep
        of the leading edge of the exposed wing [deg]) and
        ``root_strip_ratio`` (width of the root strip over the width of the
        body panel beside it [-]).
    """
    root = float(data["eta_e"][0])
    eta = np.array([root, *sorted(float(s.y_frac) for s in surface.sections if float(s.y_frac) > root)])
    x_le, y, z = surface_reference_line(surface, eta)
    sweep = np.degrees(np.arctan2(np.diff(x_le), np.hypot(np.diff(y), np.diff(z))))
    return {
        "surface": surface.name,
        "body": body.name,
        "radius_ratio": _radius_ratio(surface, body),
        "fineness": float(body.fineness()),
        "sweep_deg": (float(np.min(sweep)), float(np.max(sweep))),
        "root_strip_ratio": float(data["root_strip_ratio"]),
    }


def _junction_wake_load(wake, result, S_ref: float, half: bool, wake_dir: np.ndarray | None = None) -> dict:
    """Return the load on the rigid wake of a wing on a body, from the normal force in the Trefftz plane.

    The vortex lines of the wake are parallel, so the wake has no force along
    them. In free air they are along x, and the cross flow of a body that
    closes behind the wing loads them along z. With
    ``CZ_far = 2 cos(e) sum(Gamma dy) / (V S)``, where e is the angle from the
    wake to the free stream (alpha in free air), the momentum theorem gives the
    drag of the surface pressures,
    ``CD = CDi cos(e) - (CZ_far - CZ_surface) sin(e)`` (see the sections Load on
    the rigid wake and Level ground below a wing on a body of
    docs/theory/panel3d.md). Above a ground plane that is parallel to the free
    stream the wake runs along the free stream and has no drag.

    Parameters
    ----------
    wake : PanelWake
        Wake of the solved mesh.
    result : PanelResult
        Result of one condition in symmetric flow.
    S_ref : float
        Reference area [m^2].
    half : bool
        True when the solved mesh is the right half.
    wake_dir : numpy.ndarray or None, optional
        Wake direction [-] in ground effect. None is the body x axis (free
        air).

    Returns
    -------
    dict
        ``CZ_surface`` and ``CZ_wake`` (force coefficients of the surfaces and
        of the wake normal to the wake direction [-]) and ``CD_wake``, the part
        of the Trefftz drag [-] that the surface pressures do not have:
        ``CD_wake = (CZ_far - CZ_surface) sin(e) + CDi (1 - cos(e))``. In
        ground effect ``CZ_wake`` is None, because the images also load the
        wake and the strengths of the strips do not give this force, and
        ``wake_angle_deg`` has the angle e [deg].
    """
    angle, speed = float(result.condition.alpha), float(result.condition.V_inf)
    if wake_dir is not None:
        angle -= math.atan2(float(wake_dir[2]), float(wake_dir[0]))
        # The height of a condition gives a wake along the free stream: no drag to round-off.
        angle = 0.0 if abs(angle) < 1e-12 else angle
    # Each strip runs towards +y on both half wings. A folded tip runs back.
    width = wake.p_right[:, 1] - wake.p_left[:, 1]
    # Positive lift has a negative wake strength in the sign of the solver.
    strength = -float(np.sum(np.asarray(result.mu_w) * width)) * (2.0 if half else 1.0)
    far = 2.0 * math.cos(angle) * strength / (speed * S_ref)
    near = float(result.CL) * math.cos(angle) + float(result.CD_pressure) * math.sin(angle)
    load = {
        "CZ_surface": near,
        "CZ_wake": far - near,
        "CD_wake": (far - near) * math.sin(angle) + float(result.CDi_trefftz) * (1.0 - math.cos(angle)),
    }
    return load if wake_dir is None else load | {"CZ_wake": None, "wake_angle_deg": math.degrees(angle)}


def _mirror_wing_body(half: PanelMesh) -> PanelMesh:
    """Return the full wing-body mesh of a half mesh, with the ring number of each body node on both sides."""
    full = reconstruct_full_mesh(half)
    wing_nodes = np.zeros(len(full.nodes), dtype=bool)
    wing_nodes[np.unique(full.panels[full.component == 0])] = True
    mirrored = np.asarray(half.nodes)[:, 1] != 0.0
    ring = np.concatenate([half.node_station, half.node_station[mirrored]])
    full.node_station = np.where(wing_nodes, full.node_station, ring)
    return full


def mesh_wing_body(
    surface,
    section_coords,
    body: SlenderBody,
    n_chord: int = 40,
    n_span: int | None = None,
    *,
    chord_spacing: str = "cosine",
    spacing: str | None = None,
    n_rings: int = BODY_N_RINGS,
    n_circ: int = BODY_N_CIRC,
    body_spacing: str = "cosine",
    half: bool = False,
    growth: float = JUNCTION_RING_GROWTH,
) -> PanelMesh:
    """Build one closed mesh of a mid wing and a body of revolution.

    The wing root section lies on the body surface and its nodes are body
    nodes (see the module notes). The lifting surface has component 0 and the
    body component 1. The wing panels come first. A full mesh is the half
    mesh followed by its mirror image.

    Parameters
    ----------
    surface : LiftingSurface
        Symmetric wing that passes through the body, defined from the plane
        y = 0 to the tip [m, rad]. Only its exposed part gets panels.
    section_coords : numpy.ndarray or list of numpy.ndarray
        Unit-chord Selig coordinates of all sections or of each section, as
        for :func:`ventorum.panel3d.mesh.mesh_lifting_surface` [-].
    body : SlenderBody
        Body of revolution with pointed ends [m].
    n_chord : int
        Chordwise panels per surface (upper and lower) [-], at least 2.
    n_span : int or None
        Spanwise panels of each exposed half wing [-]. None uses the value of
        the surface when set, else 20.
    chord_spacing : str
        "cosine" (default) or "uniform" in x.
    spacing : str or None
        Spanwise spacing rule of the exposed half wing. None uses the
        spacing of the surface when set, else the automatic rule with the
        limit on the width of the root strip (see the module notes).
    n_rings : int
        Axial base intervals of the body [-], as in
        :func:`ventorum.panel3d.body_mesh.mesh_body`. The rings at the root
        chord stations and the graded rings come in addition.
    n_circ : int
        Panels around the body [-], a multiple of 4.
    body_spacing : str
        Axial distribution of the body stations, "cosine" (default) or
        "uniform".
    half : bool
        True keeps the right half, open on the plane y = 0.
    growth : float
        Largest ratio of two neighbour ring steps next to the root chord
        [-], above 1.

    Returns
    -------
    PanelMesh
        Closed mesh with outward panels, the wake edges of the wing and the
        jump lines ``cut_edges`` of the body.

    Raises
    ------
    InputError
        If the geometry is outside the envelope of :func:`check_junction`, or
        for a panel count that the junction cannot use.
    ValueError
        For another bad count, spacing or ratio.
    """
    mesh, _ = _build_wing_body(
        surface, section_coords, body, n_chord, n_span, chord_spacing, spacing, n_rings, n_circ, body_spacing,
        float(growth),
    )
    return mesh if half else _mirror_wing_body(mesh)
