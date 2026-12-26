# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Local speed of a wing strip for its profile drag.

The profile drag of a strip is ``1/2 rho |W|^2 c ds Cd`` along the onset
direction [N]. ``c`` is the chord [m], ``ds`` the width [m] and ``Cd`` the
profile drag coefficient of the section polar at the section angle of the
strip. ``W`` [m/s] is the local velocity at the section: the onset (free
stream, body rates and body wash) plus the induced velocity of the vortices
and their ground images. The speed is that of the whole velocity, also with
its part along the bound vortex. On a swept or yawed wing, the skin friction
of a boundary layer acts with the whole speed of the flow. The speed in the
section plane, which sets the lift (:mod:`ventorum.aero.section_speed`), does
not set the drag.

The section point is that of the section relation of a lifting line
(:func:`ventorum.solvers.core._llt_strip_data`):

* A lifting line has its own section points. Its ``W`` is that of its
  section relation.
* A vortex lattice has no section relation. Its strips make a lifting line:
  one horseshoe per strip with the circulation of the strip, the bound vortex
  on the quarter chord, the legs to the trailing edge and into the wake, and
  the section point at three quarters of the chord. The two-dimensional
  velocity of the section's own vortex is removed there (J. Weissinger, NACA
  TM 1120, 1947; O. Cayon, M. Gaunaa and R. Schmehl, Energies 16, 3061, 2023,
  eq. 3). This is the default section point of the lifting lines, so a
  lifting line and a vortex lattice of one wing give about the same speed.

The velocity at the force points of a vortex lattice is not used. Where the
bound vortices of two strips meet at an angle (sweep, dihedral, a winglet),
that velocity grows without limit when the strips become narrow. At a kink
with very different strip widths, or in sideslip, the speed of a strip at a
section point can still depend on the mesh (see the theory manual).

A polar of a ground height holds the velocity of the two-dimensional image of
its section. ``W`` leaves it out (:func:`ventorum.aero.section_speed.image_velocity`),
as the nonlinear lifting line does, so the two-dimensional ground effect acts
once.

The induced velocity is that of the incompressible vortex system. In
compressible flow, its effect on the speed is below one percent.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ventorum.aero.system import (
    build_sources,
    freestream_direction,
    is_symmetric_condition,
    make_unknown_map,
    panel_targets,
)
from ventorum.aero.vortex import _induced_velocity_batch, induced_velocity
from ventorum.geometry.lattice import VortexLattice, _strip_frame


def section_lattice(lattice: VortexLattice) -> VortexLattice:
    """Return the lifting line that gives the section velocity of the profile drag.

    A lifting-line lattice is returned as it is. A vortex lattice gives a
    lifting line with one panel per strip: the bound vortex on the quarter
    chord of the strip [m], the legs to the trailing-edge corners [m] and the
    section point at three quarters of the chord on the surface of the legs.
    """
    if lattice.collocation == "llt":
        return lattice
    a = lattice.le_left + 0.25 * (lattice.te_left - lattice.le_left)
    b = lattice.le_right + 0.25 * (lattice.te_right - lattice.le_right)
    f = lattice.cp_frac[:, None]
    cp = a + f * (b - a)
    # The chord axis points to the trailing edge of the strip, so the section
    # point lies on the plane of the legs also on a mean-line lattice.
    axis = lattice.te_left + f * (lattice.te_right - lattice.te_left) - cp
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    # The strip normal of a lifting line, with the sweep of the bound vortex.
    # A vortex lattice can hold the normal without it for its section values
    # (a planar surface), and that normal has a step at zero dihedral.
    _, normal = _strip_frame(lattice.chord_dir, lattice.dl)
    n_strips = lattice.n_strips
    return replace(
        lattice, collocation="llt", n_chord=1, a=a, b=b, a_te=lattice.te_left, b_te=lattice.te_right, cp=cp,
        normal=normal, normal_bc=normal, panel_strip=np.arange(n_strips), panel_mirror=lattice.strip_mirror,
        panel_length=lattice.chord, chord_dir=axis, a_kink=None, b_kink=None, leg_next=None,
        normal_bc_clean=None, camber_frames=None, has_camber_offset=False, geometric_camber=None,
        control_edge_step=None, fixed_control_points=False, kernel_cache=None,
        geom_cache={"llt_section_point": "weissinger"},
    )


def section_points(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return the section points [m], the onset points [m] and the self term [1/m] of a lifting line.

    The points are those of :func:`ventorum.solvers.core._llt_strip_data`
    (one per panel) and of :func:`ventorum.solvers.core.llt_onset`. The self
    term times the circulation [m^2/s] removes the two-dimensional velocity of
    the section's own bound vortex at the section point. It is None when no
    strip has it.
    """
    from ventorum.core.trust import _llt_weissinger_mask

    strip = lattice.panel_strip
    chord = lattice.chord[strip, None]
    aft = lattice.cp + 0.5 * chord * lattice.chord_dir[strip]
    on = _llt_weissinger_mask(lattice)[strip]
    if not np.any(on):
        return lattice.cp, aft, None
    points = lattice.cp + 0.5 * chord * lattice.chord_dir[strip] * on[:, None]
    return points, aft, lattice.normal[strip] / (np.pi * chord) * on[:, None]


def ground_images(lattice: VortexLattice, ground_normal: np.ndarray, xp) -> np.ndarray | None:
    """Return the image velocity of the ground polars at the section points per unit circulation [1/m], or None.

    Parameters
    ----------
    lattice : VortexLattice
        The lifting line of the section points (:func:`section_lattice`). Its
        airfoils give the ground heights.
    ground_normal : (3,) array
        Unit normal of the ground [-].
    xp : module
        numpy (the only use on the CPU).

    Returns
    -------
    numpy.ndarray or None
        Shape (n_panels, 3). A strip without a polar of a ground height has
        zero. None without such a polar.
    """
    from ventorum.aero.section_speed import image_velocity, polar_ground_heights
    from ventorum.core.trust import _llt_weissinger_mask

    strip = lattice.panel_strip
    heights = polar_ground_heights([lattice.airfoils[s] for s in strip])
    if heights is None:
        return None
    on = np.isfinite(heights)
    s, chord = strip[on], lattice.chord[strip[on]]
    out = np.zeros((strip.size, 3))
    out[on] = image_velocity(lattice.chord_dir[s], lattice.normal[s], ground_normal,
                             0.5 * chord * _llt_weissinger_mask(lattice)[s], heights[on] * chord, xp)
    return out


def drag_speed(
    lattice: VortexLattice,
    strip_gamma: np.ndarray,
    conditions: list,
    grounds: list,
    wake_dirs: np.ndarray,
    ref_point: np.ndarray,
    onset_free: np.ndarray,
    models: list | None = None,
    cases: np.ndarray | None = None,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Return the speed ``|W|`` [m/s] of the profile drag of each strip of K cases, shape (K, n_strips).

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the loads, with the airfoils of the loads.
    strip_gamma : (K, n_strips) array
        Circulation of each strip [m^2/s].
    conditions : list of FlightCondition
        Flight condition of each case (K items).
    grounds : list of GroundPlane or None
        Ground plane of each case (K items).
    wake_dirs : (K, 3) array
        Unit wake direction of each case [-].
    ref_point : (3,) array
        Centre of the body rates [m].
    onset_free : (K, 3) array
        Free-stream velocity of each case [m/s].
    models : list or None, optional
        Body model of each case when a body washes the strips.
    cases : (K,) array of bool or None, optional
        The cases to evaluate. The other rows are zero. None means all.
    extra : (K, n_strips, 3) array or None, optional
        More induced velocity at the section points [m/s] (a curved wake).

    Returns
    -------
    numpy.ndarray
        ``|W|`` [m/s].
    """
    from ventorum.aero.system import has_rates, rotation_velocity

    K, n_s = strip_gamma.shape
    out = np.zeros((K, n_s))
    wanted = range(K) if cases is None else np.flatnonzero(cases)
    if len(wanted) == 0:
        return out
    line = section_lattice(lattice)
    points, aft, own = section_points(line)
    strips = line.panel_strip
    images = {}
    # A symmetric state is evaluated on the right half, so its two halves have the same bits.
    fold = {k: extra is None and _symmetric_state(lattice, strip_gamma[k], conditions[k], grounds[k]) for k in wanted}
    together = _free_air_velocities(line, points, strip_gamma, wake_dirs, grounds, fold)
    for k in wanted:
        condition, ground = conditions[k], grounds[k]
        unknowns = make_unknown_map(line, fold[k])
        up = unknowns.unknown_panels
        g = strip_gamma[k][strips]
        v = together.get(k)
        if v is None:
            targets = panel_targets(line, up, section_rows=False)
            v = induced_velocity(points[up], build_sources(line, wake_dirs[k], unknowns, ground), g[up], targets)
        if own is not None:
            v = v + own[up] * g[up, None]
        if ground is not None:
            key = ground.normal.tobytes()
            if key not in images:
                images[key] = ground_images(line, ground.normal, np)
            if images[key] is not None:
                v = v - images[key][up] * g[up, None]
        onset = onset_free[k][None, :]
        if has_rates(condition):
            onset = onset + rotation_velocity(condition, aft[up], ref_point)
        if models is not None:
            onset = onset + models[k].wash(aft[up], strips[up], condition, ref_point)
        if extra is not None:
            v = v + extra[k]
        out[k, strips] = np.linalg.norm(onset + v, axis=-1)[unknowns.panel_column]
    return out


def _free_air_velocities(
    line: VortexLattice, points: np.ndarray, strip_gamma: np.ndarray, wake_dirs: np.ndarray, grounds: list,
    fold: dict,
) -> dict:
    """Return the induced velocity [m/s] of the free-air cases that one batched kernel call can evaluate.

    Such cases differ only in the wake direction and the circulation. The
    result maps a case to the velocity (n, 3) at the unknown points of its
    fold. It is empty when the kernel backend has no batched call; the caller
    then evaluates each case (the same bits).
    """
    out: dict = {}
    for symmetric in (False, True):
        group = [k for k, value in fold.items() if value is symmetric and grounds[k] is None]
        if len(group) < 2:
            continue
        unknowns = make_unknown_map(line, symmetric)
        up = unknowns.unknown_panels
        velocity = _induced_velocity_batch(
            points[up], build_sources(line, wake_dirs[group[0]], unknowns, None),
            strip_gamma[group][:, line.panel_strip[up]], np.asarray(wake_dirs, dtype=float)[group],
            panel_targets(line, up, section_rows=False))
        if velocity is not None:
            out.update(zip(group, velocity))
    return out


def result_speed(result) -> np.ndarray:
    """Return ``|W|`` [m/s] of each strip of a solved lattice case, the speed of its profile drag (:func:`drag_speed`).

    Parameters
    ----------
    result : SolverResult
        A solve of one lattice (``details`` with the lattice, the panel
        circulation, the wake direction, the ground plane and the reference
        point). A relaxed wake is not counted.

    Returns
    -------
    numpy.ndarray
        The speed of each strip, shape (n_strips,) [m/s].
    """
    lattice, condition = result.details["lattice"], result.condition
    wake_dir = np.asarray(result.details["wake_dir"], dtype=float)
    gamma = np.asarray(result.details["gamma"], dtype=float).reshape(lattice.n_strips, lattice.n_chord).sum(axis=1)
    onset = float(condition.V_inf) * freestream_direction(condition.alpha, condition.beta)
    ground = result.details["ground"]
    # The wash of bodies on the strips, as in the loads.
    models = None
    body = lattice.geom_cache.get("body_model")
    if body is not None:
        body = body.for_lattice(lattice)
        if body.tail.any():
            models = [body.for_ground(ground)]
    return drag_speed(lattice, gamma[None], [condition], [ground], wake_dir[None], result.details["ref_point"],
                      onset[None], models=models)[0]


def speed_ratio(result) -> np.ndarray:
    """Return ``|W|`` / ``|U|`` [-] of each strip of a solved lattice case, with ``W`` of :func:`result_speed`.

    ``U`` [m/s] is the onset at the strip quarter-chord point. A time march
    applies this ratio of its steady state to the onset speed of each step.

    Parameters
    ----------
    result : SolverResult
        As for :func:`result_speed`.

    Returns
    -------
    numpy.ndarray
        The ratio of each strip, shape (n_strips,) [-].
    """
    from ventorum.aero.system import has_rates, rotation_velocity

    lattice, condition = result.details["lattice"], result.condition
    local = np.tile(float(condition.V_inf) * freestream_direction(condition.alpha, condition.beta),
                    (lattice.n_strips, 1))
    if has_rates(condition):
        local = local + rotation_velocity(condition, lattice.qc_mid, result.details["ref_point"])
    return result_speed(result) / np.linalg.norm(local, axis=1)


def _symmetric_state(lattice: VortexLattice, gamma: np.ndarray, condition, ground) -> bool:
    """Return True when the flow and the strip circulation [m^2/s] are symmetric about the x-z plane."""
    if not (lattice.can_fold_symmetry() and is_symmetric_condition(condition, ground)):
        return False
    left = np.flatnonzero(~lattice.strip_is_right)
    scale = max(float(np.max(np.abs(gamma))), 1e-300)
    return left.size > 0 and bool(np.all(np.abs(gamma[left] - gamma[lattice.strip_mirror[left]]) <= 1e-12 * scale))
