# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Hinge moments of the control surfaces of a solved case.

Two models, the same as the two control modes of the lattice
(:mod:`ventorum.geometry.controls`):

* Chordwise mode (vortex lattice with ``n_chord >= 2``): the hinge moment is
  the moment about the hinge line of the Kutta-Joukowski forces on the bound
  vortices of the flap panels, ``F = rho * Gamma * (U + v) x l``, with
  the local onset ``U`` and the induced velocity ``v`` [m/s].
* Section mode (lifting lines, vortex lattice with ``n_chord = 1``): each
  strip gets the thin-airfoil section hinge moment of the section normal to
  the wing span
  ``Ch = (cos L Ch_alpha (alpha_fp + tau delta)
  + cos^2 L (Ch_delta - tau Ch_alpha) delta) / beta``
  (:func:`ventorum.geometry.controls.hinge_moment_derivatives`), on the
  dynamic pressure of the onset in the section plane, with
  ``alpha_fp`` the flat-plate angle of attack [rad] ahead of the hinge,
  ``tau`` the flap effectiveness, ``L`` the sweep of the hinge line and
  ``beta = sqrt(1 - M^2)`` the Prandtl-Glauert factor. The part that follows
  the lift has one cosine, as the lift of the section angle; the part of the
  flap at zero lift has two (:mod:`ventorum.aero.section_couple`). On a strip
  without sweep and without flow along its span, it is
  ``Ch_alpha alpha_fp + Ch_delta delta`` on the onset speed.

The hinge moment of a copy of a control is positive when it tends to
increase the local deflection of that copy: a right-hand moment about the
hinge axis of the lattice (trailing edge down on a horizontal surface, on
both halves). The coefficient is ``Ch = H / (q S_f c_f)``, with ``S_f`` the
flap area aft of the hinge and ``c_f`` the mean flap chord weighted by
the flap area, ``sum(c_f,i^2 w_i) / sum(c_f,i w_i)``. Thus ``Ch`` is the
``c_f^2 w``-weighted mean of the strip values, and a two-dimensional
section gives the section coefficient.

References
----------
* J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
  University Press, 2001: the Kutta-Joukowski force on the bound vortex of
  a lattice panel and the source and doublet field of a slender body.
* J. N. Newman, Marine Hydrodynamics, 40th anniversary ed., MIT Press,
  2018, sections 4.14 and 4.15: the dipole strength of a body section.
* H. Glauert, The Elements of Aerofoil and Airscrew Theory, Cambridge
  University Press, 1926, chapter VII: thin aerofoil theory.
* H. Glauert, "Theoretical relationships for an aerofoil with hinged
  flap", Aeronautical Research Committee, R&M 1095, 1927: the lift, moment
  and hinge moment of a hinged flap, and the sign of the hinge moment.
* B. Etkin and L. D. Reid, Dynamics of Flight: Stability and Control,
  3rd ed., Wiley, 1996: the hinge-moment coefficient referred to the area
  and chord of the control aft of the hinge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ventorum.aero.loads import _near_field_velocity, _strip_onset, prandtl_glauert_beta
from ventorum.aero.section_couple import couple_geometry
from ventorum.aero.section_speed import ground_polar_points, line_without_image, section_speed_ratio
from ventorum.aero.system import (
    UnknownMap,
    build_sources,
    freestream_direction,
    has_rates,
    panel_targets,
    rotation_velocity,
)
from ventorum.aero.vortex import induced_velocity
from ventorum.core.datatypes import SolverResult
from ventorum.core.trust import _llt_weissinger_mask
from ventorum.geometry.controls import flap_effectiveness, hinge_moment_derivatives
from ventorum.geometry.lattice import VortexLattice, _joined_camber_offset
from ventorum.utils.vec import cross3

__all__ = ["HingeMoment", "hinge_moments"]


@dataclass
class HingeMoment:
    """Hinge moment of one copy of one control surface.

    Attributes
    ----------
    surface : str
        Name of the lifting surface.
    control : str
        Name of the control surface.
    side : str
        ``"right"`` or ``"left"`` for the two halves of a symmetric
        surface, ``"single"`` for a surface without a mirror half.
    mode : str
        ``"chordwise"`` (panel loads aft of the hinge) or ``"section"``
        (thin-airfoil section theory).
    deflection : float
        Local deflection of this copy [rad]: the deflection of the control,
        with the opposite sign on the left half of an antisymmetric control.
    hinge_x_c : float
        Hinge position used [-]: the effective hinge of the chordwise mode,
        the given hinge of the section mode.
    H : float
        Hinge moment [N m], positive when it tends to increase the local
        deflection.
    Ch : float
        Hinge-moment coefficient ``H / (q S_f c_f)`` [-].
    S_f : float
        Flap area aft of the hinge [m^2].
    c_f : float
        Mean flap chord aft of the hinge, weighted by the flap area [m].
    n_strips : int
        Number of strips of this copy.
    """

    surface: str
    control: str
    side: str
    mode: str
    deflection: float
    hinge_x_c: float
    H: float
    Ch: float
    S_f: float
    c_f: float
    n_strips: int

    def to_dict(self) -> dict[str, Any]:
        """Return the values as a dictionary of plain Python types."""
        return {
            "surface": self.surface, "control": self.control, "side": self.side, "mode": self.mode,
            "deflection_rad": float(self.deflection), "hinge_x_c": float(self.hinge_x_c),
            "H_Nm": float(self.H), "Ch": float(self.Ch), "S_f_m2": float(self.S_f),
            "c_f_m": float(self.c_f), "n_strips": int(self.n_strips),
        }


def _copies(lattice: VortexLattice, info: dict[str, Any],
            coverage: dict[int, float] | None = None) -> list[tuple[str, np.ndarray]]:
    """Return ``(side, strips)`` for each copy of the control *info* on the lattice."""
    s_idx = info.get("surface_index")
    if s_idx is not None:
        surf = next((s for s in lattice.surfaces if s.index == s_idx), None)
    else:
        surf = next((s for s in lattice.surfaces if s.name == info["surface"]), None)
    if surf is None:
        raise ValueError(f"Surface {info['surface']!r} of control {info['name']!r} is not in the lattice.")
    strips = np.arange(lattice.n_strips)[surf.strips]
    eta = np.abs(lattice.eta[strips])
    # The strip mid-points of a control are strictly inside its snapped limits.
    tol = 1e-9
    inside = (eta > info["eta_start_eff"] - tol) & (eta < info["eta_end_eff"] + tol)
    sel = strips[inside]
    if coverage is not None:
        sel = np.fromiter(coverage, dtype=int)
    if surf.is_symmetric:
        right = sel[lattice.strip_is_right[sel]]
        left = sel[~lattice.strip_is_right[sel]]
        copies = [("right", right), ("left", left)]
    else:
        copies = [("single", sel)]
    for side, idx in copies:
        if coverage is None and idx.size != info["n_strips"]:
            raise RuntimeError(
                f"Control {info['name']!r} on {info['surface']!r} ({side}): found {idx.size} strips, "
                f"the lattice has {info['n_strips']}."
            )
    return copies


def _local_deflection(lattice: VortexLattice, info: dict[str, Any], strip: int) -> float:
    """Return the local deflection [rad] of a strip (the same rule as the lattice builder)."""
    delta = float(info["deflection_rad"])
    if bool(lattice.strip_is_right[strip]) or bool(info["symmetric"]):
        return delta
    return -delta


def _image_free_lift_angle(lattice: VortexLattice, strip: int, weissinger: np.ndarray, gamma: float,
                           speed: float) -> float | None:
    """Return the lift angle [rad] of a strip of a lifting line with a ground polar, or None without one.

    The lift angle is that from zero lift of the section of free air that gives the strip lift. A polar of a ground
    height holds the 2D ground effect in its slope, and the lifting line takes the image out of it
    (:func:`ventorum.aero.section_speed.line_without_image`). So the angle is ``Cl / a0'``, with the slope ``a0'`` of
    the polar without its image and the lift ``Cl = 2 Gamma / (|U_s| c)`` on the speed *speed* [m/s] in the section
    plane.
    """
    airfoil = lattice.airfoils[strip]
    points = ground_polar_points(airfoil)
    if points is None:
        return None
    offset = 0.5 * float(weissinger[strip])
    slope, _ = line_without_image(*points, airfoil.h_over_c, offset, np)
    lift = 2.0 * gamma / (speed * float(lattice.chord[strip]))
    return float(lift / max(float(slope), 1e-6))


def _bound_forces(result: SolverResult, panels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the force points [m] and the bound-vortex forces [N] of the given panels."""
    d = result.details
    lattice: VortexLattice = d["lattice"]
    gamma = np.asarray(d["gamma"], dtype=float)
    cond = result.condition
    n = lattice.n_panels
    wake_dir = np.asarray(d["wake_dir"], dtype=float)
    P = lattice.force_points[panels]
    if getattr(cond, "mach", None) is not None and cond.mach > 0.0:
        # Goethert mapping: use the same compressible induced velocity as the loads.
        v_all = [np.empty((n, 3))]
        _near_field_velocity(
            lattice, gamma, cond, d.get("ground"), wake_dir,
            [lattice.force_points], [0], False, v_all,
        )
        v = v_all[0][panels]
    else:
        umap = UnknownMap(unknown_panels=np.arange(n), panel_column=np.arange(n), symmetric=False)
        src = build_sources(lattice, wake_dir, umap, d.get("ground"))
        v = induced_velocity(P, src, gamma, panel_targets(lattice, panels, section_rows=False))
    U = float(cond.V_inf) * freestream_direction(cond.alpha, cond.beta)[None, :]
    w_rot = rotation_velocity(cond, P, d.get("ref_point"))
    if w_rot is not None:
        U = U + w_rot   # body rates: the onset at each force point
    model = lattice.geom_cache.get("body_model")
    if model is not None and model.tail.any():
        U = U + model.for_ground(d.get("ground")).wash(
            P, lattice.panel_strip[panels], cond, d.get("ref_point"))
    l_vec = lattice.b[panels] - lattice.a[panels]
    F = float(cond.rho) * gamma[panels, None] * cross3(U + v, l_vec)
    return P, F


def _hinge_line(lattice: VortexLattice, s: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the mid-point [m] and the unit axis of the hinge line of strip *s* (lattice order)."""
    hinges = lattice.geom_cache.get("flap_hinges", {})
    if s in hinges:
        flap_field = lattice.geom_cache.get("flap_field")
        h_stored = float(flap_field["hinge"][s]) if flap_field is not None else h
        if not np.isfinite(h_stored) or abs(h_stored - h) <= 1e-12:
            H_l, H_r = hinges[s]
        else:
            frames = lattice.geom_cache.get("camber_frames")
            if frames is not None:
                si = int(lattice.strip_surface[s])
                frame = frames[si]
                e0 = s - lattice.surfaces[si].strips.start
                h_arr = np.array(h)
                H_l = (frame["le"][e0] + h * (frame["te"][e0] - frame["le"][e0])
                       + _joined_camber_offset(frames, si, e0, h_arr))
                H_r = (frame["le"][e0 + 1] + h * (frame["te"][e0 + 1] - frame["le"][e0 + 1])
                       + _joined_camber_offset(frames, si, e0 + 1, h_arr))
            else:
                H_l0, H_r0 = hinges[s]
                ratio = h / h_stored
                H_l = lattice.le_left[s] + ratio * (H_l0 - lattice.le_left[s])
                H_r = lattice.le_right[s] + ratio * (H_r0 - lattice.le_right[s])
    else:
        H_l = lattice.le_left[s] + h * (lattice.te_left[s] - lattice.le_left[s])
        H_r = lattice.le_right[s] + h * (lattice.te_right[s] - lattice.le_right[s])
    axis = H_r - H_l
    return 0.5 * (H_l + H_r), axis / max(float(np.linalg.norm(axis)), 1e-300)


def hinge_moments(result: SolverResult) -> list[HingeMoment]:
    """Return the hinge moment of each copy of each control surface of a solved case.

    Parameters
    ----------
    result : SolverResult
        Result of a vortex-lattice or lifting-line solve (CPU or GPU), with
        ``result.details["lattice"]``. The Fourier solver has no controls.

    Returns
    -------
    list of HingeMoment
        One item per copy (right and left half of a symmetric surface), in
        the order of the controls of the lattice.

    Raises
    ------
    ValueError
        If the result has no lattice (Fourier solver) or no control surface.

    Notes
    -----
    Chordwise mode: the force on the bound vortex of each flap panel is
    ``rho Gamma (U + v) x l``. The onset ``U`` [m/s] includes the free stream,
    rotation about the moment reference point and body wash on the tails
    selected by the solver. With a ground plane, the ground-bound body model
    adds the direct and image wash of each exposed tail. Evaluate the wash
    and the induced velocity ``v`` [m/s] at the flap force points. The vortex
    kernel uses the ground images, the wake and, at Mach > 0, the Goethert
    mapping of the case. Omit the forces on the chordwise legs. The two legs
    of one horseshoe carry opposite vorticity over the same chordwise
    interval. Their moments about the hinge cancel except for the difference
    of the induced velocity at the two legs. The hinge moment converges slowly
    with the number of chordwise panels. The thin-airfoil load is
    logarithmic at the hinge.

    When a control limit cuts a strip, use the fraction of its width
    inside the control for both the moment and the area sums. This assumes
    a constant moment per unit span [N m/m] on a strip. If a cut strip
    lacks the required hinge node, the lattice gives a warning and the
    sums use the effective limits of the control.

    Section mode: ``alpha_fp = alpha_eff - alpha_L0 - tau delta`` per strip,
    with ``alpha_L0`` the zero-lift angle of the deflected strip section and
    ``tau`` the flap effectiveness. With body rates or body wash, each strip
    uses the local onset dynamic pressure ``0.5 rho |U_qc|^2`` [Pa] at the
    quarter chord, as in the section loads. The body wash uses the body model
    bound to the ground plane of the result. In the linear range ``alpha_fp`` is
    ``Cl beta / a0 - tau delta`` (on a lifting line with ``Cl`` on the onset speed
    in the section plane). The Prandtl-Glauert pressure rule
    (H. Glauert, Proc. R. Soc. Lond. A 118, 1928) scales the section
    hinge moment by ``1 / beta`` at that angle. The camber of the base
    section enters only through the strip lift, as the flat-plate angle
    ``-alpha_L0`` of the base section. The model omits the hinge moment of
    the camber line itself. Thin-airfoil theory does not hold past stall.
    """
    d = getattr(result, "details", None) or {}
    lattice = d.get("lattice")
    if lattice is None:
        raise ValueError("The result has no lattice (the Fourier solver has no control surfaces). "
                         "Use solver 'vlm', 'linear' or 'nonlinear'.")
    infos = list(getattr(lattice, "control_info", []) or [])
    if not infos:
        raise ValueError("The lattice of the result has no control surface.")
    cond = result.condition
    q = 0.5 * float(cond.rho) * float(cond.V_inf) ** 2
    n_c = lattice.n_chord

    coverage = lattice.geom_cache.get("flap_field", {}).get("hinge_coverage", {})
    plan: list[tuple[dict, str, np.ndarray, np.ndarray | None]] = []
    for index, info in enumerate(infos):
        fractions = coverage.get(index)
        for side, strips in _copies(lattice, info, fractions):
            weights = None if fractions is None else np.array([fractions[s] for s in strips])
            plan.append((info, side, strips, weights))

    # One kernel evaluation for the flap panels of all chordwise copies.
    # Keyed by (copy index, strip) so touching controls that share a strip
    # each keep their own chordwise panels.
    flap_of: dict[tuple[int, int], np.ndarray] = {}
    seen_panels: set[int] = set()
    panel_chunks: list[np.ndarray] = []
    for p_idx, (info, _, strips, _) in enumerate(plan):
        if info["mode"] != "chordwise":
            continue
        h = float(info["hinge_x_c_eff"])
        for s in strips:
            panels = s * n_c + np.arange(n_c)
            x0 = np.concatenate([[0.0], np.cumsum(lattice.panel_length[panels])[:-1]]) / lattice.chord[s]
            sel = panels[x0 >= h - 1e-9]
            flap_of[(p_idx, int(s))] = sel
            fresh = [int(p) for p in sel if int(p) not in seen_panels]
            if fresh:
                seen_panels.update(fresh)
                panel_chunks.append(np.asarray(fresh, dtype=panels.dtype))
    if panel_chunks:
        all_flap = np.concatenate(panel_chunks)
        P_all, F_all = _bound_forces(result, all_flap)
        row = {int(p): i for i, p in enumerate(all_flap)}

    alpha_eff = None
    q_strip = None
    if any(info["mode"] == "section" for info in infos):
        alpha_eff = np.asarray(d["loads"].alpha_eff, dtype=float)
        pg_beta = float(prandtl_glauert_beta([cond])[0])
        model = lattice.geom_cache.get("body_model")
        rated = has_rates(cond)
        onset = freestream_direction(cond.alpha, cond.beta)[None, :]
        if rated or (model is not None and model.tail.any()):
            ground = d.get("ground")
            onset_lattice = lattice
            if model is not None and ground is not None:
                from ventorum.bodies.coupling import case_lattice

                onset_lattice = case_lattice(lattice, ground)
            onset = _strip_onset(onset_lattice, cond, d.get("ref_point"))
            speed = np.linalg.norm(onset, axis=-1)
            q_strip = 0.5 * float(cond.rho) * speed * speed
            if not rated:
                # Keep the exact free-stream pressure on strips without wash.
                q_strip[~model.tail] = q
        # The dynamic pressure of the onset in the section plane over that of the whole onset: the flow
        # along the span makes no pressure on the flap. And the sweep of each hinge line.
        ratio = section_speed_ratio(onset, lattice.chord_dir, lattice.dl, np)
        plane = np.broadcast_to(ratio * ratio, (lattice.n_strips,))
        cos_hinge = couple_geometry(lattice).cos_hinge
        # A lifting line near the ground takes the image out of a ground polar, so its section angle does not come
        # from the slope of that polar (see _image_free_lift_angle).
        weissinger = None
        if d.get("ground") is not None and lattice.collocation == "llt":
            weissinger = _llt_weissinger_mask(lattice)
            gamma_strip = np.asarray(d["loads"].strip_gamma, dtype=float)

    out: list[HingeMoment] = []
    for p_idx, (info, side, strips, weights) in enumerate(plan):
        chordwise = info["mode"] == "chordwise"
        h = float(info["hinge_x_c_eff"] if chordwise else info["hinge_x_c"])
        cf = (1.0 - h) * lattice.chord[strips]
        w = lattice.width[strips]
        if weights is not None:
            w = w * weights
        H = 0.0
        if chordwise:
            for i, s in enumerate(strips):
                rows = [row[int(p)] for p in flap_of[(p_idx, int(s))]]
                mid, axis = _hinge_line(lattice, int(s), h)
                moment = float(np.sum(cross3(P_all[rows] - mid, F_all[rows]) @ axis))
                H += moment if weights is None else weights[i] * moment
        else:
            ch_a, ch_d = hinge_moment_derivatives(h)
            tau = flap_effectiveness(h)
            for i, s in enumerate(strips):
                dl = _local_deflection(lattice, info, int(s))
                # The section angle of a lifting line is that of the section-plane speed. The one-panel lattice
                # takes its Cl on the whole onset speed, so its lift angle gets the speed ratio.
                lift = alpha_eff[s] - lattice.alpha_L0[s]
                if lattice.collocation != "llt":
                    lift = lift / math.sqrt(float(plane[s]))
                a_fp = lift - tau * dl
                q_s = (q if q_strip is None else float(q_strip[s])) * float(plane[s])
                if weissinger is not None:
                    speed = math.sqrt(2.0 * q_s / float(cond.rho))
                    lift_angle = _image_free_lift_angle(lattice, int(s), weissinger, float(gamma_strip[s]), speed)
                    if lift_angle is not None:
                        a_fp = lift_angle - tau * dl
                # The section normal to the span: the lift part (a_fp + tau dl) has one cosine of the hinge
                # sweep, the flap part at zero lift two. Written so that no sweep keeps the bits.
                cos_h = float(cos_hinge[s])
                section = (ch_a * a_fp + ch_d * dl + (cos_h - 1.0) * ch_a * (a_fp + tau * dl)
                           + (cos_h * cos_h - 1.0) * (ch_d - tau * ch_a) * dl)
                H += q_s * cf[i] ** 2 * w[i] * section
            H /= pg_beta
        denom = q * float(np.sum(cf ** 2 * w))
        S_f = float(np.sum(cf * w))
        out.append(HingeMoment(
            surface=info["surface"], control=info["name"], side=side, mode=info["mode"],
            deflection=_local_deflection(lattice, info, int(strips[0])), hinge_x_c=h,
            H=H, Ch=H / denom if denom > 0.0 else float("nan"),
            S_f=S_f, c_f=float(np.sum(cf ** 2 * w)) / S_f if S_f > 0.0 else float("nan"),
            n_strips=int(strips.size),
        ))
    return out
