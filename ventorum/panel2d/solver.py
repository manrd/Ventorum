# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Ventorum-2D: two-dimensional inviscid panel solver with ground effect.

Linear-strength vortex panels with node values gamma_j and constant-strength
source panels (prescribed strengths sigma, default zero) on one or more
bodies. Boundary condition: constant stream function on each body, applied
at the nodes (Dirichlet), with the stream-function constant of each body as
an extra unknown. Kutta condition per body: gamma_first + gamma_last = 0.
At a sharp trailing edge keep one stream-function equation and replace
its duplicate by extrapolation of the difference in signed strength
between the two surfaces (M. Drela, 1989). A blunt trailing edge is
closed by a panel from the last node to the first node.

In free air the matrix does not depend on the angle of attack: it is
factorized once and two right-hand sides (free stream along x and along y)
are superposed. In ground effect (flat ground at y = 0) each body has a
mirror image with opposite vortex strength and equal source strength; the
angle of attack rotates the geometry about a pivot and the free stream is
along +x.

References
----------
J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
University Press, 2001, chapter 11 (linear-strength vortex method and the
stream-function formulation) and section 6.6 (method of images).
M. Drela, XFOIL: An analysis and design system for low Reynolds number
airfoils, Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12
(the paper only).
H. Glauert, Theoretical relationships for an aerofoil with hinged flap,
ARC R and M 1095, 1927 (the chord of the undeflected section is the
reference chord of a flapped section).
"""

from __future__ import annotations

import contextlib
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg

from ventorum.airfoil.geometry import AirfoilShape, SectionReference, leading_edge_index
from ventorum.panel2d import influence as _influence
from ventorum.panel2d import kernels_tenuon as _ktn
from ventorum.panel2d.influence import (
    _is_tensor,
    _tenuon_2d_ready,
    _tenuon_segment_call,
    compute_panel_local_coordinates_numpy,
    compute_panel_local_coordinates_torch,
    image_source_stream_influence,
    linear_vortex_stream_influence,
    source_panel_stream_influence,
    wake_source_stream_influence,
)

if TYPE_CHECKING:
    import torch

__all__ = ["Panel2DResult", "solve_inviscid", "section_chord", "section_reference", "reference_point",
           "resolve_reference"]

#: Trailing-edge gap at or below which a trailing edge is sharp, over the body chord [-].
#: A code setting, not from a source; no measurement in the code or its tests
#: supports the value.
SHARP_TE_GAP = 1e-4

#: Use the bounded cache of the system matrix in :func:`_cached_system_matrix` (True), or
#: assemble every matrix again (False, for the parity tests).
_MATRIX_CACHE = True
#: Largest number of matrices in the cache [-]. A code setting, not from a measurement: it holds
#: the probe and setup matrices of a few sections in free air or of a ground-effect polar.
_MATRIX_CACHE_SIZE = 32
#: Largest total size of the cached matrices [bytes] (one 321-node matrix is 0.8 MB).
_MATRIX_CACHE_BYTES = 64 * 2**20
_matrices: OrderedDict = OrderedDict()
_matrix_lock = threading.Lock()
#: Work counters of the cache: matrices returned from it ("hits") and matrices assembled ("builds").
_matrix_counts = {"hits": 0, "builds": 0}


@dataclass
class Panel2DResult:
    """Aerodynamic results of the 2D panel method.

    Attributes
    ----------
    alpha : float, np.ndarray, or torch.Tensor
        Angle of attack [deg].
    Cl : float, np.ndarray, or torch.Tensor
        Surface pressure lift coefficient [-] in free air and in ground
        effect. This is the same value as ``Cl_pressure``.
    Cl_circulation : float, np.ndarray, or torch.Tensor
        Lift coefficient from the total circulation (Kutta-Joukowski,
        2 Gamma / c) [-].
    Cl_pressure : float, np.ndarray, or torch.Tensor
        Lift coefficient from surface pressure integration [-] (wall panels
        only: the trailing-edge gap panel of a blunt edge is not a wall).
    Cd_pressure : float, np.ndarray, or torch.Tensor
        Pressure drag coefficient from surface pressure integration [-]
        (wall panels only).
    Cm : float, np.ndarray, or torch.Tensor
        Pitching moment coefficient about the moment reference point
        (``moment_ref``; by default the quarter-chord point on the chord
        line of the reference geometry, see :func:`reference_point`; nose
        up positive, in the body-0 frame before rotation) [-].
    Cp : np.ndarray, torch.Tensor, or list
        Pressure coefficients at the nodes [-].
    ue : np.ndarray, torch.Tensor, or list
        Surface tangential velocity over the free-stream speed at the nodes
        [-] (signed as gamma: positive when the flow turns clockwise).
    gamma : np.ndarray, torch.Tensor, or list
        Nodal vortex strengths over the free-stream speed [-].
    coordinates : np.ndarray, torch.Tensor, or list
        Node coordinates as solved [m] (rotated and placed in ground effect).
    circulation : float, np.ndarray, or torch.Tensor
        Circulation per body over the free-stream speed [m].
    details : dict
        Solver data. It holds ``{"dispatch": {"backend": "tenuon"}}`` when
        numbers of this result come from a 2D panel Tenuon kernel, also
        when the solve took a matrix from the cache that a Tenuon kernel
        assembled earlier; otherwise it is an empty dict.
    """

    alpha: float | np.ndarray | torch.Tensor
    Cl: float | np.ndarray | torch.Tensor
    Cl_circulation: float | np.ndarray | torch.Tensor
    Cl_pressure: float | np.ndarray | torch.Tensor
    Cd_pressure: float | np.ndarray | torch.Tensor
    Cm: float | np.ndarray | torch.Tensor
    Cp: np.ndarray | torch.Tensor | list
    ue: np.ndarray | torch.Tensor | list
    gamma: np.ndarray | torch.Tensor | list
    coordinates: np.ndarray | torch.Tensor | list
    circulation: float | np.ndarray | torch.Tensor
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Geometry and assembly (shared by the inviscid and the viscous solvers)
# ---------------------------------------------------------------------------


@dataclass
class PanelLayout:
    """Index structure of the panels of one or more bodies.

    Attributes
    ----------
    node_ranges : list of tuple
        (first, last + 1) node index of each body.
    sharp : list of bool
        True for a sharp trailing edge (coincident end nodes).
    idx1, idx2 : np.ndarray
        Start and end node index of each panel (a blunt trailing edge adds
        a panel from the last node to the first node).
    panel_body : np.ndarray
        Body index of each panel.
    te_panel : list of int
        Index of the trailing-edge panel of each body, or -1 when sharp.
    te_kv, te_ks : list of float
        Coefficients of the trailing-edge gap panel of each body (zero when
        sharp): its constant vortex strength is te_kv (gamma_first -
        gamma_last) and its constant source strength te_ks (gamma_first -
        gamma_last), with te_kv = -(s . t)/2 and te_ks = (t . n_out)/2, s the
        unit vector along the gap panel (last node to first node), t the
        unit trailing-edge bisector and n_out the outer normal of the gap
        panel (Drela 1989; signs derived for this convention).
    """

    node_ranges: list
    sharp: list
    idx1: np.ndarray
    idx2: np.ndarray
    panel_body: np.ndarray
    te_panel: list
    te_kv: list
    te_ks: list

    @property
    def n_nodes(self) -> int:
        """Return the total number of nodes."""
        return self.node_ranges[-1][1]

    @property
    def n_bodies(self) -> int:
        """Return the number of bodies."""
        return len(self.node_ranges)

    @property
    def n_panels(self) -> int:
        """Return the total number of panels."""
        return len(self.idx1)


def _check_body_geometry(body, *, allow_clockwise=False) -> None:
    """Check finite points [m], positive panel lengths and counterclockwise order."""
    b = np.asarray(body, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2 or len(b) < 3 or not np.all(np.isfinite(b)):
        raise ValueError("Each body must hold at least 3 finite (x, y) points [m].")
    if np.any(np.hypot(*np.diff(b, axis=0).T) <= 0.0):
        raise ValueError("Panel lengths must be positive: repeated consecutive body points.")
    x, y = (b - b[0]).T
    area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area == 0.0 or (area < 0.0 and not allow_clockwise):
        raise ValueError("Body points must run counterclockwise in Selig order with positive area.")


def panel_layout(bodies_np: list, *, _allow_clockwise=False) -> PanelLayout:
    """Return the panel index structure of a list of (N, 2) bodies.

    Parameters
    ----------
    bodies_np : list of np.ndarray
        Body coordinates in Selig order [m].
    _allow_clockwise : bool
        Internal path for mathematical image bodies. User sections must be
        counterclockwise and every panel must have positive length [m].

    Returns
    -------
    PanelLayout
        The index structure.
    """
    ranges, sharp, i1, i2, pb, te, kv, ks = [], [], [], [], [], [], [], []
    start = 0
    n_pan = 0
    for b_id, b in enumerate(bodies_np):
        _check_body_geometry(b, allow_clockwise=_allow_clockwise)
        n = len(b)
        chord = section_chord(b)
        gap = float(np.hypot(*(b[0] - b[-1])))
        is_sharp = gap <= SHARP_TE_GAP * (chord if chord > 0.0 else 1.0)
        ranges.append((start, start + n))
        sharp.append(is_sharp)
        i1.append(np.arange(start, start + n - 1))
        i2.append(np.arange(start + 1, start + n))
        pb.append(np.full(n - 1, b_id))
        n_pan += n - 1
        if is_sharp:
            te.append(-1)
            kv.append(0.0)
            ks.append(0.0)
        else:
            i1.append(np.array([start + n - 1]))
            i2.append(np.array([start]))
            pb.append(np.array([b_id]))
            te.append(n_pan)
            n_pan += 1
            tu = b[0] - b[1]
            tl = b[-1] - b[-2]
            t = tu / np.hypot(*tu) + tl / np.hypot(*tl)
            t = t / np.hypot(*t)
            sv_ = (b[0] - b[-1]) / gap
            n_out = np.array([sv_[1], -sv_[0]])
            kv.append(-0.5 * float(sv_ @ t))
            ks.append(0.5 * float(t @ n_out))
        start += n
    return PanelLayout(ranges, sharp, np.concatenate(i1), np.concatenate(i2), np.concatenate(pb), te, kv, ks)


def close_sharp_edges(bodies_np: list, layout: PanelLayout) -> list:
    """Return the bodies with the two end nodes of each sharp trailing edge at their mean point.

    A gap at or below SHARP_TE_GAP gives a sharp edge (see
    :func:`panel_layout`). The solver then has no gap panel, so it moves
    both end nodes to their mean point [m]. A section with an exactly
    closed edge does not change.

    Parameters
    ----------
    bodies_np : list of np.ndarray
        Body coordinates in Selig order [m].
    layout : PanelLayout
        Index structure of the bodies.

    Returns
    -------
    list of np.ndarray
        The bodies. A body with a changed node is a copy.
    """
    out = []
    for b, sharp in zip(bodies_np, layout.sharp):
        if sharp and not np.array_equal(b[0], b[-1]):
            b = np.array(b, dtype=np.float64)
            b[0] = b[-1] = 0.5 * (b[0] + b[-1])
        out.append(b)
    return out


def section_chord(body) -> float:
    """Return the chord of a section as given: the distance from the leading edge to the trailing-edge midpoint.

    The trailing-edge midpoint is the midpoint of the first and the last
    point. The leading edge is the point farthest from it, the definition
    of the airfoil package (:func:`ventorum.airfoil.geometry.leading_edge_index`).
    For a section with the leading edge at (0, 0) and the trailing-edge
    midpoint at (1, 0) the chord is 1. A plain flap moves the trailing
    edge: the chord of a deflected section is shorter than the chord of
    the section before the deflection. The reference chord of the solvers
    comes from :func:`resolve_reference`: a flapped
    :class:`ventorum.airfoil.AirfoilShape` holds the chord of the section
    before the deflection.

    Parameters
    ----------
    body : array_like
        Section coordinates in Selig order, shape (N, 2) [m].

    Returns
    -------
    float
        Chord [m].

    Raises
    ------
    ValueError
        If the chord is zero or not finite (a section of zero size or with
        points that are not finite).
    """
    pts = np.asarray(body, dtype=np.float64)
    mid = 0.5 * (pts[0] + pts[-1])
    chord = float(np.linalg.norm(pts[leading_edge_index(pts)] - mid))
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError(f"The section has no chord (leading edge to trailing-edge midpoint {chord!r}): "
                         "give a section of non-zero size with finite points.")
    return chord


def _as_numpy(body) -> np.ndarray:
    """Return the coordinates of a body (array, tensor or shape) as a float64 numpy array."""
    if isinstance(body, AirfoilShape):
        return body.coords
    if _is_tensor(body):
        return body.detach().cpu().numpy().astype(np.float64)
    return np.asarray(body, dtype=np.float64)


def section_reference(body) -> SectionReference:
    """Return the reference geometry of a section.

    Parameters
    ----------
    body : array_like or AirfoilShape
        Section coordinates in Selig order, shape (N, 2) [m], or a shape.

    Returns
    -------
    SectionReference
        The stored reference geometry of a shape (for example the section
        before a plain-flap deflection, see
        :meth:`ventorum.airfoil.AirfoilShape.with_flap`), else the one of
        the section as given: the leading edge (the point farthest from
        the trailing-edge midpoint), the trailing-edge midpoint and their
        distance (:func:`section_chord`) [m].
    """
    if isinstance(body, AirfoilShape):
        return body.reference_geometry()
    return SectionReference.from_coords(_as_numpy(body))


def reference_point(body) -> tuple[float, float]:
    """Return the quarter-chord point on the chord line of the reference geometry [m].

    The point lies 0.25 of the way from the leading edge to the
    trailing-edge midpoint of the reference geometry
    (:func:`section_reference`). For a section with the leading edge at
    (0, 0) and the trailing-edge midpoint at (1, 0) it is (0.25, 0); for a
    shape with a deflected plain flap it is the quarter-chord point of the
    section before the deflection. It is the default moment reference
    point and the default pivot of the ground-effect placement.

    Parameters
    ----------
    body : array_like or AirfoilShape
        Section coordinates, shape (N, 2) [m], or a shape.

    Returns
    -------
    tuple of float
        (x, y) of the point [m].
    """
    return section_reference(body).quarter_chord


def resolve_reference(body, chord_ref=None, moment_ref=None):
    """Return the reference chord, the moment reference point and the default pivot of a section.

    Explicit values win over everything. The defaults come from the
    reference geometry of the section (:func:`section_reference`): its
    reference chord, and the quarter-chord point on its chord line
    (:func:`reference_point`).

    Parameters
    ----------
    body : array_like or AirfoilShape
        Section coordinates, shape (N, 2) [m], or a shape.
    chord_ref : float or None
        Reference chord [m], positive and finite, or None for the default.
    moment_ref : tuple of float or None
        Moment reference point (x, y) [m] in the section frame, or None
        for the default.

    Returns
    -------
    chord_ref : float
        Reference chord [m].
    moment_ref : tuple of float
        Moment reference point (x, y) [m].
    pivot : tuple of float
        Default pivot of the ground-effect placement: the quarter-chord
        point on the chord line of the reference geometry [m] (it does not
        follow an explicit ``moment_ref``).

    Raises
    ------
    ValueError
        If ``chord_ref`` is not positive and finite, or ``moment_ref`` is
        not a point of two finite numbers.
    """
    ref = section_reference(body)
    pivot = ref.quarter_chord
    if chord_ref is None:
        chord = float(ref.chord_ref)
    else:
        chord = float(chord_ref)
        if not np.isfinite(chord) or chord <= 0.0:
            raise ValueError(f"chord_ref must be a positive length, got {chord_ref}.")
    if moment_ref is None:
        point = pivot
    else:
        point = check_point(moment_ref, "moment_ref")
    return chord, point, pivot


def _moment_alias(x_ref, moment_ref):
    """Return the moment reference point from ``moment_ref`` and its former name ``x_ref``."""
    if x_ref is None:
        return moment_ref
    if moment_ref is None:
        return x_ref
    if check_point(x_ref, "x_ref") != check_point(moment_ref, "moment_ref"):
        raise ValueError(f"x_ref {x_ref!r} and moment_ref {moment_ref!r} differ; x_ref is the former name of "
                         "moment_ref: give one of them.")
    return moment_ref


def check_point(value, name: str) -> tuple[float, float]:
    """Return a point (x, y) as two floats; raise ValueError when it is not two finite numbers.

    Parameters
    ----------
    value : array_like
        The point (x, y) [m].
    name : str
        Argument name for the error message.

    Returns
    -------
    tuple of float
        (x, y) [m].
    """
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a point (x, y) of two finite numbers, got {value!r}.") from None
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a point (x, y) of two finite numbers, got {value!r}.")
    return (float(arr[0]), float(arr[1]))


def _xp(a):
    """Return the array module of ``a``."""
    return sys.modules["torch"] if _is_tensor(a) else np


def _local(xp, field, ps, pe):
    """Return the local panel coordinates of field points."""
    if xp is np:
        return compute_panel_local_coordinates_numpy(field, ps, pe)
    return compute_panel_local_coordinates_torch(field, ps, pe)


def _incidence(xp, layout: PanelLayout, like):
    """Return the panel-to-node incidence matrices of the linear vortex panels.

    The trailing-edge gap panels carry no linear vortex (see
    :class:`PanelLayout`); their rows are zero. The solvers apply the
    incidence with :func:`panel_to_node`; these dense matrices are its
    reference form (``a1 @ p1 + a2 @ p2``) for the parity tests.
    """
    npn, nn = layout.n_panels, layout.n_nodes
    p1 = np.zeros((npn, nn))
    p2 = np.zeros((npn, nn))
    p1[np.arange(npn), layout.idx1] = 1.0
    p2[np.arange(npn), layout.idx2] = 1.0
    for p in layout.te_panel:
        if p >= 0:
            p1[p] = 0.0
            p2[p] = 0.0
    if xp is np:
        return p1, p2
    return (xp.as_tensor(p1, dtype=like.dtype, device=like.device),
            xp.as_tensor(p2, dtype=like.dtype, device=like.device))


def panel_to_node(a1, a2, layout: PanelLayout):
    """Return the influence per unit nodal gamma from the influences of the panel ends.

    The linear vortex panel p goes from node idx1[p] to node idx2[p];
    ``a1`` and ``a2`` are the influences of its unit start and end
    strengths. The result is ``a1 @ p1 + a2 @ p2`` with the incidence
    matrices of :func:`_incidence`, computed as two shifted column blocks
    per body (2 Nc N additions in place of 4 Nc Np N flops of the dense
    products). The trailing-edge gap panels carry no linear vortex and do
    not contribute.

    Parameters
    ----------
    a1, a2 : array
        Influences of the panel start and end strengths, shape (..., Np);
        numpy arrays or torch tensors.
    layout : PanelLayout
        Index structure.

    Returns
    -------
    array
        Influences per unit nodal gamma, shape (..., N).
    """
    xp = _xp(a1)
    cat = np.concatenate if xp is np else xp.cat
    zero = xp.zeros_like(a1[..., :1])
    blocks = []
    p0 = 0
    for b, (s, e) in enumerate(layout.node_ranges):
        n_real = e - s - 1
        u = a1[..., p0:p0 + n_real]
        v = a2[..., p0:p0 + n_real]
        blocks.append(cat([u, zero], -1) + cat([zero, v], -1))
        p0 += n_real + (1 if layout.te_panel[b] >= 0 else 0)
    return cat(blocks, -1)


def panel_ends(nodes, layout: PanelLayout):
    """Return the start and end points of all panels.

    Parameters
    ----------
    nodes : array
        All node coordinates, shape (..., N, 2) [m].
    layout : PanelLayout
        Index structure.

    Returns
    -------
    tuple
        ``(p_start, p_end)``, each of shape (..., Np, 2) [m].
    """
    xp = _xp(nodes)
    if xp is np:
        return nodes[..., layout.idx1, :], nodes[..., layout.idx2, :]
    i1 = xp.as_tensor(layout.idx1, device=nodes.device)
    i2 = xp.as_tensor(layout.idx2, device=nodes.device)
    return nodes[..., i1, :], nodes[..., i2, :]


def _mirror(p):
    """Return the mirror image of points about y = 0."""
    q = p * 1.0
    q[..., 1] = -q[..., 1]
    return q


def _te_source_stream_matrix(xp, nodes, layout: PanelLayout, field, xi, eta, L, ground: bool,
                             field_is_nodes: bool = False):
    """Return the source stream matrix for trailing-edge gap panels.

    For a single body, this returns :func:`body_source_stream_matrix`
    unchanged. For several bodies, the outer-strip branch cut of each
    trailing-edge gap panel is replaced on other bodies by the continuous
    branch centred on each target body so that bodies crossing the gap
    strip do not see a stream-function jump.

    Parameters
    ----------
    xp : module
        Array namespace (``numpy`` or ``torch``).
    nodes : array
        Node coordinates, shape (..., N, 2) [m].
    layout : PanelLayout
        Index structure.
    field : array
        Field points, shape (..., Nc, 2) [m].
    xi, eta : array
        Panel-local coordinates, shape (..., Nc, Np) [m].
    L : array
        Panel lengths, shape (..., 1, Np) [m].
    ground : bool
        Add the mirror images about y = 0.
    field_is_nodes : bool
        True when the field points are the nodes of ``layout`` (in node
        order). Only then the rows of each body get the branch of that
        body. The caller sets this flag; the function does not guess it from
        the point count, because other field points can have the same count.

    Returns
    -------
    array
        Matrix of shape (..., Nc, Np) [m].
    """
    src = body_source_stream_matrix(nodes, layout, field=field, ground=ground)
    if layout.n_bodies < 2:
        return src
    src = src * 1.0
    is_nodes = bool(field_is_nodes)
    for b, p in enumerate(layout.te_panel):
        if p < 0:
            continue
        xi_p = xi[..., :, p]
        eta_p = eta[..., :, p]
        L_p = L[..., :, p]
        xc = xp.minimum(xp.maximum(xi_p, 0.0 * xi_p), L_p)
        corr = xp.where(eta_p < 0.0, L_p - xc, 0.0 * xi_p)
        std_p = src[..., :, p] - corr
        if is_nodes:
            xm = xi_p - 0.5 * L_p
            for b2, (s2, e2) in enumerate(layout.node_ranges):
                if b2 == b:
                    continue
                xm_b2 = xm[..., s2:e2]
                eta_b2 = eta_p[..., s2:e2]
                phi = xp.arctan2(eta_b2, xm_b2)
                beta = xp.arctan2(
                    xp.mean(eta_b2, axis=-1, keepdims=True),
                    xp.mean(xm_b2, axis=-1, keepdims=True),
                )
                k = xp.round((beta - phi) / (2.0 * np.pi))
                src[..., s2:e2, p] = std_p[..., s2:e2] + k * L_p
        else:
            src[..., :, p] = std_p
    return src


def vortex_stream_matrix(nodes, layout: PanelLayout, field=None, ground: bool = False):
    """Return the stream function at field points per unit nodal gamma.

    Linear vortex panels between the nodes, and the vortex and source
    sheets of the trailing-edge gap panels (strengths from the two
    trailing-edge nodes, see :class:`PanelLayout`).

    Parameters
    ----------
    nodes : array
        Node coordinates, shape (..., N, 2) [m].
    layout : PanelLayout
        Index structure.
    field : array, optional
        Field points, shape (..., Nc, 2) [m]. Default: the nodes.
    ground : bool
        Add the mirror images (opposite vortex strength) about y = 0.

    Returns
    -------
    array
        Matrix of shape (..., Nc, N) [m].
    """
    xp = _xp(nodes)
    field_is_nodes = field is None
    if field_is_nodes:
        field = nodes
    ps, pe = panel_ends(nodes, layout)
    use_tenuon_cpu = (
        xp is np
        and _ktn.is_enabled()
        and isinstance(field, np.ndarray)
        and isinstance(nodes, np.ndarray)
        and field.ndim == 2
        and nodes.ndim == 2
    )
    if use_tenuon_cpu:
        a1, a2 = _ktn.vortex_stream_matrix_parts(field, ps, pe, bool(ground))
        xi = eta = L = None
    elif _tenuon_2d_ready(field, ps, pe):
        a1, a2 = _tenuon_segment_call("stream", field, ps, pe, -1.0 if ground else 0.0)
        if any(p >= 0 for p in layout.te_panel):
            xi, eta, L, _ = _local(xp, field, ps, pe)
            eta = xp.where(abs(eta) < 1e-12 * L, 0.0 * eta + 0.0, eta)
    else:
        xi, eta, L, _ = _local(xp, field, ps, pe)
        eta = xp.where(abs(eta) < 1e-12 * L, 0.0 * eta + 0.0, eta)
        a1, a2 = linear_vortex_stream_influence(xi, eta, L)
        if ground:
            mxi, meta, mL, _ = _local(xp, field, _mirror(ps), _mirror(pe))
            b1, b2 = linear_vortex_stream_influence(mxi, meta, mL)
            a1 = a1 - b1
            a2 = a2 - b2
    out = panel_to_node(a1, a2, layout)
    if any(p >= 0 for p in layout.te_panel):
        if xp is np and layout.n_bodies == 1:
            # One body: the gap panel needs only its own column of the source matrix.
            src_cols = [_body_source_column(field, ps, pe, layout.te_panel[0], ground)]
        else:
            if xi is None:
                xi, eta, L, _ = _local(xp, field, ps, pe)
                eta = xp.where(abs(eta) < 1e-12 * L, 0.0 * eta + 0.0, eta)
            src = _te_source_stream_matrix(xp, nodes, layout, field, xi, eta, L, ground,
                                           field_is_nodes=field_is_nodes)
            src_cols = [src[..., :, p] for p in layout.te_panel]
        out = out * 1.0
        for b, p in enumerate(layout.te_panel):
            if p < 0:
                continue
            s, e = layout.node_ranges[b]
            col = layout.te_kv[b] * (a1[..., :, p] + a2[..., :, p]) + layout.te_ks[b] * src_cols[b]
            out[..., :, s] = out[..., :, s] + col
            out[..., :, e - 1] = out[..., :, e - 1] - col
    return out


def body_source_stream_matrix(nodes, layout: PanelLayout, field=None, ground: bool = False):
    """Return the stream function at field points per unit body-panel source strength.

    The real panels use the branch of
    :func:`ventorum.panel2d.influence.source_panel_stream_influence` (cut
    along the outward normal); the mirror images (equal strength) use the
    branch of :func:`ventorum.panel2d.influence.image_source_stream_influence`.

    Parameters
    ----------
    nodes : array
        Node coordinates, shape (..., N, 2) [m].
    layout : PanelLayout
        Index structure.
    field : array, optional
        Field points, shape (..., Nc, 2) [m]. Default: the nodes.
    ground : bool
        Add the mirror images about y = 0.

    Returns
    -------
    array
        Matrix of shape (..., Nc, Np) [m].
    """
    xp = _xp(nodes)
    field_is_nodes = field is None
    if field_is_nodes:
        field = nodes
    ps, pe = panel_ends(nodes, layout)
    if (
        xp is np
        and _ktn.is_enabled()
        and isinstance(field, np.ndarray)
        and isinstance(nodes, np.ndarray)
        and field.ndim == 2
        and nodes.ndim == 2
    ):
        return _ktn.body_source_stream_matrix(field, ps, pe, bool(ground))
    xi, eta, L, _ = _local(xp, field, ps, pe)
    out = source_panel_stream_influence(xi, eta, L)
    if ground:
        out = out + image_source_stream_influence(field, _mirror(ps), _mirror(pe))
    return out


def _body_source_column(field, ps, pe, p: int, ground: bool):
    """Return column p of :func:`body_source_stream_matrix` for numpy arrays, shape (..., Nc) [m].

    The trailing-edge gap panel of one body needs only its own column.
    The expressions are those of the full matrix applied to panel p
    alone, so the values are the same bit for bit.

    Parameters
    ----------
    field : np.ndarray
        Field points, shape (..., Nc, 2) [m].
    ps, pe : np.ndarray
        Start and end points of all panels, shape (..., Np, 2) [m].
    p : int
        Panel index.
    ground : bool
        Add the mirror image about y = 0.

    Returns
    -------
    np.ndarray
        Stream function per unit source strength of panel p [m].
    """
    psp = ps[..., p:p + 1, :]
    pep = pe[..., p:p + 1, :]
    xi, eta, L, _ = _local(np, field, psp, pep)
    out = source_panel_stream_influence(xi, eta, L)
    if ground:
        out = out + image_source_stream_influence(field, _mirror(psp), _mirror(pep))
    return out[..., :, 0]


def wake_source_stream_matrix(field, wake_nodes, ground: bool = False):
    """Return the stream function at field points per unit wake-panel source strength.

    Parameters
    ----------
    field : array
        Field points, shape (..., Nc, 2) [m].
    wake_nodes : array
        Wake node coordinates from the trailing edge downstream, shape
        (..., Nw, 2) [m]; panel k joins nodes k and k + 1.
    ground : bool
        Add the mirror images (equal strength) about y = 0.

    Returns
    -------
    array
        Matrix of shape (..., Nc, Nw - 1) [m].
    """
    xp = _xp(field)
    ps = wake_nodes[..., :-1, :]
    pe = wake_nodes[..., 1:, :]
    if (
        xp is np
        and _ktn.is_enabled()
        and isinstance(field, np.ndarray)
        and isinstance(wake_nodes, np.ndarray)
        and field.ndim == 2
        and wake_nodes.ndim == 2
    ):
        return _ktn.wake_source_stream_matrix(field, ps, pe, bool(ground))
    xi, eta, L, _ = _local(xp, field, ps, pe)
    out = wake_source_stream_influence(xi, eta, L)
    if ground:
        out = out + image_source_stream_influence(field, _mirror(ps), _mirror(pe))
    return out


def system_matrix(nodes, layout: PanelLayout, ground: bool = False):
    """Return the influence matrix of the stream-function formulation.

    Unknowns: the nodal gamma (N values) and the stream-function constant of
    each body. The Kutta rows follow the node rows. For a sharp edge use
    the mean speed extrapolation of M. Drela (1989). On unequal panels
    extrapolate each speed in arc length [m] before taking the mean.
    Retain the common stream function at the edge as the mean of the
    two copies. The copies are equal when the end nodes coincide (see
    :func:`close_sharp_edges`).

    Parameters
    ----------
    nodes : array
        Node coordinates, shape (..., N, 2) [m].
    layout : PanelLayout
        Index structure.
    ground : bool
        Ground effect by mirror images.

    Returns
    -------
    array
        Matrix of shape (..., N + n_bodies, N + n_bodies).
    """
    xp = _xp(nodes)
    nn = layout.n_nodes
    nb = layout.n_bodies
    a_g = vortex_stream_matrix(nodes, layout, ground=ground)
    batch = tuple(a_g.shape[:-2])
    if xp is np:
        A = np.zeros(batch + (nn + nb, nn + nb))
    else:
        A = xp.zeros(batch + (nn + nb, nn + nb), dtype=nodes.dtype, device=nodes.device)
    A[..., :nn, :nn] = a_g
    for b, (s, e) in enumerate(layout.node_ranges):
        A[..., s:e, nn + b] = -1.0
        A[..., nn + b, s] = 1.0
        A[..., nn + b, e - 1] = 1.0
        if layout.sharp[b]:
            A[..., s, :] = 0.5 * (A[..., s, :] + A[..., e - 1, :])
            A[..., e - 1, :] = 0.0
            for end, step in ((s, 1), (e - 1, -1)):
                near, far = end + step, end + 2 * step
                ab = nodes[..., end, :] - nodes[..., near, :]
                bc = nodes[..., near, :] - nodes[..., far, :]
                ratio = xp.hypot(ab[..., 0], ab[..., 1]) / xp.hypot(bc[..., 0], bc[..., 1])
                A[..., e - 1, end] += step
                A[..., e - 1, near] -= step * (1.0 + ratio)
                A[..., e - 1, far] += step * ratio
    return A


def _layout_key(layout: PanelLayout) -> tuple:
    """Return a key of every field of a panel layout (exact values)."""
    arrays = (np.asarray(layout.idx1), np.asarray(layout.idx2), np.asarray(layout.panel_body))
    return (tuple(tuple(int(i) for i in r) for r in layout.node_ranges), tuple(bool(s) for s in layout.sharp),
            tuple((a.dtype.str, a.shape, a.tobytes()) for a in arrays), tuple(int(p) for p in layout.te_panel),
            np.asarray(layout.te_kv, dtype=np.float64).tobytes(), np.asarray(layout.te_ks, dtype=np.float64).tobytes())


def _assembly_functions() -> tuple:
    """Return (namespace, name, function) of the functions that the matrix assembly calls."""
    own = ("system_matrix", "vortex_stream_matrix", "_te_source_stream_matrix", "_body_source_column",
           "body_source_stream_matrix", "panel_ends", "panel_to_node", "_local", "_mirror", "_xp",
           "linear_vortex_stream_influence", "source_panel_stream_influence", "image_source_stream_influence",
           "compute_panel_local_coordinates_numpy")
    other = ("linear_vortex_stream_influence", "_linear_vortex_stream_masked", "source_panel_stream_influence",
             "image_source_stream_influence", "compute_panel_local_coordinates_numpy", "_source_standard",
             "_source_standard_masked", "_far_terms", "_far_angle_terms", "_far", "_split_far", "_masked_form",
             "_f0", "_f1", "_tiny", "_clean_eta", "_as", "_xp_of", "_scalar_out")
    g, h = globals(), vars(_influence)
    return tuple((g, n, g[n]) for n in own) + tuple((h, n, h[n]) for n in other)


def _assembly_constants() -> tuple:
    """Return (namespace, name, value) of the numeric constants of the influence module (for example ``_TWO_PI``)."""
    h = vars(_influence)
    return tuple((h, n, v) for n, v in sorted(h.items())
                 if n.lstrip("_").isupper() and isinstance(v, (int, float)) and not isinstance(v, bool))


def _assembly_unchanged() -> bool:
    """Return True when no function or constant of the matrix assembly is changed (for example by a test).

    The check compares each function with the one that the module defined at
    import, and each numeric constant of the influence module (for example
    ``influence._TWO_PI``) with its value at import. It does not track other
    values that a function reads from a global name. A test that changes
    such a value must set ``_MATRIX_CACHE = False`` or empty ``_matrices``,
    because a cached matrix does not follow it.
    """
    return (all(ns[name] is fn for ns, name, fn in _ASSEMBLY)
            and all(ns.get(name) == value for ns, name, value in _ASSEMBLY_CONSTANTS))


def check_lu_pivots(factor, pivots, name: str, *, base: int | None = None) -> None:
    """Raise ``numpy.linalg.LinAlgError`` when an LU factorization is invalid, naming the matrix.

    A valid LAPACK LU factorization has one pivot per row, each in the
    index range of the caller, a finite factor and a nonzero diagonal of U.
    A near-singular matrix can give a zero pivot; a corrupted or raced pivot
    buffer can hold a value out of the range. The check does not change the
    factor or the solve: it only refuses to use or cache an invalid one.

    Parameters
    ----------
    factor : np.ndarray
        LU factor, shape (..., n, n).
    pivots : np.ndarray
        Pivot indices of the factor, shape (..., n).
    name : str
        Name of the matrix in the error message.
    base : int or None
        Smallest valid pivot index of the factorization convention.
        ``scipy.linalg.lu_factor`` returns 0-based indices (pass 0); torch
        returns the LAPACK-style 1-based indices unchanged (pass 1). None
        (default) reads the convention from the array: a pivot equal to n
        can only be 1-based. A caller that knows its convention passes the
        base, so a corrupt array cannot change the reading.
    """
    n = factor.shape[-1]
    piv = np.asarray(pivots)
    if base is None:
        base = 1 if piv.size and piv.max() >= n else 0
    diag = np.diagonal(factor, axis1=-2, axis2=-1)
    bad_piv = piv.shape != factor.shape[:-1] or bool(np.any(piv < base)) or bool(np.any(piv > base + n - 1))
    bad_diag = bool(np.any(diag == 0.0)) or not bool(np.all(np.isfinite(diag)))
    if bad_piv or bad_diag:
        which = "pivot index" if bad_piv else "zero or non-finite diagonal"
        value = f"pivots in [{piv.min()}, {piv.max()}]" if piv.size else "an empty pivot array"
        if bad_piv:
            value += f" outside [{base}, {base + n - 1}]"
        if bad_diag:
            flat = diag.ravel()
            k = int(np.flatnonzero(flat == 0.0)[0]) if np.any(flat == 0.0) else int(np.argmax(~np.isfinite(flat)))
            index = np.unravel_index(k, diag.shape)
            row = int(index[-1])
            value += f", U[{row}, {row}] = {float(diag[index])!r}"
            if diag.ndim > 1:
                batch = tuple(int(v) for v in index[:-1])
                label = str(batch[0]) if len(batch) == 1 else str(batch)
                value += f" in matrix {label}"
        raise np.linalg.LinAlgError(
            f"The LU factorization of {name} is invalid ({which}: {value}). "
            "The matrix is singular or its factor is corrupt. Refactor the matrix or report it.")


def _matrix_backend(nodes) -> str:
    """Return the kernel backend of a new matrix assembly of numpy *nodes*: ``"tenuon"`` or ``"default"``.

    The CPU Tenuon kernels assemble the matrices of one node array, shape
    (N, 2), when the 2D panel Tenuon kernels are enabled (see
    :func:`ventorum.panel2d.kernels_tenuon.is_enabled`). A batch of node
    arrays and the default backend use the numpy kernels.
    """
    return "tenuon" if nodes.ndim == 2 and _ktn.is_enabled() else "default"


def _cached_system_matrix(nodes, layout: PanelLayout, ground: bool = False):
    """Return :func:`system_matrix`, from a bounded cache for numpy float64 nodes.

    The key of a matrix is the exact bytes of its node coordinates, every
    field of the layout, the ground setting and the kernel backend of the
    assembly (:func:`_matrix_backend`): an edited node array, another
    section or another backend misses, and a hit is the matrix of the same
    input and backend bit for bit. A matrix of the CPU Tenuon kernels is
    thus never returned for the default kernels, and the reverse. A hit of
    a matrix that the Tenuon kernels assembled marks a Tenuon kernel run
    (:mod:`ventorum.panel2d.kernels_tenuon`), so the dispatch record of the
    result names Tenuon also when the matrix comes from the cache. The
    cache keeps read-only copies and returns new arrays, so a
    caller can change a result without changing the cache. A batch of
    nodes, shape (..., N, 2), stores the matrix of each member (the matrix
    of a batch member is the matrix of that member alone, bit for bit), so
    a later call for one member hits; a batch hits only when all members
    hit. The cache holds at most :data:`_MATRIX_CACHE_SIZE` matrices and
    :data:`_MATRIX_CACHE_BYTES` bytes and drops the least recently used
    matrix first. Torch tensors, other data types, ``_MATRIX_CACHE =
    False`` and a replaced assembly function (a test can replace one) call
    :func:`system_matrix` directly.

    Parameters
    ----------
    nodes : array
        Node coordinates, shape (..., N, 2) [m].
    layout : PanelLayout
        Index structure.
    ground : bool
        Ground effect by mirror images.

    Returns
    -------
    array
        Matrix of shape (..., N + n_bodies, N + n_bodies) [m], a new array.
    """
    if not (_MATRIX_CACHE and isinstance(nodes, np.ndarray) and nodes.dtype == np.float64 and nodes.ndim >= 2
            and _assembly_unchanged()):
        return system_matrix(nodes, layout, ground=ground)
    ground = bool(ground)
    lay = _layout_key(layout)
    batch = nodes.shape[:-2]
    members = nodes.reshape((-1,) + nodes.shape[-2:])
    backend = _matrix_backend(nodes)
    keys = [(ground, m.shape, m.tobytes(), lay, backend) for m in members]
    with _matrix_lock:
        found = [_matrices.get(k) for k in keys]
        hit = all(f is not None for f in found)
        if hit:
            for k in keys:
                _matrices.move_to_end(k)
            _matrix_counts["hits"] += len(keys)
        else:
            _matrix_counts["builds"] += len(keys)
    if hit:
        if backend == "tenuon":
            _ktn._note_tenuon_run()
        return np.stack(found).reshape(batch + found[0].shape)
    runs = _ktn.tenuon_run_count()
    A = system_matrix(nodes, layout, ground=ground)
    built = "tenuon" if _ktn.tenuon_run_count() > runs else "default"
    if built != backend:
        # Keep the matrix under the backend that assembled it.
        keys = [k[:-1] + (built,) for k in keys]
    copies = [a.copy() for a in A.reshape((-1,) + A.shape[-2:])]
    with _matrix_lock:
        for k, a in zip(keys, copies):
            a.setflags(write=False)
            _matrices[k] = a
            _matrices.move_to_end(k)
        while _matrices and (len(_matrices) > _MATRIX_CACHE_SIZE
                             or sum(a.nbytes for a in _matrices.values()) > _MATRIX_CACHE_BYTES):
            _matrices.popitem(last=False)
    return A


def condition_rows(layout: PanelLayout) -> np.ndarray:
    """Return a 0/1 mask of the node rows that hold a stream-function condition.

    Parameters
    ----------
    layout : PanelLayout
        Index structure.

    Returns
    -------
    np.ndarray
        Mask of shape (N,): 0 at the extrapolation rows of sharp trailing
        edges, 1 elsewhere.
    """
    m = np.ones(layout.n_nodes)
    for sharp, (_, e) in zip(layout.sharp, layout.node_ranges):
        if sharp:
            m[e - 1] = 0.0
    return m


def full_rhs(psi_rhs, layout: PanelLayout, columns: bool = False):
    """Return the full right-hand side from stream-function values at the nodes.

    Parameters
    ----------
    psi_rhs : array
        Right-hand side of the node rows, shape (..., N), or (..., N, k)
        with ``columns=True``.
    layout : PanelLayout
        Index structure.
    columns : bool
        True when ``psi_rhs`` holds k right-hand-side columns.

    Returns
    -------
    array
        Right-hand side with zero extrapolation and Kutta rows, shape
        (..., N + n_bodies) or (..., N + n_bodies, k).
    """
    xp = _xp(psi_rhs)
    mask = condition_rows(layout)
    if xp is not np:
        mask = xp.as_tensor(mask, dtype=psi_rhs.dtype, device=psi_rhs.device)
    if columns:
        z_shape = tuple(psi_rhs.shape[:-2]) + (layout.n_bodies, psi_rhs.shape[-1])
        body = psi_rhs * mask[:, None]
        axis = -2
    else:
        z_shape = tuple(psi_rhs.shape[:-1]) + (layout.n_bodies,)
        body = psi_rhs * mask
        axis = -1
    for sharp, (s, e) in zip(layout.sharp, layout.node_ranges):
        if sharp:
            # Apply the same mean as in system_matrix to every source column.
            if columns:
                body[..., s, :] = 0.5 * (psi_rhs[..., s, :] + psi_rhs[..., e - 1, :])
            else:
                body[..., s] = 0.5 * (psi_rhs[..., s] + psi_rhs[..., e - 1])
    if xp is np:
        return np.concatenate([body, np.zeros(z_shape)], axis)
    return xp.cat([body, xp.zeros(z_shape, dtype=psi_rhs.dtype, device=psi_rhs.device)], axis)


def strip_check(nodes_np: np.ndarray, layout: PanelLayout) -> None:
    """Raise ValueError when a node lies in the outer strip of a source panel of another body.

    The source stream function of a body panel is single-valued only
    outside the strip {eta < 0, 0 < xi < L} on its outer side (see
    :func:`ventorum.panel2d.influence.source_panel_stream_influence`). For a
    single airfoil no node lies there; for several bodies (for example a
    slotted flap below a main element) one may, and then the prescribed
    sources are not supported.

    Parameters
    ----------
    nodes_np : np.ndarray
        Node coordinates, shape (N, 2) [m].
    layout : PanelLayout
        Index structure.
    """
    if layout.n_bodies < 2:
        return
    ps, pe = panel_ends(nodes_np, layout)
    xi, eta, L, _ = compute_panel_local_coordinates_numpy(nodes_np, ps, pe)
    node_body = np.zeros(layout.n_nodes, dtype=int)
    for b, (s, e) in enumerate(layout.node_ranges):
        node_body[s:e] = b
    other = node_body[:, None] != layout.panel_body[None, :]
    bad = other & (eta < -1e-12 * L) & (xi > 0.0) & (xi < L)
    if np.any(bad):
        raise ValueError(
            "A node of one body lies in the outer strip of a source panel of another body; "
            "prescribed source strengths are not supported for this multi-element layout."
        )


# ---------------------------------------------------------------------------
# Inviscid solver
# ---------------------------------------------------------------------------


def _body_list(bodies):
    """Return the bodies as a list."""
    if isinstance(bodies, (np.ndarray, AirfoilShape)) or _is_tensor(bodies):
        return [bodies]
    if isinstance(bodies, (list, tuple)):
        return list(bodies)
    raise TypeError("bodies must be an (N, 2) array, an AirfoilShape or a list of them.")


def _finite_pivot(pivot) -> tuple[float, float]:
    """Return the pivot as two finite coordinates [m], or raise ValueError."""
    try:
        px, py = (float(v) for v in pivot)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pivot must be a point (x, y) of two finite numbers [m], got {pivot!r}.") from exc
    if not (np.isfinite(px) and np.isfinite(py)):
        raise ValueError(f"pivot must be a point (x, y) of two finite numbers [m], got {pivot!r}.")
    return px, py


def place_in_ground_effect(bodies_np, alpha_deg, height, height_reference, pivot):
    """Rotate bodies by alpha about the pivot and place them at the height.

    Parameters
    ----------
    bodies_np : list of np.ndarray
        Body coordinates [m].
    alpha_deg : float
        Angle of attack [deg] (nose up rotates the geometry clockwise).
    height : float
        Height above the ground [m].
    height_reference : {"pivot", "trailing_edge"}
        Point whose height is ``height``: the pivot or the lowest
        trailing-edge point.
    pivot : tuple of float
        Rotation point (x, y) [m].

    Returns
    -------
    list of np.ndarray
        Rotated and placed bodies [m].

    Raises
    ------
    ValueError
        If the angle, the height or the pivot is not finite, the geometry is
        under or touches the ground, or the reference is unknown.
    """
    # A NaN height or pivot passes the ground-contact comparison, so check them first.
    if not (np.isfinite(float(alpha_deg)) and np.isfinite(float(height))):
        raise ValueError(f"alpha_deg and height must be finite, got {alpha_deg!r} and {height!r}.")
    px, py = _finite_pivot(pivot)
    a = np.radians(alpha_deg)
    ca, sa = np.cos(a), np.sin(a)
    rot = []
    for b in bodies_np:
        dx = b[:, 0] - px
        dy = b[:, 1] - py
        rot.append(np.column_stack([px + dx * ca + dy * sa, py - dx * sa + dy * ca]))
    if height_reference == "pivot":
        dy_shift = height - py
    elif height_reference == "trailing_edge":
        dy_shift = height - float(min([b[0, 1] for b in rot] + [b[-1, 1] for b in rot]))
    else:
        raise ValueError(f"Unknown height_reference '{height_reference}'.")
    out = [np.column_stack([b[:, 0], b[:, 1] + dy_shift]) for b in rot]
    for b in out:
        if np.min(b[:, 1]) <= 0.0:
            raise ValueError("Geometry under or touching the ground")
    return out


def _sigma_vector(sigma, n_panels, xp, like=None):
    """Return the source strengths as one vector, or None when absent or zero."""
    if sigma is None:
        return None
    if xp is np:
        v = np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in sigma]) \
            if isinstance(sigma, (list, tuple)) else np.asarray(sigma, dtype=np.float64).ravel()
        if v.size != n_panels:
            raise ValueError(f"sigma must hold {n_panels} panel values, got {v.size}.")
        return None if np.all(v == 0.0) else v
    if isinstance(sigma, (list, tuple)):
        v = xp.cat([xp.as_tensor(s, dtype=like.dtype, device=like.device).reshape(-1) for s in sigma])
    else:
        v = xp.as_tensor(sigma, dtype=like.dtype, device=like.device).reshape(-1)
    if v.numel() != n_panels:
        raise ValueError(f"sigma must hold {n_panels} panel values, got {v.numel()}.")
    return None if not bool(xp.any(v != 0.0)) else v


def _loads(xp, gamma, nodes, nodes_ref, layout, chord_ref, x_ref, alpha_rad, ground, lift_only=False):
    """Return Cl_circulation, Cl_pressure, Cd_pressure, Cm, circulation per body and Cp.

    ``gamma`` has shape (..., N). ``nodes`` are the solved coordinates,
    ``nodes_ref`` the body-frame coordinates before rotation (moment).
    With ``lift_only`` return only (Cl_circulation, Cl_pressure), from the
    same expressions.
    """
    ps, pe = panel_ends(nodes, layout)
    i1 = layout.idx1 if xp is np else xp.as_tensor(layout.idx1, device=gamma.device)
    i2 = layout.idx2 if xp is np else xp.as_tensor(layout.idx2, device=gamma.device)
    g1 = gamma[..., i1]
    g2 = gamma[..., i2]
    dx = pe[..., 0] - ps[..., 0]
    dy = pe[..., 1] - ps[..., 1]
    lens = (dx * dx + dy * dy) ** 0.5
    dcirc = 0.5 * (g1 + g2) * lens
    for b, p in enumerate(layout.te_panel):
        if p >= 0:
            s_, e_ = layout.node_ranges[b]
            dcirc[..., p] = layout.te_kv[b] * (gamma[..., s_] - gamma[..., e_ - 1]) * lens[..., p]
    pb = np.zeros((layout.n_panels, layout.n_bodies))
    pb[np.arange(layout.n_panels), layout.panel_body] = 1.0
    if xp is not np:
        pb = xp.as_tensor(pb, dtype=gamma.dtype, device=gamma.device)
    circ = dcirc @ pb
    cl = 2.0 * circ.sum(-1) / chord_ref
    # Panel mean of Cp = 1 - gamma^2 for gamma linear on the panel (exact
    # integral of the pressure of the linear-vorticity solution).
    cpp = 1.0 - (g1 * g1 + g1 * g2 + g2 * g2) / 3.0
    # The trailing-edge gap panel is not a wall (it carries the gap sheets);
    # its pressure is not integrated.
    wall = np.ones(layout.n_panels)
    for p in layout.te_panel:
        if p >= 0:
            wall[p] = 0.0
    if xp is not np:
        wall = xp.as_tensor(wall, dtype=gamma.dtype, device=gamma.device)
    cpp = cpp * wall
    fx = -cpp * dy
    fy = cpp * dx
    sx = fx.sum(-1) / chord_ref
    sy = fy.sum(-1) / chord_ref
    if ground:
        cl_p, cd_p = sy, sx
    else:
        ca, sa = xp.cos(alpha_rad), xp.sin(alpha_rad)
        cl_p = sy * ca - sx * sa
        cd_p = sy * sa + sx * ca
    if lift_only:
        return cl, cl_p
    cp = 1.0 - gamma * gamma
    qs, qe = panel_ends(nodes_ref, layout)
    rdx = qe[..., 0] - qs[..., 0]
    rdy = qe[..., 1] - qs[..., 1]
    xm = 0.5 * (qs[..., 0] + qe[..., 0])
    ym = 0.5 * (qs[..., 1] + qe[..., 1])
    rfx = -cpp * rdy
    rfy = cpp * rdx
    cm = (-(xm - x_ref[0]) * rfy + (ym - x_ref[1]) * rfx).sum(-1) / chord_ref**2
    return cl, cl_p, cd_p, cm, circ, cp


def solve_inviscid(
    bodies,
    alpha_deg,
    *,
    height: float | None = None,
    height_reference: str = "pivot",
    pivot: tuple[float, float] | None = None,
    sigma=None,
    x_ref: tuple[float, float] | None = None,
    chord_ref: float | None = None,
    moment_ref: tuple[float, float] | None = None,
    backend: str = "numpy",
    device=None,
    dtype=None,
) -> Panel2DResult:
    """Solve 2D inviscid flow over one or more bodies, with ground effect.

    Parameters
    ----------
    bodies : np.ndarray, torch.Tensor, AirfoilShape, or list of them
        One or more bodies, each an (N, 2) array in Selig order [m] or an
        :class:`ventorum.airfoil.AirfoilShape`. The reference geometry of
        body 0 (:func:`section_reference`) gives the default reference
        chord, moment reference point and pivot; a shape with a deflected
        plain flap holds the geometry of the section before the
        deflection (:meth:`ventorum.airfoil.AirfoilShape.with_flap`).
    alpha_deg : float, list of float, np.ndarray, or torch.Tensor
        Angle of attack [deg].
    height : float, optional
        Height above flat ground at y = 0 [m]. None solves in free air.
    height_reference : {"pivot", "trailing_edge"}, optional
        Height reference point. Default "pivot".
    pivot : tuple of float, optional
        Pivot point (x, y) [m] for the geometry rotation. Default: the
        quarter-chord point on the chord line of the reference geometry of
        body 0 (see :func:`reference_point`). An explicit ``moment_ref``
        does not move it.
    sigma : array or list of arrays, optional
        Prescribed constant source strengths of all panels (over the
        free-stream speed) [-], in panel order (a blunt trailing edge adds
        one panel per body, last). Default None (zero). Sources change only
        the right-hand side.
    x_ref : tuple of float, optional
        Former name of ``moment_ref``, kept as an alias: give one of them
        (both only when they are equal).
    chord_ref : float, optional
        Reference chord [m] of the coefficients, positive. It wins over
        the reference geometry. Default: the reference chord of body 0
        (see :func:`section_reference`): the chord of the section before
        the deflection for a flapped shape, as in thin-airfoil theory
        (Glauert 1927); else the chord of body 0 as given (distance from
        the leading edge to the trailing-edge midpoint, see
        :func:`section_chord`). A flapped section given as an array has a
        shorter chord than the undeflected section: give ``chord_ref``,
        or give the flapped shape.
    moment_ref : tuple of float, optional
        Moment reference point (x, y) [m] in the body-0 frame before
        rotation. It wins over the reference geometry. Default: the
        quarter-chord point on the chord line of the reference geometry
        of body 0, 0.25 of the way from its leading edge to its
        trailing-edge midpoint (see :func:`reference_point`).
    backend : {"numpy", "torch"}, optional
        Computational backend. Default "numpy".
    device : str or torch.device, optional
        Torch device ("cpu" or "cuda").
    dtype : torch.dtype, optional
        Torch data type. Default float64.

    Returns
    -------
    Panel2DResult
        Aerodynamic results and node distributions.

    Raises
    ------
    ValueError
        If the backend is unknown, an angle, the height or the ground pivot
        is not finite, ``chord_ref`` is not positive and finite,
        ``moment_ref`` (or ``x_ref``) is not a point of two finite numbers,
        or ``x_ref`` and ``moment_ref`` differ. Also if a body does not have
        positive signed area in Selig order or has a zero-length panel.
    """
    _ktn.reset_tenuon_run()
    result = _solve_inviscid(
        bodies, alpha_deg, height=height, height_reference=height_reference, pivot=pivot,
        sigma=sigma, x_ref=x_ref, chord_ref=chord_ref, moment_ref=moment_ref,
        backend=backend, device=device, dtype=dtype,
    )
    if _ktn.consume_tenuon_run():
        result.details["dispatch"] = {"backend": "tenuon"}
    return result


_LU_RUNTIME_ERROR_MARKERS = (
    "pivots given to lu_solve",
    "lu_factor",
    "lu_solve",
    "singular",
    "diagonal element",
)


def _is_linear_algebra_runtime_error(exc: RuntimeError) -> bool:
    """Return True when a torch ``RuntimeError`` reports a linear-algebra failure, not a device error.

    The oneMKL LU solve and the torch LAPACK wrappers can raise a plain
    ``RuntimeError`` beside ``torch.linalg.LinAlgError``. A device error,
    such as a CUDA out-of-memory error, does not name a linear-algebra or
    pivot failure. Its type must stay unchanged so that the callers can
    fall back to host memory.

    Parameters
    ----------
    exc : RuntimeError
        Exception from a linear solve.

    Returns
    -------
    bool
        True when the message names a linear-algebra or pivot failure.
    """
    text = str(exc).lower()
    return any(marker in text for marker in _LU_RUNTIME_ERROR_MARKERS)


def _torch_checked_solve(A, rhs, name: str):
    """Solve ``A X = rhs`` with torch under the one-thread CPU LU context.

    A near-singular matrix can make the LU factorization of oneMKL return
    an invalid pivot, and its ``lu_solve`` then raises an unclear error
    ("Pivots given to lu_solve must all be greater or equal to 1"); torch
    can also raise a linear-algebra error for a singular matrix. Such a
    linear-algebra failure is turned into a ``numpy.linalg.LinAlgError``
    that names the matrix; a diagnostic factorization states the invalid
    pivot, the zero diagonal or its own linear-algebra error. Any other
    runtime error, for example a CUDA out-of-memory error or another device
    error, passes through unchanged so that the memory fallback of the
    callers can see it. The method and the precision do not change, and a
    solve with valid pivots keeps the bits of ``torch.linalg.solve``.

    Parameters
    ----------
    A : torch.Tensor
        Matrix, shape (..., n, n).
    rhs : torch.Tensor
        Right-hand side, shape (..., n) or (..., n, k).
    name : str
        Name of the matrix in the error message.

    Returns
    -------
    torch.Tensor
        Solution, the shape of ``rhs``.
    """
    import torch

    from ventorum.gpu import linalg
    from ventorum.utils.parallel import _panel2d_lu

    def linear_solve_error(exc):
        """Return the LinAlgError of a linear-algebra failure, with the diagnostic LU factorization."""
        detail = ""
        try:
            factor, pivots = linalg.lu_factor(A)
        except RuntimeError as diag_exc:
            if not isinstance(diag_exc, torch.linalg.LinAlgError) and not _is_linear_algebra_runtime_error(diag_exc):
                raise
            detail = f" Diagnostic LU factorization: {diag_exc}"
        else:
            try:
                check_lu_pivots(factor.detach().cpu().numpy(), pivots.detach().cpu().numpy(), name, base=1)
            except np.linalg.LinAlgError as bad:
                detail = f" {bad}"
        return np.linalg.LinAlgError(f"The linear solve of {name} failed ({exc}).{detail}")

    ctx = _panel2d_lu() if A.device.type == "cpu" else contextlib.nullcontext()
    with ctx:
        try:
            return linalg.solve(A, rhs)
        except torch.linalg.LinAlgError as exc:
            raise linear_solve_error(exc) from exc
        except RuntimeError as exc:
            if not _is_linear_algebra_runtime_error(exc):
                raise
            raise linear_solve_error(exc) from exc


def _solve_inviscid(bodies, alpha_deg, *, height=None, height_reference="pivot", pivot=None,
                    sigma=None, x_ref=None, chord_ref=None, moment_ref=None,
                    backend="numpy", device=None, dtype=None, _allow_clockwise=False, _lift_only=False):
    """Solve after input checks; allow clockwise image bodies only for internal checks.

    With ``_lift_only`` return only the arrays (Cl_circulation, Cl_pressure)
    of the angles [-], from the same expressions as the full result (for the
    zero-lift probe of the viscous solver).
    """
    if backend not in ("numpy", "torch"):
        raise ValueError(f"Unknown backend '{backend}'. Supported backends: 'numpy', 'torch'.")
    blist = _body_list(bodies)
    bodies_np = [_as_numpy(b) for b in blist]
    layout = panel_layout(bodies_np, _allow_clockwise=_allow_clockwise)
    bodies_np = close_sharp_edges(bodies_np, layout)
    moment_ref = _moment_alias(x_ref, moment_ref)
    chord_ref, x_ref, quarter = resolve_reference(blist[0], chord_ref, moment_ref)
    if pivot is None:
        pivot = quarter
    is_scalar = np.ndim(alpha_deg) == 0 if not _is_tensor(alpha_deg) else alpha_deg.ndim == 0
    alphas = np.atleast_1d(np.asarray(
        alpha_deg.detach().cpu().numpy() if _is_tensor(alpha_deg) else alpha_deg, dtype=np.float64))
    # A NaN or infinite input has no physical solution; refuse it before assembly.
    if not np.all(np.isfinite(alphas)):
        raise ValueError(f"alpha_deg must be finite, got {alpha_deg!r}.")
    ground = height is not None
    if ground and not np.isfinite(float(height)):
        raise ValueError(f"height must be a finite length, got {height!r}.")
    if ground:
        pivot = _finite_pivot(pivot)
    nodes_ref = np.vstack(bodies_np)
    if ground:
        placed = [np.vstack(place_in_ground_effect(bodies_np, a, height, height_reference, pivot))
                  for a in alphas]
        nodes_np = np.stack(placed)
    else:
        nodes_np = nodes_ref[None]
    if sigma is not None and layout.n_bodies > 1:
        for k in range(nodes_np.shape[0]):
            strip_check(nodes_np[k], layout)

    if backend == "numpy":
        xp = np
        nodes = nodes_np
        ref = nodes_ref
        sig = _sigma_vector(sigma, layout.n_panels, np)
    else:
        import torch

        xp = torch
        if device is None:
            device = "cpu"
        if dtype is None:
            dtype = xp.float64
        nodes = xp.as_tensor(nodes_np, dtype=dtype, device=device)
        ref = xp.as_tensor(nodes_ref, dtype=dtype, device=device)
        sig = _sigma_vector(sigma, layout.n_panels, xp, like=nodes)
    nn = layout.n_nodes
    if not ground:
        A = _cached_system_matrix(nodes[0], layout)
        rhs = xp.stack([-nodes[0, :, 1], nodes[0, :, 0]], -1)
        if sig is not None:
            src = body_source_stream_matrix(nodes[0], layout) @ sig
            rhs = xp.concatenate([rhs, -src[:, None]], -1) if xp is np else xp.cat([rhs, -src[:, None]], -1)
        rhs = full_rhs(rhs, layout, columns=True)
        if xp is np:
            lu = scipy.linalg.lu_factor(A)
            check_lu_pivots(lu[0], lu[1], f"the free-air inviscid influence matrix ({nn + layout.n_bodies} nodes)",
                            base=0)
            sol = scipy.linalg.lu_solve(lu, rhs)
        else:
            sol = _torch_checked_solve(A, rhs, f"the free-air inviscid influence matrix ({nn + layout.n_bodies} nodes)")
        a_rad = np.radians(alphas)
        if xp is np:
            ca, sa = np.cos(a_rad), np.sin(a_rad)
        else:
            a_t = xp.as_tensor(a_rad, dtype=nodes.dtype, device=nodes.device)
            ca, sa = xp.cos(a_t), xp.sin(a_t)
        sols = ca[:, None] * sol[None, :, 0] + sa[:, None] * sol[None, :, 1]
        if sig is not None:
            sols = sols + sol[None, :, 2]
        gamma = sols[:, :nn]
        alpha_r = ca * 0.0 + (a_rad if xp is np else a_t)
        if _lift_only:
            return _loads(xp, gamma, nodes[0], ref, layout, chord_ref, x_ref, alpha_r, False, lift_only=True)
        cl, clp, cdp, cm, circ, cp = _loads(xp, gamma, nodes[0], ref, layout, chord_ref, x_ref, alpha_r, False)
        coords_out = [nodes_ref[s:e] for s, e in layout.node_ranges] if xp is np else \
            [ref[s:e] for s, e in layout.node_ranges]
        coords_out = coords_out[0] if layout.n_bodies == 1 else coords_out
        coords_per_alpha = None
    else:
        A = _cached_system_matrix(nodes, layout, ground=True)
        psi = -nodes[..., 1]
        if sig is not None:
            psi = psi - body_source_stream_matrix(nodes, layout, ground=True) @ sig
        rhs = full_rhs(psi, layout)
        if xp is np:
            sol = np.linalg.solve(A, rhs[..., None])[..., 0]
        else:
            sol = _torch_checked_solve(A, rhs.unsqueeze(-1),
                                       f"the ground-effect inviscid influence matrix ({nn + layout.n_bodies} nodes)"
                                       ).squeeze(-1)
        gamma = sol[:, :nn]
        if _lift_only:
            return _loads(xp, gamma, nodes, ref, layout, chord_ref, x_ref, None, True, lift_only=True)
        cl, clp, cdp, cm, circ, cp = _loads(xp, gamma, nodes, ref, layout, chord_ref, x_ref, None, True)
        coords_per_alpha = [[nodes[k, s:e] for s, e in layout.node_ranges] for k in range(len(alphas))]
        coords_per_alpha = [c[0] if layout.n_bodies == 1 else c for c in coords_per_alpha]
        coords_out = coords_per_alpha
    return _pack(xp, alphas, is_scalar, layout, cl, clp, cdp, cm, circ, cp, gamma,
                 coords_out if not ground else coords_per_alpha, ground)


def _pack(xp, alphas, is_scalar, layout, cl, clp, cdp, cm, circ, cp, gamma, coords, ground):
    """Return the Panel2DResult of a solve."""
    nb = layout.n_bodies

    def split(arr, k=None):
        a = arr if k is None else arr[k]
        if nb == 1:
            return a
        return [a[..., s:e] for s, e in layout.node_ranges]

    if xp is np:
        def num(v):
            return float(v)
    else:
        def num(v):
            return v
    if is_scalar:
        circ0 = circ[0] if nb > 1 else (float(circ[0, 0]) if xp is np else circ[0, 0])
        return Panel2DResult(
            alpha=float(alphas[0]) if xp is np else xp.as_tensor(alphas[0], dtype=gamma.dtype,
                                                                     device=gamma.device),
            Cl=num(clp[0]),
            Cl_circulation=num(cl[0]),
            Cl_pressure=num(clp[0]),
            Cd_pressure=num(cdp[0]),
            Cm=num(cm[0]),
            Cp=split(cp, 0),
            ue=split(gamma, 0),
            gamma=split(gamma, 0),
            coordinates=coords[0] if ground else coords,
            circulation=circ0,
        )
    alpha_out = alphas if xp is np else xp.as_tensor(alphas, dtype=gamma.dtype, device=gamma.device)
    return Panel2DResult(
        alpha=alpha_out,
        Cl=clp,
        Cl_circulation=cl,
        Cl_pressure=clp,
        Cd_pressure=cdp,
        Cm=cm,
        Cp=split(cp),
        ue=split(gamma),
        gamma=split(gamma),
        coordinates=coords,
        circulation=circ if nb > 1 else circ[:, 0],
    )


# The assembly functions and the influence constants as defined here; the
# matrix cache is not used when one of them is replaced or changed.
_ASSEMBLY = _assembly_functions()
_ASSEMBLY_CONSTANTS = _assembly_constants()
