# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Adjoint gradients of the vortex lattice and the linear and nonlinear lifting lines.

Discrete adjoint: residual R(G, x) = A(x) G - b(x) for the linear solvers.
The circulation G comes from the normal production solve. A separate solve
of the reference matrix gives all adjoint vectors: A^T lambda_j = df_j/dG.
All adjoint right-hand sides share one factorization. The total
derivative is the gradient of the Lagrangian f_j(G*, x) - lambda_j . R(G*, x)
at the fixed converged G* (Martins and Hwang 2013; Martins and Ning 2021,
ch. 6). No automatic differentiation runs through the solve. The nonlinear
lifting line couples its strips as Phillips and Snyder (2000) do. Its
residual is nonlinear in G (:mod:`ventorum.aero.section_speed`), and its
adjoint uses the Newton Jacobian dR/dG at the converged state.

References
----------
* J. R. R. A. Martins and J. T. Hwang, "Review and unification of methods
  for computing derivatives of multidisciplinary computational models",
  AIAA Journal 51(11), 2013, pp. 2582-2599.
* J. R. R. A. Martins and A. Ning, "Engineering Design Optimization",
  Cambridge University Press, 2021, ch. 6.
* W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's classic
  lifting-line theory", Journal of Aircraft 37(4), 2000, pp. 662-670.
* H. Glauert, "The Elements of Aerofoil and Airscrew Theory", Cambridge
  University Press, 1926: the thin-airfoil flap effectiveness.
* W. Oettli and W. Prager, "Compatibility of approximate solution of linear
  equations with given error bounds for coefficients and right-hand sides",
  Numerische Mathematik 6, 1964, pp. 405-409: the componentwise backward
  error of the residual check.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ventorum.aero.joint_legs import leg_rule_pairs
from ventorum.sensitivity.errors import GradientScopeError  # noqa: F401 (re-export)
from ventorum.sensitivity.reference import TorchReference, joint_core_layout, require_torch
from ventorum.core.datatypes import SolverSettings as _SolverSettings

SCALAR_OUTPUTS = ("CL", "CY", "CDi", "CDp", "CD", "Cl", "Cm", "Cn")
VECTOR_OUTPUTS = ("strip_force", "section_cl")
ALL_OUTPUTS = SCALAR_OUTPUTS + VECTOR_OUTPUTS
SCALAR_INPUTS = ("alpha", "beta", "V_inf", "rho", "h", "phi", "p", "q", "r", "mach")
RATE_INPUTS = ("p", "q", "r")
ALL_WRT = ("nodes", "alpha", "beta", "V_inf", "rho", "h", "phi", "sections", "reference",
           "planform", "controls", "p", "q", "r", "mach")

# Inputs that keep a symmetric state symmetric (no beta, phi, roll or yaw
# rate, section or reference-point change that breaks the y = 0 symmetry).
# The pitch rate q keeps the symmetry. The node inputs of a symmetric
# surface are the nodes of its defining half, mirrored to the other half,
# so they keep the symmetry too when every surface is symmetric; the control
# inputs keep it when every control is symmetric (see _adjoint_use_symmetry).
_SYMMETRIC_WRT = ("alpha", "V_inf", "rho", "h", "q", "mach")
_SYMMETRIC_NODE_WRT = _SYMMETRIC_WRT + ("nodes",)
# Outputs that keep a symmetric state symmetric (longitudinal only).
_SYMMETRIC_OUTPUTS = ("CL", "CDi", "CDp", "CD", "Cm")


CPU_KERNELS_FLOAT64_NOTE = (
    "The CPU VJP kernels evaluate the O(n^2) pairs in float64 arithmetic, but from the float32 "
    "inputs of the reference copy, and return float32 values; the O(n) parts and the adjoint solve "
    "use float32. The gradients therefore have float32 accuracy (the float32 floor 1e-3 applies), "
    "as on the GPU.")


def _cpu_kernels_in_float64(partials: str) -> bool:
    """Return True when *partials* of a float32 gradient names a CPU VJP kernel (it evaluates each pair in float64).

    Parameters
    ----------
    partials : str
        Path and backend of the partials, ``"<path>:<backend>"``.
    """
    path, _, backend = partials.partition(":")
    # Float32 partials name Tenuon only on the CPU: its GPU VJP kernels run in float64 only.
    return path == "kernels" and backend in ("numba", "cython", "tenuon", "numpy")


def _gradient_device(result: Any) -> str:
    """Return the torch device of the gradient computation.

    The gradients run on the device of the production solve: the device
    selection of :mod:`ventorum.gpu` (setting ``"auto"``, ``"cpu"`` or
    ``"gpu"``, and the size rule of ``"auto"``) decides it for the solve,
    and the gradients follow it.
    """
    require_torch()
    import torch

    if str(result.details.get("device", "cpu")) == "gpu" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _gradient_precision() -> str:
    """Return the precision of the gradient partials and the adjoint solve."""
    from ventorum import gpu

    precision = gpu.get_precision()
    return precision if precision in ("float32", "float64") else "float32"


def _torch_dtype(precision: str):  # type: ignore[no-untyped-def]
    """Return the torch dtype of *precision*."""
    import torch

    return torch.float64 if precision == "float64" else torch.float32


def _adjoint_use_symmetry(production_symmetric: bool, wrt: tuple[str, ...],
                          outputs: tuple[str, ...], surfaces_symmetric: bool = False,
                          controls_symmetric: bool = False) -> bool:
    """Return True when the folded symmetric system gives the exact adjoint.

    The fold constrains the circulation to the symmetric subspace, so it is
    exact only when the case is symmetric and every requested input and
    output is symmetric (no beta, phi, roll rate p, yaw rate r, section or
    reference change, no lateral output). The node inputs are symmetric
    when every surface is symmetric (*surfaces_symmetric*): the inputs are
    the nodes of the defining half, and the other half is their mirror
    image. The control inputs are symmetric when every control is symmetric
    (*controls_symmetric*); an antisymmetric control (an aileron) moves the
    two halves in opposite directions. Else the full system is used.
    """
    if not production_symmetric:
        return False
    allowed = _SYMMETRIC_NODE_WRT if surfaces_symmetric else _SYMMETRIC_WRT
    if controls_symmetric:
        allowed = allowed + ("controls",)
    if any(w not in allowed for w in wrt):
        return False
    return all(o in _SYMMETRIC_OUTPUTS for o in outputs)


def _check_names(outputs: Any, wrt: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Check output and input names; return them as tuples."""
    outs = tuple(outputs)
    ins = tuple(wrt)
    if not outs:
        raise ValueError(f"No output requested; use one or more of {list(ALL_OUTPUTS)}.")
    if not ins:
        raise ValueError(f"No input requested; use one or more of {list(ALL_WRT)}.")
    for o in outs:
        if o not in ALL_OUTPUTS:
            raise ValueError(f"Unknown output {o!r}; use one of {list(ALL_OUTPUTS)}.")
    for w in ins:
        if w not in ALL_WRT:
            raise ValueError(f"Unknown input {w!r}; use one of {list(ALL_WRT)}.")
    return outs, ins


def _refuse_asymmetric_seed(settings: Any) -> None:
    """Raise GradientScopeError when settings carry a nonzero asymmetric seed.

    A seeded solve starts from an asymmetric state and can converge to
    another solution branch. The adjoint differentiates the unseeded
    converged state, so it refuses a nonzero ``asymmetric_seed``.
    """
    seed = getattr(settings, "asymmetric_seed", 0.0)
    if seed is None:
        return
    if float(seed) != 0.0:
        raise GradientScopeError(
            "Adjoint gradients do not support a nonzero asymmetric_seed. A seeded solve "
            "selects a start state and can converge to another solution branch, while the "
            "adjoint differentiates the unseeded converged state. Set asymmetric_seed to 0, "
            "or use differences of the production solve on the seeded state.")


def _refuse_configuration(ac: Any, condition: Any, settings: Any, canonical: str,
                          wrt: tuple[str, ...] = ()) -> None:
    """Raise GradientScopeError for configurations that the adjoint gradients do not cover.

    The Fourier solver is refused (closed form: central differences are the
    method there). The 3D panel solver is refused before its solve: the
    adjoint covers only the lattice solvers (``"vlm"``, ``"linear"`` and
    ``"nonlinear"``). The ``"h"`` input needs a height in the condition
    (ground effect). The planform input needs linear airfoils: the planform
    chain interpolates the linear section properties of the sections.
    The section input (``"sections"``: a0, alpha_L0, Cd0 and Cm0 of every
    strip) is refused when a surface has a tabulated airfoil: on the
    strips of a tabulated polar some of these values do not enter the
    result, so their derivatives would be zeros without a meaning. The
    input names all four values of every surface, so one tabulated
    surface refuses it also on an aircraft with other, linear surfaces;
    the other inputs stay available. A nonlinear lifting-line solve that
    did not converge is refused after the solve (see :func:`_prepare_case`).
    The compressibility correction (mach > 0) is supported only for the
    vortex lattice in free air; ground effect and the lifting lines keep
    refusing it. The ``"mach"`` input needs a Mach number in the condition.
    The planform input is refused when a chordwise control of the vortex
    lattice is deflected: the width of the control joins (see
    :class:`ventorum.geometry.controls.ControlJoinField`) follows the
    planform, and the gradient chain keeps it fixed. At zero deflection the
    join does not move a point, so the planform input stays available.
    With slender bodies, only the flight-condition inputs and the nodes are
    available. :func:`_refuse_body_nodes` also refuses the node gradients of
    the outputs that contain the load of the bodies in the field of the
    surfaces.
    """
    from ventorum.core.datatypes import TabulatedAirfoil

    if ac.bodies and any(key not in (*SCALAR_INPUTS, "nodes") for key in wrt):
        raise GradientScopeError(
            "Adjoint gradients with slender bodies support flight conditions and lifting-surface nodes only.")

    names = [surface.name for surface in ac.surfaces]
    if len(set(names)) != len(names):
        raise GradientScopeError(
            "Adjoint gradients require unique surface names. The geometry has repeated surface "
            "names, but the node and planform inputs and results use surface names as keys. "
            "Give each surface a unique name before the gradient call.")
    mach = getattr(condition, "mach", None)
    mach_on = mach is not None and float(mach) > 0.0
    if "mach" in wrt and mach is None:
        raise GradientScopeError(
            "Input 'mach' needs a Mach number in the flight condition "
            "(FlightCondition mach); the condition has mach=None.")
    if mach_on:
        if canonical != "vlm":
            raise GradientScopeError(
                f"Adjoint gradients are not supported with compressibility correction "
                f"(mach > 0) for solver '{canonical}'. Use solver_type 'vlm'.")
        if getattr(condition, "h", None) is not None:
            raise GradientScopeError(
                "Adjoint gradients are not supported with compressibility correction "
                "(mach > 0) in ground effect.")
    if canonical == "fourier":
        raise GradientScopeError(
            "The Fourier solver has no adjoint gradients (closed form): use central differences "
            "of the production solve, or solver_type 'vlm', 'linear' or 'nonlinear'.")
    if canonical == "panel3d":
        raise GradientScopeError(
            "The 3D panel solver has no vector-Jacobian product (gradient_vjp): its adjoint "
            "covers the scalar outputs of gradients() only. Use ventorum.gradients for "
            "CL, CY, CDi, CD, Cl, Cm and Cn, or solver_type 'vlm', 'linear' or 'nonlinear'.")
    if canonical not in ("vlm", "linear", "nonlinear"):
        raise GradientScopeError(
            f"Solver '{canonical}' has no adjoint gradients: the adjoint covers the lattice solvers "
            "only. Use central differences of the production solve, or solver_type 'vlm', "
            "'linear' or 'nonlinear'.")
    if "h" in wrt and getattr(condition, "h", None) is None:
        raise GradientScopeError(
            "Input 'h' needs a height in the flight condition (FlightCondition h [m], ground "
            "effect); the condition has h=None.")
    lattice_mean_line = canonical == "vlm" and getattr(settings, "n_chord", None) != 1
    shapes_given = lattice_mean_line and any(_uses_mean_line(surf) for surf in ac.surfaces)
    if "sections" in wrt:
        if shapes_given:
            raise GradientScopeError(
                "Input 'sections' includes alpha_L0. A given mean line sets the VLM boundary condition, "
                "so its alpha_L0 is not an independent section input. "
                "Remove 'sections' from wrt.")
        tab = [surf.name for surf in ac.surfaces
               if any(isinstance(sec.airfoil, TabulatedAirfoil) for sec in surf.sections)]
        if tab:
            if canonical == "nonlinear":
                why = ("the nonlinear lifting line takes the lift, the drag and the moment of these "
                       "strips from the tables, so a0, alpha_L0, Cd0 and Cm0 do not enter the result")
            else:
                why = ("the linear solvers take the profile drag and the moment of these strips "
                       "from the tables, so Cd0 and Cm0 do not enter the result, and a0 and "
                       "alpha_L0 are a fit of the table, not inputs of the airfoil")
            raise GradientScopeError(
                f"Input 'sections' is not available for the tabulated airfoils of surface(s) "
                f"{tab}: {why}. Their derivatives would be zeros without a meaning. Remove "
                "'sections' from wrt, use linear airfoils for section gradients, or change the "
                "table data and use differences of the production solve.")
    if "planform" in wrt and lattice_mean_line:
        deflected = [(surf.name, c.name) for surf in ac.surfaces for c in getattr(surf, "controls", [])
                     if c.deflection != 0.0]
        if deflected:
            raise GradientScopeError(
                f"Input 'planform' is not available with the deflected chordwise controls {deflected}. "
                "The join at each side edge of a chordwise control (0.2 local chords) has a width that "
                "changes with the planform, and the gradient chain keeps that width fixed, so the "
                "planform derivative would miss a term. No partial gradient is returned. Use "
                "differences of the production solve, or the planform gradient at zero deflection. "
                "The other inputs (nodes, sections, controls) stay available.")
    if "planform" in wrt:
        for surf in ac.surfaces:
            for sec in surf.sections:
                if isinstance(sec.airfoil, TabulatedAirfoil):
                    raise GradientScopeError(
                        f"Surface {surf.name!r} has a tabulated airfoil: the planform input needs "
                        "linear airfoils (the planform chain interpolates their linear section "
                        "properties). Use wrt='nodes' or 'sections' for tabulated airfoils.")



def _refuse_body_nodes(lattice: Any, beta: float, wrt: tuple[str, ...], outputs: tuple[str, ...], axes: str) -> None:
    """Raise GradientScopeError for a node derivative of the load that a surface induces on a body.

    The nodes move the vortices and their skin points, so the coefficients
    of this load change (:mod:`ventorum.bodies.induced`). The adjoint keeps
    them fixed: it has no derivative of the coefficients with the nodes. The
    load is a part of ``Cm``. It is also a part of ``CL`` if a surface
    clears a body, if a fin crosses it beside its axis or if an end of the
    body is inside the chord of a surface, and of the rolling moment in wind
    axes with sideslip *beta* [rad]. All other outputs keep their node
    gradients.
    """
    model = lattice.geom_cache.get("body_model")
    if model is None or "nodes" not in wrt:
        return
    parts = ["Cm"]
    if any(outer.pushes.any() for outer in model.field.outer):
        parts.append("CL")
    if axes == "wind" and beta != 0.0:
        parts.append("Cl")
    refused = [name for name in outputs if name in parts]
    if refused:
        available = [name for name in ALL_OUTPUTS if name not in parts]
        raise GradientScopeError(
            f"The gradients of {refused} with respect to the surface nodes are not available with slender bodies. "
            "These outputs contain the load of each body in the field of the lifting surfaces, and the adjoint "
            f"has no derivative of this load with the nodes. The input 'nodes' works for the outputs {available}. "
            "The flight-condition inputs work for all outputs. Use separate calls for the two input groups, or "
            "central differences of the production solve.")


def _uses_mean_line(surf) -> bool:
    """Return True if all sections give a shape, including a flat mean line."""
    return bool(surf.sections) and all(sec.shape is not None for sec in surf.sections)

# Relative tolerance (to the smallest chordwise panel fraction of the strip)
# within which a recovered chordwise fraction is the same node as a
# production fraction. The recovery from the panel lengths has an error of
# a few units of round-off (about 1e-15).
_XI_NODE_RTOL = 1e-6


def _recover_xi(lattice: Any, aircraft: Any = None) -> np.ndarray:
    """Return the chordwise fractions (n_strips, n_chord + 1) of the lattice.

    Use the fitted grid of the builder when available. For a lattice
    without stored fractions, sum the panel lengths divided by the chord
    and recover the original spacing where it agrees to round-off.

    Parameters
    ----------
    lattice : VortexLattice
        Production lattice.
    aircraft : Aircraft or None
        Aircraft of the lattice (for the hinge nodes of the controls).

    Returns
    -------
    numpy.ndarray
        Chordwise fractions [-] of the panel edges, 0 at the leading edge
        and 1 at the trailing edge.
    """
    from ventorum.geometry.lattice import _chordwise_fractions

    cache = lattice.geom_cache
    fitted = cache.get("flap_field", {}).get("strip_xi", cache.get("strip_xi"))
    if fitted is not None:
        return fitted.copy()

    n_s = int(lattice.n_strips)
    n_c = int(lattice.n_chord)
    chord = np.asarray(lattice.chord, dtype=float)
    length = np.asarray(lattice.panel_length, dtype=float).reshape(n_s, n_c)
    d = length / np.where(chord > 0.0, chord, 1.0)[:, None]
    xi = np.zeros((n_s, n_c + 1))
    xi[:, 1:] = np.cumsum(d, axis=1)
    xi[:, -1] = 1.0
    hinge: list[float | None] = [None] * n_s
    if aircraft is not None and str(lattice.collocation) == "vlm" and n_c >= 2:
        for k, v in enumerate(_strip_controls(aircraft, lattice)):
            if v is not None and v[1] is not None:
                hinge[k] = float(v[1])
        # A join outside its control has that control's hinge node too.
        # A neutral neighbour retains its own chordwise nodes, even when
        # the seal turns them about the active hinge.
        field = lattice.geom_cache.get("flap_field")
        if field is not None:
            for k in np.flatnonzero(np.isfinite(field["hinge"])):
                if hinge[int(k)] is None:
                    hinge[int(k)] = float(field["hinge"][k])
    # Test the uniform base first, then the cosine base. One pass per base
    # treats all strips together, with the candidates and the tolerance test
    # of each strip unchanged: a strip takes the first base that matches its
    # recovered fractions.
    has_hinge = np.array([v is not None for v in hinge], dtype=bool) & (n_c >= 2)
    hinge_rows = np.flatnonzero(has_hinge)
    hinge_val = np.array([hinge[int(k)] for k in hinge_rows], dtype=float)
    out = xi.copy()
    open_rows = np.ones(n_s, dtype=bool)
    for base in (_chordwise_fractions(n_c, "uniform"), _chordwise_fractions(n_c, "cosine")):
        cand = np.repeat(base[None, :], n_s, axis=0)
        if hinge_rows.size:
            kh = 1 + np.argmin(np.abs(base[None, 1:n_c] - hinge_val[:, None]), axis=1)
            cand[hinge_rows, kh] = hinge_val
        tol = _XI_NODE_RTOL * np.min(np.diff(cand, axis=1), axis=1)
        dev = np.max(np.abs(cand - xi), axis=1)
        hit = open_rows & (tol > 0.0) & (dev <= tol)
        out[hit] = cand[hit]
        open_rows &= ~hit
    return out


def control_names(aircraft: Any) -> list[str]:
    """Return the sorted unique control names of *aircraft* (the keys of the ``"controls"`` input)."""
    return sorted({c.name for s in aircraft.surfaces for c in getattr(s, "controls", [])})


def _strip_controls(aircraft: Any, lattice: Any) -> list[tuple[Any, float | None] | None]:
    """Return per strip the control of the strip and its effective hinge fraction, or None.

    The rule is the rule of the mesh builder
    (:func:`ventorum.geometry.lattice.build_lattice`): a control covers the
    strips whose span fraction of the control point is inside its limits
    (1e-9 tolerance), a later control of the same surface replaces an
    earlier one, and the effective hinge fraction of the chordwise mode
    comes from ``lattice.control_info`` (same order as the controls).
    """
    out: list[tuple[Any, float | None] | None] = [None] * int(lattice.n_strips)
    info = list(getattr(lattice, "control_info", []))
    pos = 0
    eta = np.abs(np.asarray(lattice.eta, dtype=float))
    for sl in lattice.surfaces:
        surf = aircraft.surfaces[int(sl.index)]
        for c in getattr(surf, "controls", []):
            entry = info[pos] if pos < len(info) else None
            pos += 1
            if entry is None or entry["name"] != c.name or entry["surface"] != surf.name:
                raise RuntimeError("The control information of the lattice does not match the aircraft.")
            for k in range(sl.strips.start, sl.strips.stop):
                if c.eta_start - 1e-9 <= eta[k] <= c.eta_end + 1e-9:
                    out[k] = (c, entry["hinge_x_c_eff"])
    return out


def _lattice_claf(lattice: Any) -> np.ndarray:
    """Return the control point factors [-] of the production lattice."""
    from ventorum.geometry.lattice import CLAF_MAX, CLAF_MIN

    if lattice.fixed_control_points:
        return np.ones(lattice.n_strips)
    return np.clip(np.asarray(lattice.a0, dtype=float) / (2.0 * np.pi), CLAF_MIN, CLAF_MAX)


def _control_maps(aircraft: Any, lattice: Any, xi: np.ndarray, names: list[str], device: str,
                  dtype: Any, strip_edges: np.ndarray | None = None) -> tuple[dict | None, dict | None]:
    """Return the section-mode and the chordwise-mode control maps of the reference model.

    Section mode (lifting lines, or the vortex lattice with one chordwise
    panel): per control strip the strip index, the control index, the
    signed flap effectiveness ``sign tau`` and the signed moment derivative
    ``sign dCm/ddelta`` (Glauert 1926). Chordwise mode (vortex lattice with
    two or more chordwise panels): the flap strips of the lattice (controls
    and their joins), their effective hinge fractions, the base angle of
    their edge nodes [rad] and its coefficient per control name, the
    neighbour nodes of the hinge axes, and the flap panels (the panels
    whose control point is aft of the local hinge) with their strips.
    ``aft_edge`` gives per flap strip edge the line id of its aft legs
    (``strip_edges`` gives the node ids, see :func:`_aft_line_ids`).
    """
    import torch

    from ventorum.geometry.controls import flap_effectiveness, flap_moment_derivative

    per_strip = _strip_controls(aircraft, lattice)
    if not any(v is not None for v in per_strip):
        return None, None
    index = {n: i for i, n in enumerate(names)}
    is_right = np.asarray(lattice.strip_is_right, dtype=bool)
    n_chord = int(lattice.n_chord)
    chordwise = str(lattice.collocation) == "vlm" and n_chord >= 2

    def _t(a: list, integer: bool = False) -> Any:
        return torch.as_tensor(np.asarray(a), dtype=torch.int64 if integer else dtype,
                               device=device)

    if not chordwise:
        strips, ctrl, tau_s, dcm_s, delta0 = [], [], [], [], []
        for k, v in enumerate(per_strip):
            if v is None:
                continue
            c, _ = v
            sgn = 1.0 if (is_right[k] or c.symmetric) else -1.0
            strips.append(k)
            ctrl.append(index[c.name])
            tau_s.append(sgn * flap_effectiveness(c.hinge_x_c))
            dcm_s.append(sgn * flap_moment_derivative(c.hinge_x_c))
            delta0.append(float(c.deflection))
        sec = {"strips": _t(strips, True), "ctrl": _t(ctrl, True), "tau_sign": _t(tau_s),
               "dcm_sign": _t(dcm_s),
               "np": {"strips": np.asarray(strips, dtype=np.int64),
                      "tau_sign": np.asarray(tau_s), "dcm_sign": np.asarray(dcm_s),
                      "delta0": np.asarray(delta0)}}
        return sec, None
    field = lattice.geom_cache.get("flap_field")
    if field is None:
        return None, None
    # Chordwise mode: the deflected geometry of the lattice (controls and
    # their joins, see ventorum.geometry.controls.ControlJoinField). Each
    # flap strip has its effective hinge fraction; each of its two edge
    # nodes has the base angle [rad] and its derivative per unit deflection
    # of each control name (the join factor and the side sign).
    strips = np.flatnonzero(np.isfinite(field["hinge"]))
    hinge = np.asarray(field["hinge"], dtype=float)[strips]
    edge_hinge = np.asarray(field.get("edge_hinge", np.repeat(field["hinge"][:, None], 2, axis=1)))[strips]
    coef = np.zeros((strips.size, 2, len(names)))
    for name, arr in field["coef"].items():
        coef[:, :, index[name]] = np.asarray(arr)[strips]
    strip_coef = np.zeros((strips.size, len(names)))
    for name, arr in field["strip_coef"].items():
        strip_coef[:, index[name]] = arr[strips]
    # Next to a held edge the control point turns less than its normal.
    point = field.get("point", {"angle": field["strip_angle"], "coef": field["strip_coef"]})
    point_coef = np.zeros((strips.size, len(names)))
    for name, arr in point["coef"].items():
        point_coef[:, index[name]] = arr[strips]
    claf = _lattice_claf(lattice)
    panels, pstrip = [], []
    for row, k in enumerate(strips):
        # Check the recovered node at the strip hinge before the edge blend.
        kh = 1 + int(np.argmin(np.abs(xi[k, 1:n_chord] - float(hinge[row]))))
        tol = _XI_NODE_RTOL * float(np.min(np.diff(xi[k])))
        own = per_strip[k]
        sealed = own is not None and own[1] != float(hinge[row])
        if not sealed and abs(float(xi[k, kh]) - float(hinge[row])) > tol:
            raise RuntimeError(
                f"Strip {k}: no chordwise node of the lattice is at the effective hinge fraction "
                f"{float(hinge[row]):.15g} (nearest {float(xi[k, kh]):.15g}).")
        # The seal can put the local hinge inside a panel. Use the same
        # control point fraction for the point and its normal as the mesh.
        h_l, h_r = edge_hinge[row]
        h_f = h_l + float(lattice.control_frac[k]) * (h_r - h_l)
        dx = np.diff(xi[k])
        xc = xi[k, :-1] + 0.25 * dx + 0.5 * dx * claf[k]
        for j in np.flatnonzero(xc > h_f):
            panels.append(k * n_chord + j)
            pstrip.append(k)
    aft_edge = _aft_line_ids(field, strips, strip_edges)
    chord = {"strip": _t(list(strips), True), "hinge": _t(list(hinge)), "aft_edge": _t(aft_edge, True),
             "edge_hinge": _t(edge_hinge),
             "far_hinge": _t(np.asarray(field.get("far_hinge", np.repeat(field["hinge"][:, None], 2, axis=1)))[strips]),
             "angle0": _t(np.asarray(field["angle"], dtype=float)[strips]),
             "coef": torch.as_tensor(coef, dtype=dtype, device=device),
             "strip_angle0": _t(field["strip_angle"][strips]),
             "strip_coef": _t(strip_coef),
             "point_angle0": _t(point["angle"][strips]),
             "point_coef": _t(point_coef),
             "far": _t(_far_nodes(field, strips), True),
             "panels": _t(panels, True), "panel_strip": _t(pstrip, True)}
    return None, chord


def _far_nodes(field: dict, strips: np.ndarray) -> np.ndarray:
    """Return per flap strip edge the (strip, side) of the node beyond it for the hinge axis, shape (n_f, 2, 2).

    An edge without a neighbour node gives its own node (left edge: the
    strip itself, side 0; right edge: side 1), so the axis is one-sided.
    """
    far = np.asarray(field["far"], dtype=np.int64)[strips].copy()
    for side in (0, 1):
        none = far[:, side, 0] < 0
        far[none, side, 0] = strips[none]
        far[none, side, 1] = side
    return far


def _aft_line_ids(field: dict, strips: np.ndarray, strip_edges: np.ndarray) -> np.ndarray:
    """Return the line id of the aft legs at the two edge nodes of each flap strip, shape (n_f, 2).

    The masks of the on-line pairs of the gradient kernels need one id per
    line that holds its points for every input. A node that never turns
    (zero base angle and zero coefficients: the outer end of a join) keeps
    its aft legs on the edge line: the id of that edge line. A node that two
    flap strips with the same hinge fraction turn about the same line gets
    one id for both strips (also across two joined surfaces). Any other node
    gets an id of its own strip side.
    """
    edges = np.asarray(strip_edges, dtype=np.int64)
    n_nodes = int(edges.max()) + 1
    hinge = np.asarray(field.get("edge_hinge", np.repeat(field["hinge"][:, None], 2, axis=1)))
    angle = np.asarray(field["angle"], dtype=float)
    coef = list(field["coef"].values())
    out = np.empty((strips.size, 2), dtype=np.int64)
    partner = np.asarray(field["partner"], dtype=np.int64)
    for row, s in enumerate(strips):
        for side in (0, 1):
            node = int(edges[s, side])
            q, jq = int(partner[s, side, 0]), int(partner[s, side, 1])
            if angle[s, side] == 0.0 and all(c[s, side] == 0.0 for c in coef):
                out[row, side] = node
            elif q < 0:
                out[row, side] = n_nodes + node
            elif hinge[q, jq] == hinge[s, side]:
                out[row, side] = n_nodes + min(node, int(edges[q, jq]))
            else:
                out[row, side] = 2 * n_nodes + 2 * int(s) + side
    return out


def _airfoil_tables(lattice: Any, unknown_panels: np.ndarray, device: str,
                    dtype: Any) -> tuple[list, Any]:
    """Return the polar tables of the tabulated strips and the mask of the linear strips.

    Each table entry holds the strips of one airfoil object (the strips
    that the production loads group together), the positions of their
    unknowns, and the cubic pieces for Cl, Cd and Cm (Cm None without
    moment data). Only the nonlinear lifting line reads Cl here. Its
    residual uses circulation lift when available. The reference takes
    the slope of this same cubic for the Newton Jacobian. The linear
    lifting line near the ground reads the points of the linear fit of a
    ground polar (:func:`ventorum.aero.section_speed.ground_polar_points`).
    """
    import torch

    from ventorum.aero.loads import group_strips_by_airfoil
    from ventorum.aero.section_speed import ground_polar_points
    from ventorum.core.datatypes import TabulatedAirfoil
    from ventorum.sensitivity.reference import pp_from_scipy

    groups = group_strips_by_airfoil(list(lattice.airfoils))
    unknown_strip = np.asarray(lattice.panel_strip, dtype=np.int64)[np.asarray(unknown_panels)]
    lin = np.ones(int(lattice.n_strips))
    tables = []
    for af, idx in groups:
        if not isinstance(af, TabulatedAirfoil):
            continue
        lin[idx] = 0.0
        f = af._pchip()
        pos = np.flatnonzero(np.isin(unknown_strip, idx))
        line = ground_polar_points(af)
        tables.append({
            "name": af.name,
            "strips": torch.as_tensor(np.asarray(idx, dtype=np.int64), device=device),
            "unknowns": torch.as_tensor(pos.astype(np.int64), device=device),
            "Cl": pp_from_scipy(f["Clc"] if af.has_circulation_lift else f["Cl"], device, dtype),
            "Cd": pp_from_scipy(f["Cd"], device, dtype),
            "Cm": pp_from_scipy(f["Cm"], device, dtype) if "Cm" in f else None,
            "table_alpha": np.asarray(af.tables()[0], dtype=float),
            # Zero-lift angle of the polar [rad], where the strip couple reads its zero-lift moment.
            "alpha_L0": float(af.alpha_L0),
            # Ground height of the polar [chord], or None (nonlinear lifting line).
            "h_over_c": af.h_over_c,
            # Angles [rad] and circulation lift [-] of the linear fit of a ground polar, or None (linear line).
            "line": None if line is None else torch.as_tensor(np.stack(line), dtype=dtype, device=device),
        })
    if not tables:
        return [], None
    return tables, torch.as_tensor(lin, dtype=dtype, device=device)


def _tip_camber_factors_torch(tr: Any, p: dict, lines: list) -> Any:
    """Return the camber height factors [-] of one surface as torch tensors.

    This is the torch form of ``ventorum.geometry.lattice._tip_camber_factors``
    for the planform derivatives. The section mean lines are fixed data.
    The factors change with the section stations, chords, leading-edge
    positions [m], span [m], sweep [rad] and dihedral [rad].
    """
    import torch

    from ventorum.geometry.lattice import CAMBER_FOLD_BLEND_FACTOR

    secs = p["sec"]
    fr = torch.stack([d["y_frac"] for d in secs])
    b, sweep, dih = p["semi_span"], p["sweep_le"], p["dihedral"]
    if any(tr.sec_has_x):
        x = torch.stack([d["x_le"] if d["x_le"] is not None else d["y_frac"] * b * torch.tan(sweep)
                         for d in secs])
    else:
        x = fr * b * torch.tan(sweep)
    if tr.has_z:
        y = fr * b
        z = torch.stack([d["z_le"] if d["z_le"] is not None else d["y_frac"] * b * torch.tan(dih)
                         for d in secs])
    else:
        y = fr * b * torch.cos(dih)
        z = fr * b * torch.sin(dih)
    width = torch.hypot(torch.diff(y), torch.diff(z))
    chord = torch.stack([d["chord"] for d in secs])
    te = x + chord
    total = width.sum()
    rearward = torch.diff(x) - torch.clamp((x[-1] - x[0]) / total, min=0.0) * width
    forward = -torch.diff(te) + torch.clamp((te[-1] - te[0]) / total, max=0.0) * width
    taper = 2.0 * torch.minimum(rearward, forward)
    height = torch.as_tensor([float(np.max(np.abs(line.z))) for line in lines],
                             dtype=chord.dtype, device=chord.device)
    ratio = taper * torch.maximum(height[:-1], height[1:]) / width

    def blend(t: Any) -> Any:
        u = torch.clamp(t, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    distance = torch.cat((torch.flip(torch.cumsum(torch.flip(width, (0,)), 0), (0,)),
                          torch.zeros_like(width[:1])))
    h = torch.max(chord * height)
    length = CAMBER_FOLD_BLEND_FACTOR * h
    local = blend((distance - h) / length)
    severity = torch.max(ratio * (1.0 - local[1:]))
    loss = 1.0 - 1.0 / (1.0 + severity**2)
    strength = blend((loss - 1.0 / 17.0) / (0.5 - 1.0 / 17.0))
    inner = torch.maximum(local[1:-1], blend((width[:-1] - h) / length))
    local = torch.cat((torch.ones_like(local[:1]), inner, local[-1:]))
    return 1.0 - strength * (1.0 - local)


def _reference_branch_turns(camber_frames: list, folds: list, device: str, dtype: Any) -> list:
    """Return copies of *folds* whose branch turns keep the production angle representation.

    The production build stores the whole turns of the branches and lifts each
    branch angle in float64. The reference copy lifts the angles again in its
    own precision: at a joint without a mean direction a branch angle exactly
    at pi can lift to -pi in float32 (sin(float32(pi)) is negative), which
    moves the arithmetic mean of the branches and turns the common direction
    by 90 degrees. Compute the reference lift at the base point in the
    reference precision and add the whole turns that give each branch the
    production angle. The turns are constants, so the derivative is the
    derivative of the branch angle.
    """
    if not any("branches" in f for f in folds):
        return folds
    import torch

    def _u_numpy(frame: dict) -> np.ndarray:
        le = np.asarray(frame["le"], dtype=float)
        te = np.asarray(frame["te"], dtype=float)
        q = le + 0.25 * (te - le)
        dq = q[1:] - q[:-1]
        wi = np.linalg.norm(dq, axis=1)
        return dq / np.where(wi > 0.0, wi, 1.0)[:, None]

    def _u_torch(frame: dict) -> Any:
        le = torch.tensor(np.ascontiguousarray(frame["le"]), dtype=dtype, device=device)
        te = torch.tensor(np.ascontiguousarray(frame["te"]), dtype=dtype, device=device)
        q = le + 0.25 * (te - le)
        dq = q[1:] - q[:-1]
        wi = torch.linalg.norm(dq, dim=-1)
        return dq / torch.where(wi > 0.0, wi, 1.0 + 0.0 * wi)[:, None]

    prod_u = [_u_numpy(frame) for frame in camber_frames]
    ref_u = [_u_torch(frame) for frame in camber_frames]
    out = []
    for fold in folds:
        if "branches" not in fold:
            out.append(fold)
            continue
        branches = fold["branches"]
        a_prod = [float(np.arctan2(prod_u[s][j, 2], prod_u[s][j, 1])) for s, j in branches]
        first_p = a_prod[0]
        lifted_p = [float(np.arctan2(np.sin(a - first_p), np.cos(a - first_p))) for a in a_prod]
        with torch.no_grad():
            a_ref = [torch.atan2(ref_u[s][j, 2], ref_u[s][j, 1]) for s, j in branches]
            first_r_t = a_ref[0]
            lifted_r = [torch.atan2(torch.sin(a - first_r_t), torch.cos(a - first_r_t)).detach().cpu().item()
                        for a in a_ref]
            first_r = float(first_r_t.detach().cpu())
        turns = tuple(
            int(round((first_p + lp + 2.0 * math.pi * kp - first_r - lr) / (2.0 * math.pi)))
            for lp, lr, kp in zip(lifted_p, lifted_r, fold["branch_turns"])
        )
        copy_fold = dict(fold)
        copy_fold["branch_turns"] = turns
        out.append(copy_fold)
    return out


def _camber_matrices(
    lattice: Any,
    xi: np.ndarray,
    chord_map: dict | None,
    device: str,
    dtype: Any,
    planform: tuple | None = None,
) -> dict | None:
    """Build mean-line offsets [chord units] and slopes [-] for the reference.

    With *planform*, the spanwise weights follow the section and mesh
    stations. The control points can also move along the mean line.
    Pass ``(PlanformGeometry, PlanformTensors, a0)`` with the section
    lift slopes [1/rad] in full strip order.
    """
    camber_frames = getattr(lattice, "camber_frames", None)
    if camber_frames is None:
        camber_frames = lattice.geom_cache.get("camber_frames")
    if camber_frames is None:
        return None
    mean_surfaces = lattice.geom_cache.get("mean_surfaces")
    # A flat mean line still replaces the polar zero-lift angle and moment.
    # Its strip mask must reach the planform derivatives at zero offset.
    if not any(all(line is not None for line in lines) for _, lines, _ in mean_surfaces):
        return None

    import torch

    from ventorum.geometry.lattice import CLAF_MAX, CLAF_MIN, _ChordPlaneLine, _joint_profile
    from ventorum.sensitivity.reference import _clamp_closed

    n_s = int(lattice.n_strips)
    n_p = int(lattice.n_panels)
    n_chord = int(lattice.n_chord)
    mid_frac = lattice.geom_cache.get("leg_mid_frac")

    edge_start = [0]
    for sf in lattice.surfaces:
        edge_start.append(edge_start[-1] + int(sf.edge_le.shape[0]))
    E_total = edge_start[-1]
    # Each nonzero target has its own edge columns. The reference
    # multiplies them by the moving complementary weights at the joint.
    targets = {}
    for si, frame in enumerate(camber_frames):
        for fold in frame["folds"]:
            if "target" in fold:
                targets.setdefault(si, []).append((fold["target"], E_total))
                E_total += len(frame["eta"])

    def _tensor(value: Any) -> Any:
        return torch.as_tensor(value, dtype=dtype, device=device)

    def _zeros(shape: tuple) -> Any:
        return torch.zeros(shape, dtype=dtype, device=device)

    section_fr, edge_eta = [], []
    tip_factor: dict = {}
    strip_eta = _tensor(np.abs(np.asarray(lattice.eta, dtype=float)))
    if planform is not None:
        geom, pt, a0 = planform
    for si, sf in enumerate(lattice.surfaces):
        if planform is None:
            frame = camber_frames[si]
            section_fr.append(_tensor([sec.y_frac for sec in frame["sections"]]))
            edge_eta.append(_tensor(np.abs(frame["eta"])))
        else:
            name = sf.name
            tr = geom.surfaces[name]
            section_fr.append(torch.stack([sec["y_frac"] for sec in pt.params[name]["sec"]]))
            eta = pt.nodes[name]["eta"]
            if tr.is_symmetric:
                eta = torch.cat((eta.flip(0), eta[1:]))
            elif tr.mirror_y:
                eta = eta.flip(0)
            edge_eta.append(eta)
            strip_eta[sf.strips] = pt.strips[name]["eta"][tr.full_perm]
            if any(isinstance(line, _ChordPlaneLine) for line in camber_frames[si]["lines"]):
                # The forward model reduces the camber height near the tip.
                # Differentiate those factors with the planform.
                tip_factor[si] = _tip_camber_factors_torch(tr, pt.params[name],
                                                           camber_frames[si]["lines"])

    def _mean_at(si: int, eta: Any, xi_val: Any, *, derivative: bool = False, dxi: Any = None,
                 physical: bool = False) -> Any:
        xi_arr = np.asarray(xi_val, dtype=float)
        lines = camber_frames[si]["lines"]
        factor = None if physical else tip_factor.get(si)
        if physical or (factor is not None and not derivative):
            # Use the physical profile and the differentiable height factor.
            lines = [getattr(line, "profile", line) for line in lines]
        values = _tensor(np.array([
            np.zeros_like(xi_arr) if line is None else line.at(xi_arr, derivative=derivative)
            for line in lines
        ]))
        if dxi is not None:
            # The section spline is fixed. Its first and second derivatives
            # give the changes in height and slope at a moving point.
            order = 2 if derivative else 1
            inside = (xi_arr >= 0.0) & (xi_arr <= 1.0)
            tangent = _tensor(np.array([
                np.zeros_like(xi_arr) if line is None else np.where(inside, line._spline(xi_arr, order), 0.0)
                for line in lines
            ]))
            values = values + tangent * dxi
        if factor is not None and not derivative:
            values = values * factor.reshape((-1,) + (1,) * (values.dim() - 1))
        fr = section_fr[si]
        eta = torch.broadcast_to(eta, values.shape[1:]).contiguous()
        j = torch.clamp(torch.searchsorted(fr.detach(), eta.detach(), right=True) - 1,
                        0, len(lines) - 2)
        w = torch.clamp((eta - fr[j]) / (fr[j + 1] - fr[j]), 0.0, 1.0)
        lo = torch.gather(values, 0, j[None])[0]
        hi = torch.gather(values, 0, (j + 1)[None])[0]
        return (1.0 - w) * lo + w * hi

    def _moving_fold(fold: dict) -> dict:
        """Differentiate the profile peaks [chord units] at a fold or junction."""
        if planform is None:
            return dict(fold)
        # Keep the choice of common profile. Its peak on the lattice
        # sets the turn length. A through section moves with the planform.
        members = []
        for s, e, peak in fold["members"]:
            if peak:
                lines = camber_frames[s]["lines"]
                knots = np.unique(np.concatenate([[0., 1.], *[line.x for line in lines]]))
                peak = _mean_at(s, edge_eta[s][e], knots).abs().max()
            members.append((s, e, peak))
        moving = dict(fold, members=members)
        if "uneven" in fold:
            # The reference applies the fade of the chords to these values (_uneven_camber_fold).
            rule, s, e = fold["uneven"], fold["surface"], fold["node"]
            knots = _joint_profile(camber_frames[s], e, physical=True).x
            height = _mean_at(s, edge_eta[s][e], knots, physical=True).abs().max()
            difference = rule["difference"]
            if difference:
                target = 0.
                if rule["target"] is not None:
                    r, j = rule["target"]
                    knots = np.union1d(knots, _joint_profile(camber_frames[r], j, physical=True).x)
                    target = _mean_at(r, edge_eta[r][j], knots, physical=True)
                difference = (_mean_at(s, edge_eta[s][e], knots, physical=True) - target).abs().max()
            peaks = []
            for r, j, peak in rule["members"]:
                if peak:
                    lines = camber_frames[r]["lines"]
                    peak = _mean_at(r, edge_eta[r][j], np.unique(np.concatenate([[0., 1.], *[q.x for q in lines]]))).abs().max()
                peaks.append((r, j, peak))
            moving["uneven"] = dict(rule, height=height, difference=difference, members=peaks)
        elif "joint_height" in fold:
            # The height transition uses physical profiles before the
            # tip correction. Sample the same knots as _camber_folds.
            s, e = fold["surface"], fold["node"]
            knots = _joint_profile(camber_frames[s], e, physical=True).x
            target = 0.
            if "target" in fold:
                r, j = fold["target"]
                knots = np.union1d(knots, _joint_profile(camber_frames[r], j, physical=True).x)
                target = _mean_at(r, edge_eta[r][j], knots, physical=True)
            own = _mean_at(s, edge_eta[s][e], knots, physical=True)
            moving["joint_height"] = (own - target).abs().max()
        return moving

    def _joined_offset_weights(si: int, e: int, xi_val: np.ndarray | float) -> Any:
        xi_arr = np.asarray(xi_val, dtype=float)
        single = xi_arr.ndim == 0
        if single:
            xi_arr = xi_arr[None]
        K = xi_arr.shape[0]
        w = _zeros((K, E_total))
        members = camber_frames[si]["offset_group"].get(e, [(si, e)])
        scale = 1.0 / len(members)
        for s_m, e_m in members:
            z_m = _mean_at(s_m, edge_eta[s_m][e_m], xi_arr)
            w[:, edge_start[s_m] + e_m] += scale * z_m
            for (s, end), start in targets.get(s_m, ()):
                w[:, start + e_m] += scale * _mean_at(s, edge_eta[s][end], xi_arr)
        return w[0] if single else w

    W_a = _zeros((n_p, E_total))
    W_b = _zeros((n_p, E_total))
    # Mean-line offsets of the leg nodes between two bound points (the
    # middle chord fraction) and between the last bound point and the
    # trailing edge (geometry.lattice._leg_nodes).
    W_ma = _zeros((n_p, E_total))
    W_mb = _zeros((n_p, E_total))
    W_le_l = _zeros((n_s, E_total))
    W_le_r = _zeros((n_s, E_total))
    W_te_l = _zeros((n_s, E_total))
    W_te_r = _zeros((n_s, E_total))
    z_c = _zeros((n_s, n_chord))
    z_target = {}
    slope = _zeros((n_s, n_chord))
    strip_camber = np.zeros(n_s, dtype=bool)

    if planform is not None and not lattice.fixed_control_points:
        # Use the current planform also on the edge-mean branch of a snap.
        # The increment is zero in value and carries the exact derivative.
        factor = _clamp_closed(a0 / (2.0 * math.pi), CLAF_MIN, CLAF_MAX)
        claf = factor.detach().cpu().numpy()
        dclaf = factor - factor.detach()
    else:
        claf = _lattice_claf(lattice)
        dclaf = None
    for si, (sf, (_secs, lines, _eta_e)) in enumerate(zip(lattice.surfaces, mean_surfaces)):
        active = all(line is not None for line in lines)
        frame = camber_frames[si]
        if not active and not frame["joined"]:
            continue
        idx = np.arange(sf.strips.start, sf.strips.stop)
        known = np.full(len(idx), active)
        strip_camber[idx] = known

        x0 = xi[idx, :-1]
        dx = np.diff(xi[idx], axis=1)
        xb = x0 + 0.25 * dx
        xc = xb + 0.5 * dx * claf[idx, None]
        dxc = None if dclaf is None else 0.5 * _tensor(dx) * dclaf[idx, None]

        z_c[idx] = _mean_at(si, strip_eta[idx, None], xc, dxi=dxc)
        for (s, end), _ in targets.get(si, ()):
            z_target.setdefault(si, []).append(_mean_at(s, edge_eta[s][end], xc, dxi=dxc))
        slope[idx] = _mean_at(si, strip_eta[idx, None], xc, derivative=True, dxi=dxc)

        for k_idx, s in enumerate(idx):
            e = k_idx
            for j in range(n_chord):
                p = s * n_chord + j
                W_a[p] = _joined_offset_weights(si, e, xb[k_idx, j])
                W_b[p] = _joined_offset_weights(si, e + 1, xb[k_idx, j])
                if n_chord > 1:
                    # The last panel has its node half a panel length aft of
                    # its bound point (geometry.lattice.build_lattice).
                    xm = (0.5 * (xb[k_idx, j] + xb[k_idx, j + 1]) if j < n_chord - 1
                          else xb[k_idx, j] + 0.5 * dx[k_idx, j])
                    # A node of a common node set at an edge with other
                    # chordwise nodes has its own chord fraction
                    # (geometry.lattice._common_leg_node_set).
                    xm_a = xm_b = xm
                    if mid_frac is not None:
                        if np.isfinite(mid_frac[p, 0]):
                            xm_a = float(mid_frac[p, 0])
                        if np.isfinite(mid_frac[p, 1]):
                            xm_b = float(mid_frac[p, 1])
                    W_ma[p] = _joined_offset_weights(si, e, xm_a)
                    W_mb[p] = _joined_offset_weights(si, e + 1, xm_b)
            W_le_l[s] = _joined_offset_weights(si, e, 0.0)
            W_le_r[s] = _joined_offset_weights(si, e + 1, 0.0)
            W_te_l[s] = _joined_offset_weights(si, e, 1.0)
            W_te_r[s] = _joined_offset_weights(si, e + 1, 1.0)

    W_hl, W_hr, W_hfar0, W_hfar1 = None, None, None, None
    if chord_map is not None:
        strips = chord_map["strip"].cpu().numpy()
        hinge = chord_map["edge_hinge"].cpu().numpy()
        far_hinge = chord_map["far_hinge"].cpu().numpy()
        far = chord_map["far"].cpu().numpy()
        strip_surf = np.asarray(lattice.strip_surface, dtype=np.int64)
        n_f = len(strips)
        W_hl_arr = _zeros((n_f, E_total))
        W_hr_arr = _zeros((n_f, E_total))
        W_hfar0_arr = _zeros((n_f, E_total))
        W_hfar1_arr = _zeros((n_f, E_total))
        for row, s in enumerate(strips):
            si_s = int(strip_surf[s])
            e_l = s - lattice.surfaces[si_s].strips.start
            e_r = e_l + 1
            W_hl_arr[row] = _joined_offset_weights(si_s, e_l, float(hinge[row, 0]))
            W_hr_arr[row] = _joined_offset_weights(si_s, e_r, float(hinge[row, 1]))

            s_f0, side_f0 = int(far[row, 0, 0]), int(far[row, 0, 1])
            si_f0 = int(strip_surf[s_f0])
            e_f0 = s_f0 - lattice.surfaces[si_f0].strips.start + side_f0
            W_hfar0_arr[row] = _joined_offset_weights(si_f0, e_f0, float(far_hinge[row, 0]))

            s_f1, side_f1 = int(far[row, 1, 0]), int(far[row, 1, 1])
            si_f1 = int(strip_surf[s_f1])
            e_f1 = s_f1 - lattice.surfaces[si_f1].strips.start + side_f1
            W_hfar1_arr[row] = _joined_offset_weights(si_f1, e_f1, float(far_hinge[row, 1]))

        W_hl = torch.as_tensor(W_hl_arr, dtype=dtype, device=device)
        W_hr = torch.as_tensor(W_hr_arr, dtype=dtype, device=device)
        W_hfar0 = torch.as_tensor(W_hfar0_arr, dtype=dtype, device=device)
        W_hfar1 = torch.as_tensor(W_hfar1_arr, dtype=dtype, device=device)

    camber_panel_mask = np.repeat(strip_camber, n_chord)

    return {
        "W_a": torch.as_tensor(W_a, dtype=dtype, device=device),
        "W_b": torch.as_tensor(W_b, dtype=dtype, device=device),
        "W_ma": torch.as_tensor(W_ma, dtype=dtype, device=device),
        "W_mb": torch.as_tensor(W_mb, dtype=dtype, device=device),
        "W_le_l": torch.as_tensor(W_le_l, dtype=dtype, device=device),
        "W_le_r": torch.as_tensor(W_le_r, dtype=dtype, device=device),
        "W_te_l": torch.as_tensor(W_te_l, dtype=dtype, device=device),
        "W_te_r": torch.as_tensor(W_te_r, dtype=dtype, device=device),
        "W_hl": W_hl,
        "W_hr": W_hr,
        "W_hfar0": W_hfar0,
        "W_hfar1": W_hfar1,
        "z_c": torch.as_tensor(z_c, dtype=dtype, device=device),
        "z_target": z_target,
        "folds": _reference_branch_turns(
            camber_frames,
            [_moving_fold(f) for frame in camber_frames for f in frame["folds"]],
            device, dtype),
        "slope": torch.as_tensor(slope, dtype=dtype, device=device),
        "strip_camber": torch.as_tensor(strip_camber, dtype=torch.bool, device=device),
        "camber_panel_mask": torch.as_tensor(camber_panel_mask, dtype=torch.bool, device=device),
    }


def _uneven_layout(lattice: Any) -> dict | None:
    """Return the fixed data of the joints of different chords for the reference copy, or None without a joint.

    The keys are ``"wakes"`` (strip and side of the edges of each joint),
    ``"mask"`` (True at the edges of joints of different chords, shape
    (n_strips, 2)), ``"joints"`` (side and strip of the edges of each one)
    and ``"free"``. At a joint of equal chords all wake legs leave the line at
    one point too, and a motion of one trailing edge moves this point. The
    last key lists for each edge with a free part its
    ``FreeLegs``, the strip and side of the edge, those of all edges at the
    joint with a flag for the other surfaces, and the leg-force scales without
    the free part [-].
    ``"follow"`` holds the joints where the control points move
    (:func:`ventorum.geometry.chord_joints.follow_joints`).
    """
    from ventorum.aero.loads import uneven_rule_scales
    from ventorum.geometry.chord_joints import follow_joints, free_joint_legs, turned_joints, uneven_edges

    if lattice.strip_joint.max(initial=-1) < 0:
        return None
    joint = turned_joints(lattice.strip_joint, lattice.geom_cache.get("flap_field"))
    surface = np.asarray(lattice.strip_surface)
    wakes = [np.argwhere(joint == number) for number in np.unique(joint[joint >= 0])]
    wakes = [edges for edges in wakes if len(np.unique(surface[edges[:, 0]])) > 1]
    mask, edges = np.zeros((lattice.n_strips, 2), dtype=bool), uneven_edges(lattice)
    if edges is None:
        return {"wakes": wakes, "mask": mask, "joints": [], "free": [], "follow": []} if wakes else None
    at = np.stack([edges.strip, edges.side], axis=1)
    own, joint = uneven_rule_scales(lattice, edges)
    free = [{"legs": legs, "edge": tuple(int(q) for q in at[legs.edge]),
             "joint": [(int(s), int(k), bool(surface[s] != surface[at[legs.edge][0]])) for s, k in at[edges.joint == edges.joint[legs.edge]]],
             "own": own[legs.rows % (2 * lattice.n_panels)], "scale": float(joint[legs.edge])}
            for legs in free_joint_legs(lattice, edges)]
    mask[edges.strip, edges.side] = True
    joints = [[(int(k), int(s)) for s, k in part] for part in edges.joints()]
    return {"wakes": wakes, "mask": mask, "joints": joints, "free": free,
            "follow": [] if lattice.flow_frac is None else follow_joints(edges, surface)}


def _reference_layout(aircraft: Any, settings: Any, lattice: Any, symmetric: bool) -> dict:
    """Return the numpy data of the reference copy that do not depend on the precision or the device.

    The data are the unknown map, the core groups of the targets, the
    chordwise fractions (:func:`_recover_xi`), the defining edges of each
    surface, the leg-force rules, the wake nodes, the receiver rule of the
    lifting line and the lattice values of the base dictionary. A gradient
    call builds the reference copy twice from one lattice: once in the
    gradient precision and once in float64 for the boundary-condition
    check (:func:`float64_check_system`). Both builds take these data from
    one layout. :func:`build_reference` uses a layout only when it was made
    from the same aircraft, settings and lattice objects and the same
    symmetry flag (see :func:`_layout_fits`); else it makes a new one. The
    layout is a snapshot of the lattice when it is made, as the reference
    copy itself is.

    Parameters
    ----------
    aircraft : Aircraft
        Aircraft of the lattice.
    settings : SolverSettings
        Solver settings of the production solve.
    lattice : VortexLattice
        Production lattice.
    symmetric : bool
        True for the folded symmetric system.

    Returns
    -------
    dict
        The layout. Treat its arrays as read-only.
    """
    from ventorum.aero.loads import LEG_FREE, leg_force_rules
    from ventorum.aero.system import make_unknown_map
    from ventorum.geometry.lattice import _wake_nodes, joint_lines

    panel_strip = np.asarray(lattice.panel_strip, dtype=np.int64)
    collocation = str(lattice.collocation)
    use_sym = bool(symmetric)
    umap = make_unknown_map(lattice, use_sym)
    unknown_panels = np.asarray(umap.unknown_panels, dtype=np.int64)
    panel_column = np.asarray(umap.panel_column, dtype=np.int64)
    strip_of_unknown = panel_strip[unknown_panels]
    g = lattice.strip_core_group
    strip_groups = np.asarray(lattice.strip_surface if g is None else g, dtype=np.int64)
    out: dict = {
        "source": (aircraft, settings, lattice, use_sym),
        "unknown_panels": unknown_panels,
        "panel_column": panel_column,
        "n_u": int(umap.n),
        "fold_loads": bool(use_sym and np.all(np.asarray(lattice.panel_mirror) >= 0)),
        "panel_mirror": np.asarray(lattice.panel_mirror, dtype=np.int64),
        "right_panels": np.flatnonzero(np.asarray(lattice.strip_is_right)[panel_strip]),
        "left_panels": np.flatnonzero(~np.asarray(lattice.strip_is_right)[panel_strip]),
        "strip_of_unknown": strip_of_unknown,
        "strip_groups": strip_groups,
        "src_group": strip_groups[panel_strip],
        # The core group of a target is the group of its strip, as in
        # ventorum.aero.system.panel_targets.
        "tg_u_group": strip_groups[strip_of_unknown],
        "tg_p_group": strip_groups[panel_strip],
        "xi": _recover_xi(lattice, aircraft),
    }
    # Per-surface defining edges and global strip edge indices.
    surfaces: list[dict] = []
    strip_edges = np.zeros((int(lattice.n_strips), 2), dtype=np.int64)
    offset = 0
    for sl in lattice.surfaces:
        # The inputs are the nodes of the definition. The reference copy puts the edges of a joint on one line itself.
        full_le, full_te = (
            np.asarray(next(nodes for nodes in choice if nodes is not None), dtype=float) for choice in (
                (sl.edge_le_given, sl.edge_le_chord, sl.edge_le), (sl.edge_te_given, sl.edge_te_chord, sl.edge_te)))
        name = sl.name
        # Find the aircraft surface for the mirror flag.
        ac_s = next((s for s in aircraft.surfaces if s.name == name), None)
        mirror_y = bool(getattr(ac_s, "mirror_y", False)) if ac_s is not None else False
        if sl.is_symmetric:
            e = (full_le.shape[0] + 1) // 2
            base_le, base_te = full_le[e - 1:].copy(), full_te[e - 1:].copy()
            kind = "symmetric"
        elif mirror_y:
            kind = "mirror"
            mir = np.array([1.0, -1.0, 1.0])
            base_le = (full_le * mir)[::-1].copy()
            base_te = (full_te * mir)[::-1].copy()
        else:
            kind = "plain"
            base_le, base_te = full_le.copy(), full_te.copy()
        surfaces.append({"name": name, "kind": kind, "n_edges": int(base_le.shape[0]),
                         "base_le": base_le, "base_te": base_te})
        n_full = int(full_le.shape[0])
        for k in range(sl.strips.start, sl.strips.stop):
            strip_edges[k, 0] = offset + (k - sl.strips.start)
            strip_edges[k, 1] = offset + (k - sl.strips.start) + 1
        offset += n_full
    out["surfaces"] = surfaces
    out["strip_edges"] = strip_edges
    # Leg-force rule of each chordwise leg (a-legs, then b-legs), as in the
    # production loads (ventorum.aero.loads.leg_force_rules). The rule is a
    # property of the mesh topology. At a joined tip the interior leg
    # weights also depend on the moving chords and strip widths.
    _, leg_scale, leg_kind = leg_force_rules(lattice)
    out["leg_keep_normal"] = (leg_kind != LEG_FREE).astype(float)
    out["leg_scale"] = np.asarray(leg_scale, dtype=float)
    out["uneven"] = _uneven_layout(lattice)
    out["joint_lines"] = joint_lines(lattice.surfaces)
    out["wake_nodes"] = (_wake_nodes(lattice.wake_right, lattice.wake_left, strip_groups, lattice.strip_surface,
                                     lattice.width)
                         if collocation == "vlm" else None)
    out["joint_cores"] = joint_core_layout(lattice.width, lattice.strip_joint, lattice.strip_surface)
    # The legs at a joint of two surfaces act on each other as one vortex
    # (ventorum.aero.joint_legs). So the two edges have one line id: the
    # kernels leave out a leg segment that holds the target.
    out["joint_pairs"] = leg_rule_pairs(lattice, leg_scale)
    line = np.arange(offset)
    for strip, side, other, other_side in out["joint_pairs"]:
        ids = line[strip_edges[[strip, other], [side, other_side]]]
        line[np.isin(line, ids)] = ids.min()
    out["edge_lines"] = line[strip_edges]
    if collocation == "llt":
        from ventorum.core.trust import _llt_weissinger_mask

        # Fix the receiver rule on the production mesh. A three-quarter-chord
        # point is off the bound segment, so its own segment induces velocity.
        aft = _llt_weissinger_mask(lattice)[strip_of_unknown]
        out["llt_own"] = np.where(aft, -1, unknown_panels)
    out["control_names"] = control_names(aircraft)
    out["section_values"] = {key: np.asarray(getattr(lattice, key), dtype=float).copy()
                             for key in ("a0", "alpha_L0", "Cd0", "Cm0")}
    out["reference_values"] = (float(aircraft.S_ref), float(aircraft.b_ref), float(aircraft.c_ref),
                               np.asarray(aircraft.moment_reference(), dtype=float).copy())
    return out


def _layout_fits(layout: dict | None, aircraft: Any, settings: Any, lattice: Any, symmetric: bool) -> bool:
    """Return True when *layout* was made from these objects and this symmetry flag."""
    if layout is None:
        return False
    ac, st, lat, sym = layout["source"]
    return ac is aircraft and st is settings and lat is lattice and sym == bool(symmetric)


def build_reference(
    aircraft: Any,
    condition: Any,
    settings: Any,
    lattice: Any,
    axes: str,
    device: str,
    precision: str,
    symmetric: bool,
    accum: str = "sequential",
    local_origin: bool = False,
    layout: dict | None = None,
    section_rows: bool | None = None,
    onset_strips: np.ndarray | None = None,
) -> tuple[TorchReference, dict]:
    """Build the torch reference model and the base input values.

    Returns (model, base) with the numpy base values of every input.
    *accum* selects the source summation (``"sequential"``, ``"pairwise"``
    or ``"kahan"``); *local_origin* measures the coordinates from the
    detached centroid of the lattice. The gradient functions use the
    defaults (sequential, body axes): the other variants gave the same
    float32 accuracy within the round-off and are slower; they stay here
    for comparisons only. *layout* is a result of :func:`_reference_layout`
    for the same aircraft, settings, lattice and symmetry flag; another
    layout, or None, makes a new one. A layout is a snapshot of these
    objects: do not use it after an edit of one of them (the gradient
    functions make it and use it in one call).

    The control points of the reference copy follow the rule of the
    lattice: the fixed control points (three quarters of each panel) when
    ``lattice.fixed_control_points`` is True, else the control-point shift
    ``CLAF = a0 / (2 pi)``. *section_rows* sets whether the vortex-lattice
    system also has the section slope rows of the fixed control points
    (:mod:`ventorum.aero.section_slope`). None (the default) adds them when
    the lattice has fixed control points, as the inviscid solve does. The
    V1 coupling assembles the raw influence matrix at the fixed control
    points, without these rows, so its gradient passes False.

    *onset_strips* are the strips of ``details["onset_speed_strips"]`` of a
    nonlinear lifting-line result, or None. The section relation of the
    model then takes the chordwise speed of the onset on these strips.
    """
    import torch

    if accum not in ("sequential", "pairwise", "kahan"):
        raise ValueError(f"Unknown accumulation {accum!r}.")

    if not _layout_fits(layout, aircraft, settings, lattice, symmetric):
        layout = _reference_layout(aircraft, settings, lattice, symmetric)
    dtype = _torch_dtype(precision)
    n_s = int(lattice.n_strips)
    n_p = int(lattice.n_panels)
    panel_strip = np.asarray(lattice.panel_strip, dtype=np.int64)
    n_chord = int(lattice.n_chord)
    collocation = str(lattice.collocation)
    unknown_panels = layout["unknown_panels"]
    panel_column = layout["panel_column"]
    col_real = panel_column.copy()
    n_u = layout["n_u"]
    fold_loads = layout["fold_loads"]
    panel_mirror = layout["panel_mirror"]
    right_panels = layout["right_panels"]
    left_panels = layout["left_panels"]
    strip_of_unknown = layout["strip_of_unknown"]
    strip_groups = layout["strip_groups"]
    src_group = layout["src_group"]
    xi = layout["xi"].copy()
    frac = np.asarray(lattice.control_frac, dtype=float)
    wake_frac = np.asarray(lattice.cp_frac, dtype=float)
    cp_frac_panel = wake_frac[panel_strip]
    surfaces = [dict(s, base_le=s["base_le"].copy(), base_te=s["base_te"].copy()) for s in layout["surfaces"]]
    strip_edges = layout["strip_edges"].copy()

    def _t(name: str, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr).copy(), dtype=dtype, device=device)

    def _l(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr).copy(), dtype=torch.int64, device=device)

    build = {
        "device": torch.device(device),
        "dtype": dtype,
        "collocation": collocation,
        # The control-point rule of the lattice and, separately, the section
        # slope rows of the system (see the docstring).
        "fixed_control_points": lattice.fixed_control_points,
        "section_rows": bool(lattice.fixed_control_points if section_rows is None else section_rows),
        "axes": axes,
        "n_strips": n_s,
        "n_panels": n_p,
        "n_chord": n_chord,
        "n_unknowns": n_u,
        "n_sources": n_p,
        "wake_body": (str(getattr(settings, "wake_alignment", "freestream")) == "body"
                      and condition.h is None),
        "surfaces": surfaces,
        "strip_edges": _l(strip_edges),
        "edge_lines": _l(layout["edge_lines"]),
        "joint_pairs": layout["joint_pairs"],
        "xi": _t("xi", xi),
        "frac": _t("frac", frac),
        "wake_frac": _t("wfrac", wake_frac),
        "uneven": layout["uneven"],
        "joint_lines": layout["joint_lines"],
        "panel_strip": _l(panel_strip),
        "unknown_panels": _l(unknown_panels),
        "column": _l(col_real),
        "panel_column_full": _l(panel_column),
        "strip_of_unknown": _l(strip_of_unknown),
        "src_group": _l(src_group),
        "strip_groups": _l(strip_groups),
        "strip_surface": _l(np.asarray(lattice.strip_surface, dtype=np.int64)),
        "wake_nodes": None if layout["wake_nodes"] is None else _l(layout["wake_nodes"]),
        "joint_cores": (None if layout["joint_cores"] is None else tuple(
            torch.as_tensor(x, dtype=dtype if x.dtype.kind == "f" else None, device=device)
            for x in layout["joint_cores"])),
        "tgt_group_unknown": _l(layout["tg_u_group"]),
        "tgt_group_panels": _l(layout["tg_p_group"]),
        "cp_frac_panel": _t("cpf", cp_frac_panel),
        "fold_loads": bool(fold_loads),
        "panel_mirror": _l(panel_mirror),
        "right_panels": _l(right_panels),
        "left_panels": _l(left_panels),
        "leg_keep_normal": _t("lkn", layout["leg_keep_normal"]),
        "leg_scale": _t("lsc", layout["leg_scale"]),
        "leg_blends": [(edge, ends, _l(rows)) for edge, ends, rows in lattice.geom_cache.get("leg_blends", ())],
        # Leg chains of the strips with geometric camber (VortexLattice.leg_next).
        "leg_next": (None if getattr(lattice, "leg_next", None) is None or not np.any(lattice.leg_next)
                     else torch.as_tensor(np.asarray(lattice.leg_next, dtype=bool), device=device)),
        "accum": accum,
        "origin": None,
        # Unknowns with the onset speed in the section relation (nonlinear lifting line).
        "onset_strips": (None if onset_strips is None or len(onset_strips) == 0 else
                         torch.as_tensor(np.isin(strip_of_unknown, onset_strips), device=device)),
    }
    if "body_model" in lattice.geom_cache:
        build["body_model"] = lattice.geom_cache["body_model"]
        build["body_panels"] = panel_strip
        build["body_unknowns"] = strip_of_unknown.copy()
    if collocation == "llt":
        build["llt_own"] = _l(layout["llt_own"])
    # Strip edges of the flap strips whose hinge point is not a leg node
    # (geometry.lattice._leg_nodes), per panel, shape (n_panels, 2).
    off = (lattice.geom_cache.get("flap_field") or {}).get("hinge_off")
    build["hinge_off_panel"] = (None if off is None else
                                torch.as_tensor(np.asarray(off, dtype=bool)[np.asarray(lattice.panel_strip)],
                                                device=device))
    # Chord fractions [-] of the leg nodes of the common node sets at the
    # edges with other chordwise nodes, shape (n_strips, n_chord, 2); NaN
    # where the node is the mean-surface node (geometry.lattice).
    mid_frac = lattice.geom_cache.get("leg_mid_frac")
    build["leg_mid_frac"] = (None if mid_frac is None else
                             _t("lmf", np.asarray(mid_frac, dtype=float).reshape(n_s, n_chord, 2)))
    # Panels whose leg node of a common node set is the end of its segment
    # (a straight leg), shape (n_panels, 2).
    mid_end = lattice.geom_cache.get("leg_mid_end")
    build["leg_mid_end_panel"] = (None if mid_end is None else
                                  torch.as_tensor(np.asarray(mid_end, dtype=bool).copy(), device=device))
    from ventorum.solvers.factory import resolve_solver_type

    build["solver"] = resolve_solver_type(settings.solver_type)
    mach_val = getattr(condition, "mach", None)
    build["mach_active"] = bool(mach_val is not None and float(mach_val) > 0.0)
    rates = {k: float(getattr(condition, k, 0.0)) for k in RATE_INPUTS}
    # The onset with the rotation is used when a rate is not zero; the
    # gradient functions also set it when a rate is a requested input.
    build["rates"] = any(v != 0.0 for v in rates.values())
    names = list(layout["control_names"])
    build["control_names"] = names
    sec_map, chord_map = _control_maps(aircraft, lattice, xi, names, device, dtype, layout["edge_lines"])
    build["ctrl_section"] = sec_map
    build["ctrl_chord"] = chord_map
    camber_data = _camber_matrices(lattice, xi, chord_map, device, dtype)
    build["camber_data"] = camber_data
    if camber_data is not None:
        build["strip_camber"] = camber_data["strip_camber"]
    tables, lin_mask = _airfoil_tables(lattice, unknown_panels, device, dtype)
    build["tables"] = tables
    build["lin_strip_mask"] = lin_mask
    # The strip couples of the section polars (ventorum.aero.section_couple).
    from ventorum.aero.section_couple import couple_geometry

    couple = couple_geometry(lattice)
    build["couple_flap_cm"] = torch.as_tensor(np.array(couple.flap_cm), dtype=dtype, device=device)
    build["couple_hinge"] = torch.as_tensor(np.array(couple.hinge), dtype=dtype, device=device)
    if local_origin:
        pts = np.vstack(
            [np.asarray(s["base_le"]) for s in surfaces]
            + [np.asarray(s["base_te"]) for s in surfaces])
        origin = torch.as_tensor(np.ascontiguousarray(pts.mean(axis=0)).copy(),
                                 dtype=dtype, device=device)
        build["origin"] = origin.detach()
    sec = layout["section_values"]
    s_ref, b_ref, c_ref, ref_point = layout["reference_values"]
    base = {
        "alpha": float(condition.alpha),
        "beta": float(condition.beta),
        "V_inf": float(condition.V_inf),
        "rho": float(condition.rho),
        "h": None if condition.h is None else float(condition.h),
        "phi": float(getattr(condition, "phi", 0.0)),
        "p": rates["p"],
        "q": rates["q"],
        "r": rates["r"],
        "mach": None if getattr(condition, "mach", None) is None else float(condition.mach),
        "control_names": list(names),
        "a0": sec["a0"].copy(),
        "alpha_L0": sec["alpha_L0"].copy(),
        "Cd0": sec["Cd0"].copy(),
        "Cm0": sec["Cm0"].copy(),
        "S_ref": s_ref,
        "b_ref": b_ref,
        "c_ref": c_ref,
        "ref_point": ref_point.copy(),
    }
    return TorchReference(build), base


def make_input_tensors(
    model: TorchReference,
    base: dict,
    wrt: tuple[str, ...],
    device: str,
    precision: str,
    prep: dict | None = None,
    planform_means_at: tuple | None = None,
) -> dict:
    """Return the torch input tensors; requested inputs require grad.

    With ``"planform"`` in *wrt*, the node, strip-property and automatic
    reference tensors are differentiable functions of the planform parameters
    (see :mod:`ventorum.sensitivity.planform`), and *prep* (the dict of
    :func:`_prepare_case`) is required. *planform_means_at* selects the
    branch of a coincident section break (see
    :func:`ventorum.sensitivity.planform.planform_tensors`); None gives the
    production branch at the base point.
    """
    import torch

    dtype = _torch_dtype(precision)
    dev = torch.device(device)

    def _s(name: str, value: float) -> torch.Tensor:
        t = torch.tensor(float(value), dtype=dtype, device=dev)
        if name in wrt:
            t.requires_grad_(True)
        return t

    def _a(arr: np.ndarray, flag: bool) -> torch.Tensor:
        out = torch.as_tensor(np.ascontiguousarray(arr).copy(), dtype=dtype, device=dev)
        if flag:
            out.requires_grad_(True)
        return out

    t: dict = {}
    t["alpha"] = _s("alpha", base["alpha"])
    t["beta"] = _s("beta", base["beta"])
    t["V_inf"] = _s("V_inf", base["V_inf"])
    t["rho"] = _s("rho", base["rho"])
    t["phi"] = _s("phi", base["phi"])
    for key in RATE_INPUTS:
        t[key] = _s(key, base.get(key, 0.0))
    if base.get("mach") is None:
        t["mach"] = None
    else:
        t["mach"] = _s("mach", base["mach"])
    for name in base.get("control_names", []):
        # The change of the deflection of every control with this name [rad].
        t[f"controls:{name}"] = _s("controls", 0.0)
    if base["h"] is None:
        t["h"] = None
    else:
        t["h"] = _s("h", base["h"])
    for s in model.b["surfaces"]:
        for tag, key in (("le", "base_le"), ("te", "base_te")):
            t[f"nodes:{s['name']}:{tag}"] = _a(s[key], "nodes" in wrt)
    for key in ("a0", "alpha_L0", "Cd0", "Cm0"):
        t[key] = _a(base[key], "sections" in wrt)
    for key in ("S_ref", "b_ref", "c_ref"):
        t[key] = _s("reference", base[key])
    rp = _a(base["ref_point"], "reference" in wrt)
    t["ref_point"] = rp
    if "planform" in wrt:
        if prep is None:
            raise ValueError("The planform input needs the case dict of _prepare_case.")
        _attach_planform(model, t, prep, wrt, device, precision, planform_means_at)
    return t


def _attach_planform(model: TorchReference, t: dict, prep: dict, wrt: tuple[str, ...],
                     device: str, precision: str, means_at: tuple | None = None) -> None:
    """Replace the geometry tensors of *t* by the differentiable planform port.

    The node tensors become the port nodes plus the fixed node displacements,
    the strip tensors become the interpolated section properties, the automatic
    reference values become functions of the planform, and the control-point
    fractions follow the spanwise stations. The planform leaves are stored in
    *t* under ``"planform:..."`` keys. Intermediate input tensors whose own
    jacobian is requested (strips for ``"sections"``, automatic references for
    ``"reference"``) are registered for the extra gradients of
    :func:`_adjoint_solve`. *means_at* selects the branch of a coincident
    section break (None: the production branch at the base point).
    """
    import torch

    from ventorum.sensitivity import planform as PF

    dtype = _torch_dtype(precision)
    dev = torch.device(device)
    ac = prep["aircraft"]
    canonical = prep["canonical"]
    collocation = "vlm" if canonical == "vlm" else "llt"
    geom = PF.build_planform(ac, prep["settings"], collocation)
    pt = PF.planform_tensors(geom, device, dtype, differentiable=True, means_at=means_at)
    base_surf = {s["name"]: s for s in model.b["surfaces"]}
    nsec = {}
    for name in geom.order:
        tr = geom.surfaces[name]
        nsec[name] = tr.n_sections
        p = pt.params[name]
        t[f"planform:{name}:semi_span"] = p["semi_span"]
        t[f"planform:{name}:sweep_le"] = p["sweep_le"]
        t[f"planform:{name}:dihedral"] = p["dihedral"]
        t[f"planform:{name}:incidence"] = p["incidence"]
        t[f"planform:{name}:position"] = p["position"]
        for j, d in enumerate(p["sec"]):
            for key in ("chord", "twist", "y_frac", "alpha_L0", "x_le", "z_le"):
                if d[key] is not None:
                    t[f"planform:{name}:sec{j}:{key}"] = d[key]
        base_le = np.asarray(base_surf[name]["base_le"], dtype=float)
        base_te = np.asarray(base_surf[name]["base_te"], dtype=float)
        nn = pt.nodes[name]

        def _atm(arr: np.ndarray) -> torch.Tensor:
            return torch.tensor(np.ascontiguousarray(arr), dtype=dtype, device=dev)

        n_e = int(base_le.shape[0])
        if nn["le"].shape[0] != n_e:
            raise RuntimeError(
                f"[{name}] the planform port gives {nn['le'].shape[0]} edges, "
                f"the lattice has {n_e}.")
        # The value at the base point is the production lattice node exactly,
        # including tiny components at a joint branch cut that the float32
        # port can round to the opposite sign. The detached difference is zero
        # in value and carries the derivative of the port.
        t[f"nodes:{name}:le"] = _atm(base_le) + (nn["le"] - nn["le"].detach())
        t[f"nodes:{name}:te"] = _atm(base_te) + (nn["te"] - nn["te"].detach())
    per = {}
    for prop in ("a0", "alpha_L0", "Cd0", "Cm0"):
        per[prop] = PF.full_strip_tensor(geom, {n: pt.strips[n][prop] for n in geom.order})
        if per[prop].shape != t[prop].shape:
            raise RuntimeError(
                f"The planform port gives {per[prop].shape[0]} strips, "
                f"the lattice has {t[prop].shape[0]}.")
        t[prop] = per[prop]
    cs = model.b.get("ctrl_section")
    if cs is not None:
        # The port interpolates the sections without the deflection: add the
        # thin-airfoil change of the base deflection of the control strips.
        npm = cs["np"]
        d_al0 = np.zeros(t["alpha_L0"].shape[0])
        d_cm0 = np.zeros(t["Cm0"].shape[0])
        np.add.at(d_al0, npm["strips"], -npm["tau_sign"] * npm["delta0"])
        np.add.at(d_cm0, npm["strips"], npm["dcm_sign"] * npm["delta0"])
        t["alpha_L0"] = t["alpha_L0"] + torch.as_tensor(d_al0, dtype=dtype, device=dev)
        t["Cm0"] = t["Cm0"] + torch.as_tensor(d_cm0, dtype=dtype, device=dev)
        per["alpha_L0"] = t["alpha_L0"]
        per["Cm0"] = t["Cm0"]
    auto = set(getattr(ac, "_auto_ref", set())) & {"S_ref", "b_ref", "c_ref"}
    for key in ("S_ref", "b_ref", "c_ref"):
        if key in auto:
            t[key] = pt.refs[key]
    frac_full = PF.full_frac_tensor(geom, {n: pt.strips[n]["frac"] for n in geom.order})
    if frac_full.shape != model.b["frac"].shape:
        raise RuntimeError("The planform port gives a fraction array of a wrong shape.")
    model.b["frac"] = model.b["wake_frac"] = frac_full
    model.b["cp_frac_panel"] = frac_full[model.b["panel_strip"]]
    if model.b.get("camber_data") is not None:
        t["camber_data"] = _camber_matrices(
            prep["lattice"], model.b["xi"].detach().cpu().numpy(), model.b.get("ctrl_chord"),
            device, dtype, planform=(geom, pt, t["a0"]),
        )
    extra = []
    if "sections" in wrt:
        extra += [t[prop] for prop in ("a0", "alpha_L0", "Cd0", "Cm0")]
    if "reference" in wrt:
        extra += [t[key] for key in ("S_ref", "b_ref", "c_ref") if key in auto]
    model.b["_planform"] = {"nsec": nsec, "extra": extra,
                            "coincident": list(geom.coincident), "notes": list(geom.notes)}


@dataclass
class GradientResult:
    """Adjoint gradients of one flight state.

    Attributes
    ----------
    values : dict[str, float]
        Production output values of the scalar outputs.
    jacobian : dict[str, Any]
        Gradient of each output per input. ``"nodes"`` maps each surface
        name to ``{"le": array, "te": array}`` with the shape of
        ``NodeDisplacements.le`` and ``.te``. ``"sections"`` maps each
        property name to an array per strip. ``"reference"`` maps each
        reference value to a float, with ``"ref_point"`` an array of 3.
        ``"planform"`` maps each surface name to its parameters:
        ``"semi_span"``, ``"sweep_le"``, ``"dihedral"``, ``"incidence"``,
        ``"position"`` (array of 3) and ``"sections"`` (a list per section
        with ``"chord"``, ``"twist"``, ``"x_le"``, ``"z_le"``,
        ``"y_frac"`` and ``"alpha_L0"``).
    device : str
        Torch device of the gradient computation (``"cpu"`` or ``"cuda"``).
    precision_primal : str
        Precision of the production solve (``"float64"`` on the CPU; the
        GPU precision setting on the GPU).
    precision_gradient : str
        Precision of the gradient partials and the adjoint solve.
    method : str
        Always ``"adjoint"``.
    partials : str
        Path and backend of the partial derivatives: ``"kernels:<backend>"``
        (compiled VJP kernels: ``numba``, ``cython``, ``tenuon`` or ``numpy``
        on the CPU, ``warp``, ``torch_kernels`` or ``tenuon`` on the GPU) or
        ``"reference:torch"`` (the PyTorch reference copy). It names the
        kernels that ran: the Tenuon kernels of the GPU run in float64 only,
        so a float32 gradient names ``warp`` or ``torch_kernels``, and a note
        gives the reason.
    forward_mismatch : float
        Largest relative difference between the differentiated reference
        copy and the production result (see :func:`gradients`).
    n_solves : int
        Number of production solves: the base solve and any neutral-control
        join branch solves. Reference-system solves are not included.
    n_adjoint : int
        Number of adjoint solves. The lattice path solves one system per
        output. The 3D panel path solves one transposed system per parity,
        with all outputs of the parity as its columns.
    symmetric : bool
        True when the folded symmetric system was used.
    notes : list[str]
        Notes on the method and its limits.
    """

    values: dict[str, float]
    jacobian: dict[str, Any]
    device: str
    precision_primal: str
    precision_gradient: str
    method: str = "adjoint"
    partials: str = "reference:torch"
    forward_mismatch: float = 0.0
    n_solves: int = 1
    n_adjoint: int = 0
    symmetric: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary (arrays as lists)."""

        def _conv(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, dict):
                return {k: _conv(u) for k, u in v.items()}
            if isinstance(v, (np.floating, np.integer)):
                return float(v)
            return float(v) if isinstance(v, (int, float)) else v

        return {
            "values": {k: float(v) for k, v in self.values.items()},
            "jacobian": {k: _conv(v) for k, v in self.jacobian.items()},
            "device": self.device,
            "precision_primal": self.precision_primal,
            "precision_gradient": self.precision_gradient,
            "method": self.method,
            "partials": self.partials,
            "forward_mismatch": float(self.forward_mismatch),
            "n_solves": int(self.n_solves),
            "n_adjoint": int(self.n_adjoint),
            "symmetric": bool(self.symmetric),
            "notes": list(self.notes),
        }


def _prepare_case(geometry: Any, condition: Any, settings: Any, axes: str,
                  wrt: tuple[str, ...], outputs: tuple[str, ...], method: str = "auto") -> dict:
    """Run the production solve and build the reference model.

    Returns a dict with the aircraft, lattice, result, model, base values,
    device, precision, flags and the path of the partial derivatives
    (*method*, see :func:`ventorum.sensitivity.kernels.resolve`). Raises
    ValueError for refused input. The adjoint uses the folded symmetric
    system only when the case is symmetric and every requested input and
    output is symmetric.
    """
    from ventorum.core.datatypes import Aircraft, LiftingSurface
    from ventorum.solvers.factory import make_solver, resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import (
        validate_aircraft,
        validate_flight_condition,
        validate_solver_settings,
    )

    from ventorum.sensitivity.kernels import METHODS, _resolve

    if "controls" in wrt and not control_names(geometry if not isinstance(geometry, LiftingSurface)
                                               else Aircraft(name="SingleWing", surfaces=[geometry])):
        raise ValueError('Input "controls" needs an aircraft with one or more control surfaces.')
    if "nodes" in wrt and "planform" in wrt:
        raise ValueError(
            'Inputs "nodes" and "planform" describe the same freedom: use "planform" '
            "for design parameters (the chain rule gives the node effect), or "
            '"nodes" for free node moves.')
    if axes not in ("body", "stability", "wind"):
        raise ValueError(f"'axes' must be one of ['body', 'stability', 'wind'], got {axes!r}.")
    if method not in METHODS:
        raise ValueError(f"Unknown gradient method {method!r}; use one of {list(METHODS)}.")
    ac = Aircraft(name="SingleWing", surfaces=[geometry]) if isinstance(geometry, LiftingSurface) else geometry
    ac = ac.clone()
    st = canonical_settings(settings.clone() if settings is not None else _SolverSettings())
    _refuse_asymmetric_seed(st)
    validate_flight_condition(condition)
    validate_solver_settings(st)
    canonical = resolve_solver_type(st.solver_type)
    _refuse_configuration(ac, condition, st, canonical, wrt)
    for v in (condition.alpha, condition.beta, condition.V_inf, condition.rho,
              getattr(condition, "phi", 0.0), getattr(condition, "p", 0.0),
              getattr(condition, "q", 0.0), getattr(condition, "r", 0.0)):
        if not math.isfinite(float(v)):
            raise ValueError(f"Flight condition has a non-finite value {v!r}.")
    if condition.h is not None and not math.isfinite(float(condition.h)):
        raise ValueError(f"Flight condition has a non-finite height {condition.h!r}.")
    validate_aircraft(ac)
    solver = make_solver(canonical)
    # The VLM reference model keeps the shared trailing-edge node map of the
    # load code. The flight and node derivatives use the same wake cores as
    # the solves, also at equal strip widths.
    result = solver.solve(ac, condition, st)
    if canonical == "nonlinear" and not bool(result.converged):
        last = result.residual_history[-1] if result.residual_history else float("nan")
        raise GradientScopeError(
            f"The nonlinear lifting-line solve did not converge in {result.iterations} Newton "
            f"iterations (section Cl error {last:.2e}, tolerance {float(st.tolerance):.1e}). The adjoint "
            "needs the converged state: the gradient of a state that does not solve the equations "
            "is not defined. Change the case (for example a smaller angle of attack) or the "
            "settings (max_iterations).")
    lattice = result.details["lattice"]
    _refuse_body_nodes(lattice, float(condition.beta), wrt, outputs, axes)
    production_symmetric = bool(result.symmetry_used)
    surfaces_symmetric = all(bool(sl.is_symmetric) for sl in lattice.surfaces)
    controls_symmetric = all(bool(c.symmetric) for s in ac.surfaces for c in getattr(s, "controls", []))
    symmetric = _adjoint_use_symmetry(production_symmetric, wrt, outputs, surfaces_symmetric,
                                      controls_symmetric)
    device = _gradient_device(result)
    precision = _gradient_precision()
    precision_primal = str(result.details.get("precision", "float64"))
    # The float64 boundary-condition check of the same gradient call builds
    # the reference copy again from this lattice: it takes the same layout.
    layout = _reference_layout(ac, st, lattice, symmetric)
    model, base = build_reference(ac, condition, st, lattice, axes, device, precision, symmetric,
                                  layout=layout, onset_strips=result.details.get("onset_speed_strips"))
    if any(w in RATE_INPUTS for w in wrt):
        model.b["rates"] = True
    path, backend, backend_note = _resolve(method, device, int(lattice.n_panels), precision)
    model.b["vjp_backend"] = backend if path == "kernels" else None
    gamma_panel = np.asarray(result.details["gamma"], dtype=float)
    col = np.asarray(model.b["panel_column_full"].cpu())
    # Circulation per unknown from the production panels (mean of the mapped panels).
    cnt = np.bincount(col, minlength=int(model.b["n_unknowns"]))
    acc = np.zeros(int(model.b["n_unknowns"]))
    np.add.at(acc, col, gamma_panel)
    g_unknown = acc / np.maximum(cnt, 1)
    return {
        "aircraft": ac, "settings": st, "condition": condition, "canonical": canonical,
        "result": result, "lattice": lattice, "model": model, "base": base,
        "device": device, "precision": precision, "precision_primal": precision_primal,
        "symmetric": symmetric, "production_symmetric": production_symmetric,
        "g_unknown": g_unknown, "axes": axes, "partials": f"{path}:{backend}",
        "backend_note": backend_note, "reference_layout": layout,
    }


def _adjoint_solve(
    prep: dict,
    wrt: tuple[str, ...],
    make_targets: Any,
    vectors: tuple[str, ...] = (),
) -> tuple[dict, dict, float, int]:
    """Run the adjoint computation for the targets of *make_targets*.

    *make_targets* maps the torch outputs dict to a list of (name, scalar).
    One forward pass of the differentiated model gives the outputs, the
    system and the values of the forward check; *vectors* names the vector
    outputs that the forward check also compares.
    Returns (values, jacobian, forward_mismatch, n_adjoint).

    At a join between neutral controls, each control partial uses the
    hinge of that control. If the hinge selection differs from the base
    lattice, an extra pass uses the limiting branch of that input. The
    branch has its own production state and forward check. Its leg
    quadrature can differ from the quadrature at exactly zero deflection.

    With ``"planform"`` in *wrt* and a section break that lies exactly on a
    mesh edge (a coincident break), any nonzero change of the span fraction
    of that section moves the edge and changes the neighbour control
    stations to the edge means. One more adjoint pass per coincident section
    then runs on that branch (its own solved state, no forward check against
    the base-point production result), and gives the y_frac gradient of
    that section.
    """
    values, jacobian, worst, n_adj = _adjoint_pass(prep, wrt, make_targets, vectors)
    prep["control_join_solves"] = 0
    if "controls" in wrt:
        from ventorum.sensitivity.topology import _control_join_branches

        for control, active in _control_join_branches(
                prep["aircraft"], prep["lattice"], prep["settings"], prep["condition"]):
            # The seal chooses a hinge for each control partial. Evaluate
            # that branch at zero added angle. As for a coincident section
            # break, its hinge nodes can change the base leg quadrature.
            # Use its production state and keep the forward check active.
            branch = _prepare_case(
                active, prep["condition"], prep["settings"], prep["axes"],
                ("controls",), SCALAR_OUTPUTS + vectors,
                prep["partials"].split(":", 1)[0])
            prep["control_join_solves"] += 1
            _, jac_c, worst_c, n_c = _adjoint_pass(branch, ("controls",), make_targets, vectors)
            worst = max(worst, worst_c)
            n_adj += n_c
            for name in jacobian:
                jacobian[name]["controls"][control] = jac_c[name]["controls"][control]
    if "planform" in wrt:
        model: TorchReference = prep["model"]
        for surf_name, sec in list(model.b.get("_planform", {}).get("coincident", [])):
            _, jac_m, _, n_m = _adjoint_pass(prep, wrt, make_targets, (),
                                             means_at=(surf_name, int(sec)))
            n_adj += n_m
            for name in jacobian:
                jacobian[name]["planform"][surf_name]["sections"][int(sec)]["y_frac"] = (
                    jac_m[name]["planform"][surf_name]["sections"][int(sec)]["y_frac"])
    return values, jacobian, worst, n_adj


def _adjoint_pass(
    prep: dict,
    wrt: tuple[str, ...],
    make_targets: Any,
    vectors: tuple[str, ...] = (),
    means_at: tuple | None = None,
) -> tuple[dict, dict, float, int]:
    """Run one adjoint pass (see :func:`_adjoint_solve`).

    With *means_at* None, the state is the production circulation and the
    forward check runs. With *means_at* a coincident section, the planform
    port takes the branch of a nonzero change of that span fraction, the
    state is the solution of that linear system, and no forward check runs
    (the production result at the base point is on the other branch).
    """
    import torch

    from ventorum.gpu import linalg

    model: TorchReference = prep["model"]
    base = prep["base"]
    device, precision = prep["device"], prep["precision"]
    t = make_input_tensors(model, base, wrt, device, precision, prep,
                           planform_means_at=means_at)
    g0 = torch.as_tensor(np.ascontiguousarray(prep["g_unknown"]),
                         dtype=model.b["dtype"], device=model.b["device"])
    prod = _production_values(prep)
    if means_at is not None:
        with torch.no_grad():
            # Newton iterations from the production state: one step solves
            # the linear systems; the nonlinear lifting line iterates.
            n_it = 1 if model.b.get("solver") != "nonlinear" else _BRANCH_NEWTON_STEPS
            for _ in range(n_it):
                _, A0, rhs0 = model.forward(t, g0)
                g_new = linalg.solve(A0, rhs0)
                step = float(torch.max(torch.abs(g_new - g0)))
                g0 = g_new
                if step <= 1e-14 * max(float(torch.max(torch.abs(g0))), 1e-300):
                    break
    g_var = g0.detach().clone().requires_grad_(True)
    outputs, A, rhs = model.forward(t, g_var)
    targets = make_targets(outputs)
    A_det = A.detach()
    g_star = g0.detach()
    worst = 0.0 if means_at is not None else _forward_check(prep, outputs, prod, vectors,
                                                            A_det, rhs.detach(), g_star)
    # One backward pass per target gives df/dG (the adjoint right-hand
    # side) and the explicit partials df/dx together.
    names = [name for name, _ in targets]
    leaves = [v for v in t.values()
              if isinstance(v, torch.Tensor) and v.is_leaf and v.requires_grad]
    extra = list(model.b.get("_planform", {}).get("extra", []))
    grads_g = []
    grads_fx = []
    grads_ex = []
    for _, f in targets:
        # An output without a dependence on the circulation or the inputs
        # (for example CDp with respect to alpha only) has no graph.
        if f.requires_grad:
            parts = torch.autograd.grad(f, [g_var] + leaves + extra, retain_graph=True,
                                        allow_unused=True)
        else:
            parts = (None,) * (1 + len(leaves) + len(extra))
        gg = parts[0] if parts[0] is not None else torch.zeros_like(g_var)
        grads_g.append(gg.detach())
        grads_fx.append(parts[1:1 + len(leaves)])
        grads_ex.append(parts[1 + len(leaves):])
    B = torch.stack(grads_g, dim=1)
    Lambda = linalg.solve(A_det.T, B)
    residual = A @ g_star - rhs
    jacobian: dict = {}
    values = {k: prod[k] for k in names if k in prod}
    for j, name in enumerate(names):
        # Total derivative: df/dx - lambda^T dR/dx at the fixed G*.
        lam = Lambda[:, j].detach()
        r_term = (lam * residual).sum()
        if r_term.requires_grad:
            grads_r = torch.autograd.grad(r_term, leaves + extra, retain_graph=True,
                                          allow_unused=True)
        else:
            grads_r = (None,) * (len(leaves) + len(extra))
        gmap = {}
        for v, gf, gr in zip(leaves, grads_fx[j], grads_r[:len(leaves)]):
            if gf is None and gr is None:
                gmap[id(v)] = None
                continue
            tot = (gf if gf is not None else 0.0) - (gr if gr is not None else 0.0)
            gmap[id(v)] = tot.detach().cpu().numpy()
        for v, gf, gr in zip(extra, grads_ex[j], grads_r[len(leaves):]):
            if gf is None and gr is None:
                gmap[id(v)] = None
                continue
            tot = (gf if gf is not None else 0.0) - (gr if gr is not None else 0.0)
            gmap[id(v)] = tot.detach().cpu().numpy()
        jacobian[name] = _pack_jacobian(model, t, gmap, wrt, base, bool(prep["symmetric"]))
    return values, jacobian, worst, len(targets)


# Newton steps of the nonlinear lifting line on the edge-mean branch of a
# coincident section break (see _adjoint_pass); the iteration stops earlier
# when the step is at the round-off of the circulation.
_BRANCH_NEWTON_STEPS = 30


# Scalar outputs that are components of one force vector and of one
# moment vector (relative scale of the forward check).
_FORCE_VECTOR = ("CL", "CY")
_MOMENT_VECTOR = ("Cl", "Cm", "Cn")
# Lower limit of the force scale of the forward check [-]: the lift
# coefficient of a 1 deg angle of attack on the thin-airfoil lift slope,
# 2 pi per rad times pi / 180 rad (about 0.11). The round-off of a force
# coefficient comes from the onset terms of the boundary condition (unit
# velocity times the geometry), so it has the scale of the lift of an
# angle change, also when the lift itself is zero (a symmetric wing at
# alpha 0). At this floor the limit of the check (tol times the floor) is
# the lift change of an angle-of-attack change of tol deg. A case with
# |CL| or |CY| at or above the floor keeps its relative check.
_FORCE_SCALE_FLOOR = 2.0 * math.pi * math.radians(1.0)


# Limits [-] of the backward error of the production state in the system of the
# reference copy (see _residual_check). The error of a state is compared with
# the terms of its row before they cancel: in ground effect, a matrix entry has
# the influence of the lattice and of its ground image (see _matrix_terms).
# validation/gradient_check_scale.py measures the values of correct states and
# of defective reference copies, writes them into the theory manual ("Limits of
# the backward-error checks") and stops with an error when a limit does not
# separate them.
#
# A float64 production state in a float64 system (inviscid and V1 gradients).
# Correct states are far below this limit. The limit is low because very near
# the ground a small error of the image part has a large effect on the
# gradient. A lower limit has no margin for the correct states with the largest
# float64 round-off (very small panels far from the origin at a Mach number).
_RESIDUAL_TOL_FLOAT64 = 1e-9
# A float32 production state in a float64 system (inviscid and V1 gradients).
_RESIDUAL_LIMIT_FLOAT32 = 1e-5
# Any state in the float32 system of the reference copy. Here the backward
# error of a correct state comes from the float32 data of A and rhs (the
# geometry of the reference copy rounded to float32), not from the arithmetic
# of the check. So this check detects only large errors, and the check in a
# float64 system (_residual_check_float64) finds the smaller ones.
_RESIDUAL_TOL_FLOAT32 = 3e-2
# Unit round-off of float32 (2^-24) [-].
_U_FLOAT32 = 2.0 ** -24
# Round-off floor [-] of a correct float32 production state in a float64
# system: 32 rounding steps of the terms of one row (see _float64_check_limit).
# A state between this floor and the limit gets a note.
_FLOAT64_CHECK_ULPS = 32
_RESIDUAL_FLOOR_FLOAT32 = _FLOAT64_CHECK_ULPS * _U_FLOAT32
# Advice in the refusal of a float32 production state (inviscid and V1 gradients).
_FLOAT64_ADVICE = (
    "The float32 round-off can also be above this limit, for example on a lattice with a very high sweep and many "
    "chordwise rows, or on a surface almost without load beside a loaded one. Repeat the call in float64 (ventorum.gpu.set_precision('float64') or the CPU): the production state "
    "then has no float32 round-off.")
# The nonlinear lifting line stops at its section Cl tolerance: its limit is
# also at least this factor times the tolerance of the settings.
_RESIDUAL_TOL_NONLINEAR_FACTOR = 100.0
# Floor of the scale of a row [-], relative to the largest row scale of the
# system. The elimination with partial pivoting bounds the residual of a row by
# the largest row scale, not by the scale of this row (see _backward_error).
# So a surface without load beside a loaded one (a wing at zero lift with a fin
# in sideslip) has a residual above its own scale in a correct state.
_ROW_SCALE_FLOOR = 1e-4


def _row_scales(A: Any, rhs: Any, g: Any, rhs_terms: Any = None, matrix_terms: Any = None) -> Any:
    """Return the scale ``E |g| + f`` of each row of ``A g = rhs`` [unit of *rhs*] (see :func:`_backward_error`)."""
    import torch

    f = torch.abs(rhs)
    if rhs_terms is not None and tuple(rhs_terms.shape) == tuple(f.shape):
        f = torch.maximum(f, torch.abs(rhs_terms).to(dtype=f.dtype, device=f.device))
    return (torch.abs(A) if matrix_terms is None else matrix_terms) @ torch.abs(g) + f


def _backward_error(A: Any, rhs: Any, g: Any, rhs_terms: Any = None, matrix_terms: Any = None) -> float:
    """Return the backward error of *g* in ``A g = rhs`` (Oettli and Prager 1964), with a floor of the row scale.

    ``omega = max_i |A g - rhs|_i / (s_i + phi max_k s_k)`` [-], in the
    dtype of the tensors, with the scale ``s = E |g| + f`` of the rows and
    ``phi = _ROW_SCALE_FLOOR``. When all scales are zero, the value is 0 for
    a residual of 0, else infinity. A value that is not finite in the system
    or in the state gives infinity.

    The tolerance matrix *E* is ``|A|`` when *matrix_terms* is None, else
    *matrix_terms*: the magnitude of the terms of each entry before they
    cancel (see :func:`_matrix_terms`, unit of *A*). The tolerance vector
    *f* of the right-hand side is ``|rhs|`` when *rhs_terms* is None. With
    *rhs_terms* (the magnitude of the terms of each row before they cancel,
    ``sum_k |t_ik|`` for ``rhs_i = sum_k t_ik``, unit of *rhs*), *f* is
    ``max(|rhs|, rhs_terms)``.

    Why this is the correct scale: by the theorem of Oettli and Prager
    (Higham 2002, theorem 7.3), *omega* is the smallest ``eps`` for which
    *g* solves ``(A + dA) g = rhs + drhs`` with ``|dA| <= eps E`` and
    ``|drhs| <= eps f``, for any non-negative tolerance matrix *E* and
    vector *f* (Higham 2002, section 7.1). The right-hand side is a computed sum of
    onset terms (for example ``-V (n_x d_x + n_y d_y + n_z d_z)``). The
    rounding error of a computed sum or inner product is bounded by
    ``gamma_m sum_k |t_ik|`` (Higham 2002, lemma 3.1 and section 3.1),
    not by ``|rhs_i|``. So the production solve and the reference copy
    can agree on ``rhs_i`` only to about ``u sum_k |t_ik|``. When the
    terms cancel (an untwisted cambered wing at exactly
    ``alpha = alpha_L0``), ``|rhs_i|`` is itself at the round-off, and
    ``f = |rhs|`` gives a backward error of order 1 for a correct state.
    With ``f = sum_k |t_ik|`` the backward error is the relative
    perturbation of the data that the state needs, at the round-off for
    a correct state. When the terms do not cancel, ``sum_k |t_ik|`` is of
    the order of ``|rhs_i|``, and the check stays as strict as before
    (within the ratio ``sum_k |t_ik| / |rhs_i|`` of the row).

    Why the row scale has a floor: the LU factorisation with partial
    pivoting is stable for the system, not for each row. The computed state
    solves ``(A + dA) g = rhs`` with ``|dA| <= 2 u |L| |U|`` (without the
    factor of the dimension; Bornemann 2005, equation 5.1). The multipliers
    have ``|l_ik| <= 1``, so row ``i`` of ``|L| |U| |g|`` contains terms of
    all pivot rows. The residual of a row is therefore bounded by
    ``c u max_k s_k`` and not by ``c u s_i``: the bound of the componentwise
    backward error has the factor ``max_k s_k / min_k s_k`` (Skeel 1979,
    theorem 4.4; Bornemann 2005, equations 6.1 and 6.2). On a wing at zero
    lift beside a small loaded fin this factor can be 1e7 and more. With the
    floor, *omega* is the backward error for the tolerance matrix
    ``E + phi (max_k s_k / sum_j |g_j|)``: each entry can also have an equal
    absolute error. A correct state has at most ``e + c u / phi``, with the
    relative error *e* of the terms of the data.

    A float32 factorisation with two refinements (float64 residuals) solves
    each row of its float32 matrix to about the float64 round-off (Bornemann
    2005, section 7), so this solve needs no higher floor. But the entries of
    a row with a small scale have float32 errors that are not relative to
    this scale. The influence of a far vortex is the small difference between
    the velocities of its legs, and each leg has its own float32 error. This
    error is small relative to the largest row scale, so the same floor
    covers it.

    In a row with a scale below ``phi max_k s_k``, the check sees an error of
    the reference copy only above the limit times ``phi max_k s_k``.

    References
    ----------
    R. D. Skeel, "Scaling for numerical stability in Gaussian elimination",
    Journal of the ACM 26(3), 1979, pp. 494-526. F. Bornemann, "A model for
    understanding numerical stability", 2005, arXiv:math/0503100.
    """
    import torch

    with torch.no_grad():
        r = torch.abs(A @ g - rhs)
        denom = _row_scales(A, rhs, g, rhs_terms, matrix_terms)
        if not denom.numel():
            return 0.0
        largest = torch.max(denom)
        if not bool(torch.isfinite(largest)):
            return float("inf")    # An infinite floor would make each finite residual 0.
        denom = denom + _ROW_SCALE_FLOOR * largest
        tiny = torch.finfo(r.dtype).tiny
        # A residual that is not a number is not equal to 0: it gives infinity.
        ratio = torch.where(denom > tiny, r / torch.clamp(denom, min=tiny),
                            torch.where(r == 0.0, torch.zeros_like(r), torch.full_like(r, float("inf"))))
        return float(torch.max(ratio))


def _matrix_terms(model: TorchReference, t: dict, A: Any, g: Any) -> Any:
    """Return the magnitude of the wing part plus that of the image part of each entry of the matrix *A*.

    In ground effect an entry is the sum of two terms: the influence of the
    vortices of the lattice (the wing part) and the influence of their
    ground images (the image part). Very near the ground the two terms have
    almost equal magnitudes and opposite signs, so ``|A_ij|`` can be much
    smaller than the terms. The rounding error of a computed
    sum has the bound ``gamma_m sum_k |t_k|`` (Higham 2002, lemma 3.1), not
    a bound relative to the sum. So a row of a correct float32 matrix has an
    error of the size ``u (|wing part| + |image part|) |g|``. This sum of the
    two parts is the tolerance matrix of the backward error (see
    :func:`_backward_error`). It is never smaller than ``|A|``, so the
    backward error with it is never larger than the backward error with
    ``|A|``.

    The wing part is the matrix of the same reference copy without the
    ground plane. The image part is the difference between *A* and the wing
    part. The Newton Jacobian of the nonlinear lifting line also depends on
    the section flow. There the difference includes the small change of this
    flow (the lifting lines need a clearance of one chord or more).

    Parameters
    ----------
    model : TorchReference
        Reference copy that gave *A*, or the copy of the same case in the
        other precision. Its data do not change.
    t : dict
        Input tensors of *model* with the height ``t["h"]`` [m].
    A : torch.Tensor
        System matrix in ground effect.
    g : torch.Tensor
        Circulation per unknown [m^2/s].

    Returns
    -------
    torch.Tensor
        The magnitudes, with the shape, the dtype and the unit of *A*.

    References
    ----------
    N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
    SIAM, 2002, lemma 3.1 and theorem 7.3.
    """
    import torch

    # The forward pass keeps some of its data in the model: use a copy.
    free = TorchReference(dict(model.b))
    with torch.no_grad():
        _, wing, _ = free.forward({**t, "h": None}, g.to(dtype=model.b["dtype"]), system_only=True)
        wing = wing.to(dtype=A.dtype, device=A.device)
        return torch.abs(wing) + torch.abs(A - wing)


def _state_backward_error(prep: dict, A: Any, rhs: Any, g: Any, rhs_terms: Any, enough: float) -> float:
    """Return the backward error [-] of the production state with the scale of the two matrix parts.

    The value with the scale ``|A|`` is an upper limit of this value (see
    :func:`_matrix_terms`). When it is not above *enough*, or in free air,
    the function returns it. So the matrix is assembled a second time only
    for a state above *enough* in ground effect.

    Parameters
    ----------
    prep : dict
        Case of :func:`_prepare_case`.
    A, rhs, g, rhs_terms : torch.Tensor
        System and state, as in :func:`_backward_error`.
    enough : float
        Level [-] below which the check needs no smaller value.
    """
    import torch

    with torch.no_grad():
        scales = _row_scales(A, rhs, g, rhs_terms)
        prep["bc_weak_rows"] = int(torch.count_nonzero(scales < _ROW_SCALE_FLOOR * torch.max(scales))) if len(scales) else 0
    omega = _backward_error(A, rhs, g, rhs_terms)
    if not omega > enough or prep["base"]["h"] is None:
        return omega
    model = prep["model"]
    t = make_input_tensors(model, prep["base"], (), prep["device"], prep["precision"], prep)
    return _backward_error(A, rhs, g, rhs_terms, _matrix_terms(model, t, A, g))


def _with_solver_tolerance(limit: float, prep: dict) -> float:
    """Return *limit* [-], for the nonlinear lifting line at least 100 times the solver tolerance.

    The solve of the nonlinear lifting line stops at its tolerance, so a
    correct state has a residual of this size.
    """
    if prep.get("canonical") != "nonlinear":
        return limit
    return max(limit, _RESIDUAL_TOL_NONLINEAR_FACTOR * float(prep["settings"].tolerance))


def _residual_check_limit(prep: dict) -> float:
    """Return the limit of :func:`_residual_check` [-] for the precisions and the solver of *prep*."""
    both64 = prep["precision"] == "float64" and prep["precision_primal"] == "float64"
    return _with_solver_tolerance(_RESIDUAL_TOL_FLOAT64 if both64 else _RESIDUAL_TOL_FLOAT32, prep)


def _residual_check(prep: dict, A: Any, rhs: Any, g: Any, rhs_terms: Any = None) -> float:
    """Check that the production circulation solves the system of the reference copy.

    The check computes the backward error (Oettli and Prager 1964) of the
    production state *g* in the system ``A g = rhs`` of the reference copy::

        omega = max_i |A g - rhs|_i / (s_i + 1e-4 max_k s_k),   s = E |g| + f

    with ``E`` the magnitude of the wing part and of the image part of each
    matrix entry (``|A|`` in free air; see :func:`_matrix_terms`) and
    ``f = max(|rhs|, rhs_terms)``, the magnitude of the terms of each
    right-hand-side row before they cancel. The scale of a row has a floor
    relative to the largest scale (see :func:`_backward_error`).
    At an exact cancellation of the onset terms (an untwisted cambered
    wing at ``alpha = alpha_L0``) ``|rhs|`` alone is at the round-off and
    gives a false failure.

    The output comparison of :func:`_forward_check` cannot see a wrong
    term of the boundary condition (a normal, a section alpha_L0, the
    onset of a body rate) when the outputs do not depend strongly on it.
    This check sees it: the production state then does not solve the
    equations of the reference copy. The componentwise form has the scale
    of the round-off also when the lifting line has large vortex-core
    terms in A (the plain ratio ``|A g - rhs| / |rhs|`` does not: it gave
    2.5 in float32 at 1000 unknowns).

    Parameters
    ----------
    prep : dict
        Case of :func:`_prepare_case`.
    A : torch.Tensor
        System matrix (the Newton Jacobian for the nonlinear lifting line).
    rhs : torch.Tensor
        Right-hand side of the system.
    g : torch.Tensor
        Production circulation per unknown [m^2/s].
    rhs_terms : torch.Tensor or None, optional
        Magnitude of the terms of each right-hand-side row before they
        cancel (unit of *rhs*). None takes ``_rhs_terms`` of the last
        forward pass of the reference copy (``prep["model"]``), else
        ``|rhs|``.

    Returns
    -------
    float
        The backward error omega [-].

    Raises
    ------
    RuntimeError
        When omega is above ``_RESIDUAL_TOL_FLOAT64`` (1e-9; the primal and
        the gradient precision are both float64) or ``_RESIDUAL_TOL_FLOAT32``
        (3e-2; one of them is float32). For the nonlinear lifting line the
        limit is at least 100 times the solver tolerance.

    Notes
    -----
    In float32 this is a coarse check: it detects only large errors of a
    boundary condition (backward error above 3e-2). The backward error of a
    correct state is then set by the float32 data of *A* and *rhs*. On a
    lifting line with many strips it is larger than the value of a small
    defect. :func:`_residual_check_float64` then checks the same state
    against a float64 assembly of the system.
    """
    tol = _residual_check_limit(prep)
    if rhs_terms is None and prep.get("model") is not None:
        rhs_terms = prep["model"].b.get("_rhs_terms")
    omega = _state_backward_error(prep, A, rhs, g, rhs_terms, tol)
    if not math.isfinite(omega) or omega > tol:
        raise RuntimeError(
            f"The production circulation does not solve the system of the reference copy: "
            f"the backward error is {omega:.3g} (limit {tol:g}). A term of the boundary "
            "condition of the reference copy differs from the production solve. "
            "The gradient would not be the gradient of the reported result.")
    return omega


def _float64_check_limit(prep: dict) -> float:
    """Return the limit of :func:`_residual_check_float64` [-].

    By the theorem of Oettli and Prager (1964; Higham 2002, theorem 7.3),
    the backward error of a state is the smallest relative perturbation of
    the terms of A and rhs for which the state solves the system exactly. So
    the backward error of the production state is not larger than the largest
    relative difference between the terms of the production data and those of
    the float64 data, plus the residual of the production solve:

    * A float64 production solve (CPU, or GPU in float64): the data are
      float64, and the limit is ``_RESIDUAL_TOL_FLOAT64`` (1e-9). The
      residual of the solve is at the round-off of the largest row scale, so
      the scale of a row has a floor (see :func:`_backward_error`). A
      correct state is far below the limit.
    * A float32 production solve (GPU pipelines in float32): the solve
      refines the solution with float64 residuals until it solves the
      float32 matrix far below its round-off (see :mod:`ventorum.gpu.engine`),
      and the right-hand side is float64. The backward error is then the
      float32 error of the matrix in one row, summed over the row with the
      circulation as weight, relative to the scale of the row. A row is
      the sum of the induced velocities of the filaments of all horseshoes
      or strips (with their mirror and ground images), each from the float64
      point differences rounded once to float32 and about 15 float32
      operations (cross product, squared norms, dot products, a division, a
      square root). With the standard model of floating-point arithmetic the
      relative error of k operations is at most about ``k u`` (Higham 2002,
      lemma 3.1), ``u = 2^-24``. With 16 roundings for one filament and 16
      for the sums, this gives the round-off floor
      ``_RESIDUAL_FLOOR_FLOAT32`` = 32 u = 1.9e-6.

      This is a level for a row, not for one entry. The entry of a far
      horseshoe is the small difference between the velocities of its two
      legs, so its relative error can be much larger. In a row with load,
      the entries of the near vortices set the scale, and the far
      entries are small. In a row almost without load, the floor of the row
      scale covers this error.

      One error is not in this level. The vector from the end of a
      chordwise leg to a control point is the float32 difference of the
      vector from the start of the leg and the length of the leg. On a swept
      wing, the last control point of a strip can have the same x as the end
      of a leg of this strip. With n_c equal chordwise rows, its distance from
      this end is then ``c / (4 n_c tan(sweep))``, and the relative error of
      the vector grows with ``n_c tan(sweep)``. The limit is therefore
      ``_RESIDUAL_LIMIT_FLOAT32`` (1e-5), and a state between the floor and
      the limit gets a note (:func:`_bc_check_notes`).

    Both limits come from measured values of correct states and of defective
    reference copies (``validation/gradient_check_scale.py``; see "Limits of
    the backward-error checks" in the theory manual). The V1 check
    (:func:`ventorum.sensitivity.viscous._residual_limit`) uses the same
    limits.

    For the nonlinear lifting line, the limit is at least 100 times the
    solver tolerance, as for the coarse check: the solve stops there.

    References
    ----------
    N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
    SIAM, 2002, lemma 3.1 and theorem 7.3.
    """
    single = prep["precision_primal"] != "float64"
    return _with_solver_tolerance(_RESIDUAL_LIMIT_FLOAT32 if single else _RESIDUAL_TOL_FLOAT64, prep)


def _float64_check_floor(prep: dict) -> float:
    """Return the level [-] of :func:`_residual_check_float64` below which a state gets no note.

    A float32 production state has the round-off floor
    ``_RESIDUAL_FLOOR_FLOAT32`` (see :func:`_float64_check_limit`), for the
    nonlinear lifting line at least 100 times the solver tolerance. A
    float64 state gets no note: the level is the limit.
    """
    if prep["precision_primal"] == "float64":
        return _float64_check_limit(prep)
    return _with_solver_tolerance(_RESIDUAL_FLOOR_FLOAT32, prep)


def float64_check_system(prep: dict, with_terms: bool = False, layout: dict | None = None) -> tuple:
    """Assemble the system of the reference copy once in float64, for the check only.

    The reference model is built again from the geometry of the production
    lattice with float64 tensors, on the device of the gradients, and one
    system-only pass at the base point gives the system. The compiled
    backend of the gradients assembles the rows. A reference gradient
    call uses the default compiled backend of its device when available.
    Otherwise the check keeps the PyTorch fallback.
    Nothing is solved. The production circulation is the state of the
    check, and the gradient computation keeps its precision.

    Parameters
    ----------
    prep : dict
        Case of :func:`_prepare_case`.
    with_terms : bool, optional
        If True, also return the magnitude of the terms of each
        right-hand-side row before they cancel (see :func:`_backward_error`).
    layout : dict or None, optional
        Layout of the reference copy (see :func:`_reference_layout`). None
        takes ``prep["reference_layout"]``, the layout that the reference
        copy of the same gradient call (``prep["model"]``) was built from.
        The build uses a layout only when it was made from the aircraft,
        settings and lattice objects of *prep* and its symmetry flag; else
        it makes a new layout from the lattice. A *prep* without a layout
        also makes a new one.

    Returns
    -------
    A : torch.Tensor
        System matrix in float64 (the Newton Jacobian for the nonlinear
        lifting line).
    rhs : torch.Tensor
        Right-hand side in float64.
    g : torch.Tensor
        Production circulation per unknown [m^2/s] in float64.
    rhs_terms : torch.Tensor or None
        Only with *with_terms*: the magnitude of the right-hand-side terms
        per row (unit of *rhs*), or None when the model does not give it.
    """
    import torch

    from ventorum.sensitivity.kernels import default_backend

    if layout is None:
        layout = prep.get("reference_layout")
    model, base = build_reference(prep["aircraft"], prep["condition"], prep["settings"], prep["lattice"],
                                  prep["axes"], prep["device"], "float64", prep["symmetric"], layout=layout,
                                  onset_strips=prep["result"].details.get("onset_speed_strips"))
    model.b["rates"] = bool(prep["model"].b.get("rates", False))
    backend = prep["model"].b.get("vjp_backend") or default_backend(prep["device"])
    model.b["vjp_backend"] = None if backend == "torch" else backend
    t = make_input_tensors(model, base, (), prep["device"], "float64", prep)
    g = torch.as_tensor(np.ascontiguousarray(prep["g_unknown"]), dtype=torch.float64,
                        device=model.b["device"])
    with torch.no_grad():
        _, A, rhs = model.forward(t, g, system_only=True)
    if with_terms:
        return A, rhs, g, model.b.get("_rhs_terms")
    return A, rhs, g


def _residual_check_float64(prep: dict, system: tuple | None = None) -> float:
    """Check the production circulation against a float64 assembly of the system.

    The coarse check of :func:`_residual_check` uses the system of the
    reference copy in the gradient precision. In float32 its data limit it
    to errors above 3e-2. This check assembles the system once in float64
    (:func:`float64_check_system`) and computes the componentwise backward
    error (Oettli and Prager 1964) of the production circulation in it. The
    limit follows the precision of the production state
    (:func:`_float64_check_limit`), not the float32 data of the reference
    copy.

    Parameters
    ----------
    prep : dict
        Case of :func:`_prepare_case`.
    system : tuple or None, optional
        ``(A, rhs, g)`` or ``(A, rhs, g, rhs_terms)`` in float64; None
        assembles it with :func:`float64_check_system`. Without
        ``rhs_terms`` the tolerance of the right-hand side is ``|rhs|``
        (see :func:`_backward_error`). The scale of the matrix comes from
        the reference copy of *prep* (see :func:`_state_backward_error`).

    Returns
    -------
    float
        The backward error omega [-] in the float64 system.

    Raises
    ------
    RuntimeError
        When omega is above the limit of :func:`_float64_check_limit`.
    """
    if system is None:
        system = float64_check_system(prep, with_terms=True)
    A, rhs, g = system[:3]
    rhs_terms = system[3] if len(system) > 3 else None
    tol = _float64_check_limit(prep)
    omega = _state_backward_error(prep, A, rhs, g, rhs_terms, _float64_check_floor(prep))
    if not math.isfinite(omega) or omega > tol:
        advice = "" if prep["precision_primal"] == "float64" else f" {_FLOAT64_ADVICE}"
        raise RuntimeError(
            f"The production circulation does not solve the float64 system of the reference copy: "
            f"the backward error is {omega:.3g} (limit {tol:.3g} for a {prep['precision_primal']} "
            "production state). A term of the boundary condition of the reference copy differs from "
            "the production solve. "
            f"The gradient would not be the gradient of the reported result.{advice}")
    return omega


def _above_floor_note(omega: float, system: str) -> str:
    """Return the note of a float32 production state above the round-off floor of its backward-error check.

    Parameters
    ----------
    omega : float
        Backward error of the state [-].
    system : str
        Name of the production system that the reference copy must equal.
    """
    return (f"The backward error {omega:.2e} of the float32 production state is above the float32 round-off "
            f"floor {_RESIDUAL_FLOOR_FLOAT32:.2g}. The float32 round-off of a lattice with a very high sweep, or of a "
            "surface almost without load beside a loaded one, can reach this level, and so does a reference copy "
            f"that differs from {system} by this relative amount. Repeat in float64 "
            "(ventorum.gpu.set_precision('float64') or the CPU): the production state then has no float32 round-off.")


def _bc_check_notes(prep: dict) -> list[str]:
    """Return the notes of the boundary-condition checks: the backward errors, and a float32 state above the floor."""
    if "bc_backward_error" not in prep:
        return []
    coarse = float(prep["bc_backward_error"])
    weak = []
    if prep.get("bc_weak_rows"):
        weak = [f"In {prep['bc_weak_rows']} equations of the boundary-condition check, all terms are below "
                f"{_ROW_SCALE_FLOOR:g} of the largest equation (a surface almost without load beside a loaded one). The "
                "check hardly sees an error of the reference copy there."]
    if "bc_backward_error_float64" not in prep:
        return [f"Boundary-condition check: backward error {coarse:.2e} of the production state in the "
                f"float64 system of the reference copy (limit {_residual_check_limit(prep):g}).", *weak]
    fine = float(prep["bc_backward_error_float64"])
    notes = [f"Boundary-condition checks: backward error {coarse:.2e} of the production state in the "
             f"{prep['precision']} system of the reference copy (coarse check, limit "
             f"{_residual_check_limit(prep):g}), and {fine:.2e} in a float64 assembly of the same system "
             f"(limit {_float64_check_limit(prep):.2e})."]
    if fine > _float64_check_floor(prep):
        notes.append(_above_floor_note(fine, "the production system"))
    return notes + weak


def _forward_check(prep: dict, outputs: dict, prod: dict[str, float],
                   vectors: tuple[str, ...], A: Any = None, rhs: Any = None,
                   g: Any = None) -> float:
    """Compare the differentiated model with the production result.

    With *A*, *rhs* and *g* given, :func:`_residual_check` also checks that
    the production circulation solves the system of the reference copy.
    When the gradient or the production solve is in float32, that check is
    coarse, and :func:`_residual_check_float64` also checks the production
    circulation against a float64 assembly of the system. That assembly
    takes the layout of the reference copy of the same call
    (``prep["reference_layout"]``), so the work that does not depend on the
    precision is not done again.

    Returns the largest relative difference (``forward_mismatch``). Raises
    RuntimeError with the output names when it is above 1e-10 (the primal
    and the gradient precision are both float64) or 1e-4 (one of them is
    float32).

    The difference of CDi, CDp and CD is relative to the production value
    of each. CL and CY are components of one force vector, and Cl, Cm and
    Cn are components of one moment vector: their differences are relative
    to the largest production magnitude of the components of the same
    vector (the normwise relative error of the vector). The force scale
    has the lower limit ``_FORCE_SCALE_FLOOR``, the lift coefficient of a
    1 deg angle on the thin-airfoil lift slope (about 0.11): at zero lift
    (a symmetric wing at alpha 0) all force components are zero or at the
    round-off. The round-off of a
    vector component is relative to the vector, so a small component (CY
    in a small sideslip, or CY, Cl and Cn of a symmetric state, which are
    zero by symmetry) has no relative scale of its own. The moment scale
    is not smaller than the force scale, so a moment vector that is zero
    as a whole (all its components at the round-off) does not give a
    false mismatch. An output with an exact zero production value (for
    example CDp with Cd0 = 0) uses the force scale.

    A requested vector output (``strip_force`` [N], ``section_cl``) is
    compared with its production array: the largest difference relative
    to the largest production magnitude of the array, because single
    components go through zero along the span.
    """
    precision = prep["precision"]
    both64 = precision == "float64" and prep["precision_primal"] == "float64"
    tol = 1e-10 if both64 else 1e-4
    # The floor keeps a scale at zero lift: max(|CL|, |CY|) is then zero or
    # at the round-off, and the relative difference of a round-off value
    # has no meaning (see _FORCE_SCALE_FLOOR).
    force_scale = max(max(abs(prod[k]) for k in _FORCE_VECTOR), _FORCE_SCALE_FLOOR)
    # The force scale is the lower limit of the moment scale: a moment is a
    # sum of forces times arms, so its round-off is at most of the order of
    # the round-off of the forces. A state whose whole moment vector is zero
    # by geometry (reference point on the quarter-chord line of a straight
    # wing) has moments at the round-off only, with no relative scale.
    moment_scale = max(max(abs(prod[k]) for k in _MOMENT_VECTOR), force_scale)
    worst = 0.0
    bad = []
    for k, p in prod.items():
        r = float(outputs[k].detach().cpu())
        if not (math.isfinite(r) and math.isfinite(p)):
            worst = float("inf")
            bad.append(k)
            continue
        if k in _FORCE_VECTOR:
            denom = force_scale
        elif k in _MOMENT_VECTOR:
            denom = moment_scale
        else:
            denom = abs(p) if p != 0.0 else force_scale
        rel = abs(r - p) / denom if denom > 0.0 else (0.0 if r == p else float("inf"))
        worst = max(worst, rel)
        if rel > tol:
            bad.append(k)
    for k, arr in _production_vectors(prep, vectors).items():
        r = outputs[k].detach().cpu().numpy().reshape(arr.shape)
        scale = float(np.max(np.abs(arr)))
        diff = float(np.max(np.abs(r - arr)))
        rel = diff / scale if scale > 0.0 else (0.0 if diff == 0.0 else float("inf"))
        if not np.isfinite(rel):
            rel = float("inf")
        worst = max(worst, rel)
        if rel > tol:
            bad.append(k)
    if bad:
        raise RuntimeError(
            f"The reference copy differs from the production result above {tol:g} "
            f"(outputs: {', '.join(bad)}; worst {worst:.3g}). "
            "The gradient would not be the gradient of the reported result.")
    if A is not None:
        prep["bc_backward_error"] = _residual_check(prep, A, rhs, g)
        if not (precision == "float64" and prep["precision_primal"] == "float64"):
            prep["bc_backward_error_float64"] = _residual_check_float64(prep)
    return worst


def _production_vectors(prep: dict, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return the production arrays of the vector outputs in *names*."""
    loads = prep["result"].details["loads"]
    out = {}
    if "strip_force" in names:
        out["strip_force"] = np.asarray(loads.strip_force, dtype=float)
    if "section_cl" in names:
        out["section_cl"] = np.concatenate([np.asarray(sp.Cl, dtype=float) for sp in loads.spanwise])
    return out


def _production_values(prep: dict) -> dict[str, float]:
    """Return the production scalar values in the requested axes."""
    prod = {
        "CL": float(prep["result"].totals.CL),
        "CY": float(prep["result"].totals.CY),
        "CDi": float(prep["result"].totals.CDi),
        "CDp": float(prep["result"].totals.CDp if prep["result"].totals.CDp is not None else 0.0),
        "CD": float(prep["result"].totals.CD_total
                    if prep["result"].totals.CD_total is not None
                    else prep["result"].totals.CDi),
    }
    m = prep["result"].moments(prep["axes"])
    prod["Cl"] = float(m["Cl"])
    prod["Cm"] = float(m["Cm"])
    prod["Cn"] = float(m["Cn"])
    return prod


# Distance [rad] within which a section angle is on a table point of a
# tabulated polar (the result notes name these strips).
_TABLE_POINT_TOL = 1e-12

LLT_NODE_NOTE = (
    "Lifting-line node gradients: the vortex core uses the distance to the finite filament. "
    "The derivatives keep the choice of quarter-chord or three-quarter-chord points fixed "
    "on each surface. They do not apply across a change of that choice. "
    "Use the vortex lattice for chordwise shape changes.")


def _unknown_strips(b: dict, unknowns: Any) -> list[int]:
    """Return the sorted strips of the panels of the unknowns *unknowns*.

    With the folded symmetric system one unknown holds a right-half panel
    and its mirror panel, so the strips of both halves are returned. The
    strip numbers are the strip numbers of the full lattice.
    """
    col = np.asarray(b["panel_column_full"].cpu())
    strip = np.asarray(b["panel_strip"].cpu())
    sel = np.isin(col, np.asarray(unknowns, dtype=np.int64))
    return sorted({int(k) for k in strip[sel]})


def _table_notes(model: TorchReference) -> list[str]:
    """Return the notes on the strips of tabulated polars at a table point or outside the table."""
    b = model.b
    tables = b.get("tables") or []
    if not tables:
        return []
    at_point: set[int] = set()
    outside: set[int] = set()
    pairs = []
    rec_s = b.get("_table_alpha") or []
    for tab, a in zip(tables, rec_s):
        pairs.append((tab, np.asarray(tab["strips"].cpu()), np.asarray(a.cpu(), dtype=float)))
    rec_u = b.get("_table_alpha_unknowns") or []
    for tab, a in zip(tables, rec_u):
        pos = np.asarray(tab["unknowns"].cpu())
        # One unknown can hold the strips of both halves (folded system).
        pairs.append((tab, [_unknown_strips(b, [u]) for u in pos], np.asarray(a.cpu(), dtype=float)))
    for tab, strips, a in pairs:
        ta = tab["table_alpha"]
        for s, v in zip(strips, a):
            group = s if isinstance(s, list) else [int(s)]
            if v < ta[0] or v > ta[-1]:
                outside.update(group)
            elif float(np.min(np.abs(ta - v))) <= _TABLE_POINT_TOL * max(1.0, abs(v)):
                at_point.update(group)
    notes = []
    if at_point:
        notes.append(
            "Tabulated polars: the section angle of strip(s) "
            f"{sorted(at_point)} is on a table point; the gradient uses the one-sided derivative "
            "of the interpolation (the interval to the right of the point).")
    if outside:
        notes.append(
            "Tabulated polars: the section angle of strip(s) "
            f"{sorted(outside)} is outside the table; the polar keeps its end value there, so its "
            "derivative with the angle is zero.")
    return notes


def _nonlinear_notes(model: TorchReference) -> list[str]:
    """Return the notes of the nonlinear lifting line and warn past the maximum lift."""
    import warnings

    b = model.b
    if b.get("solver") != "nonlinear":
        return []
    notes = ["Nonlinear lifting line: the adjoint uses the Newton Jacobian dR/dG of the section "
             "relation at the converged state (Drela 2006, eq. 16, in the section plane of each strip)."]
    if b.get("onset_strips") is not None:
        strips = _unknown_strips(b, np.flatnonzero(b["onset_strips"].cpu().numpy()))
        notes.append(f"Strip(s) {strips} have the chordwise speed of the free stream in the section relation. The "
                     "gradient keeps this set of strips.")
    slope = b.get("_nl_slope")
    if slope is not None:
        dcl = np.asarray(slope.cpu(), dtype=float)
        # A section angle outside a table has a zero slope (the polar keeps
        # its end value): the outside-table note of _table_notes covers it,
        # and it is not a state past the maximum lift.
        outside = np.zeros(dcl.shape, dtype=bool)
        for tab, a in zip(b.get("tables") or [], b.get("_table_alpha_unknowns") or []):
            pos = np.asarray(tab["unknowns"].cpu())
            v = np.asarray(a.cpu(), dtype=float)
            ta = tab["table_alpha"]
            outside[pos] |= (v < ta[0]) | (v > ta[-1])
        bad = _unknown_strips(b, np.flatnonzero((dcl <= 0.0) & ~outside))
        if bad:
            msg = (f"Past the maximum lift: the section lift slope is zero or negative on strip(s) {bad}. "
                   "The gradient is local, and the solution may not be unique.")
            notes.append(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
    res = b.get("_nl_residual")
    if res is not None:
        worst = float(np.max(np.abs(res.cpu().numpy())))
        notes.append(f"Section Cl residual of the converged state: {worst:.2e}.")
    return notes


def _backend_notes(prep: dict) -> list[str]:
    """Return the notes of the VJP backend after a pass: other kernels than the selected Tenuon kernels ran."""
    from ventorum.sensitivity.kernels import tenuon_leg_node_note

    notes = [prep["backend_note"]] if prep.get("backend_note") else []
    # The forward pass of the model sets the topology of the legs.
    source_ids = prep["model"].b.get("_src_ids") or {}
    if prep["partials"] == "kernels:tenuon" and prep["device"] == "cuda" and source_ids.get("kink") is not None:
        notes.append(tenuon_leg_node_note())
    return notes


def _case_notes(prep: dict, ins: tuple[str, ...]) -> list[str]:
    """Return the notes of the configuration: controls, nonlinear lifting line, tables, node caveat."""
    model: TorchReference = prep["model"]
    notes: list[str] = []
    if "controls" in ins:
        if model.b.get("ctrl_chord") is not None:
            notes.append(
                "Controls (chordwise mode): the derivative per unit deflection [1/rad] turns the "
                "points and normals of the panels aft of the hinge about the hinge line, including "
                "the trailing edges and the node chain. All controls with one "
                "name move together; the left half of an antisymmetric control moves the opposite way.")
        else:
            notes.append(
                "Controls (section mode): the derivative per unit deflection [1/rad] of the "
                "thin-airfoil deflected section (alpha_L0 - tau delta, Cm0 + dCm/ddelta delta; "
                "Glauert 1926). All controls with one name move together; the left half of an "
                "antisymmetric control moves the opposite way.")
    notes.extend(_nonlinear_notes(model))
    notes.extend(_table_notes(model))
    if "body_model" in model.b:
        notes.append("The body geometry and the set of surfaces that receive body wash stay fixed.")
    if prep["canonical"] in ("linear", "nonlinear") and ("nodes" in ins or "planform" in ins):
        notes.append(LLT_NODE_NOTE)
    return notes


def _height_notes(prep: dict, outs: tuple[str, ...], ins: tuple[str, ...]) -> list[str]:
    """Return the rating of the moment derivatives of a lifting line with respect to the height."""
    from ventorum.core.trust import _height_moment_names, _lifting_line_height_note

    names = [o for o in _height_moment_names(prep["axes"], float(prep["condition"].beta)) if o in outs]
    if "h" not in ins or not names:
        return []
    note = _lifting_line_height_note(prep["canonical"], f"the derivative of {' and '.join(names)} with respect to h")
    return [] if note is None else [note]


def _rate_notes(prep: dict, jacobian: dict, outs: tuple[str, ...], ins: tuple[str, ...]) -> list[str]:
    """Return the nondimensional rate derivatives of the outputs as notes.

    The nondimensional rates are p b/(2V), q c/(2V) and r b/(2V), with the
    reference values of the case (as :func:`ventorum.rate_derivatives`).
    """
    rates = [w for w in RATE_INPUTS if w in ins]
    if not rates:
        return []
    base = prep["base"]
    V = float(base["V_inf"])
    to_hat = {"p": 2.0 * V / float(base["b_ref"]), "q": 2.0 * V / float(base["c_ref"]),
              "r": 2.0 * V / float(base["b_ref"])}
    parts = []
    for o in outs:
        for w in rates:
            parts.append(f"{o}_{w} = {float(jacobian[o][w]) * to_hat[w]:.6g}")
    return [
        "Body rates: quasi-steady rotation about the moment reference point; the jacobian is per "
        "rad/s. Nondimensional derivatives per unit p b/(2V), q c/(2V), r b/(2V) "
        f"(b_ref {float(base['b_ref']):.6g} m, c_ref {float(base['c_ref']):.6g} m; rates in body "
        f"axes, moments in the '{prep['axes']}' axes): " + ", ".join(parts) + "."]


def _pack_jacobian(model: TorchReference, t: dict, gmap: dict, wrt: tuple[str, ...],
                   base: dict, symmetric: bool = False) -> dict:
    """Pack the flat autograd gradients into the jacobian structure.

    With the folded system (*symmetric*), the y-component of the root node
    of each symmetric surface is set to zero. A y-change of the root node
    is the only node change that is not mirrored (the root lies on y = 0),
    so the fold does not cover it. Its exact derivative is zero: the
    geometry with the root at y = +e is the mirror image of the geometry
    with the root at y = -e, and a symmetric output has the same value for
    both, so it is an even function of e. The full system gives this zero
    to round-off.
    """
    j: dict = {}
    if "nodes" in wrt:
        nodes: dict = {}
        for s in model.b["surfaces"]:
            gle = gmap.get(id(t[f"nodes:{s['name']}:le"]))
            gte = gmap.get(id(t[f"nodes:{s['name']}:te"]))
            n_e = int(s["n_edges"])
            nodes[s["name"]] = {
                "le": np.zeros((n_e, 3)) if gle is None else np.asarray(gle, dtype=float).copy(),
                "te": np.zeros((n_e, 3)) if gte is None else np.asarray(gte, dtype=float).copy(),
            }
            if symmetric and s["kind"] == "symmetric":
                nodes[s["name"]]["le"][0, 1] = 0.0
                nodes[s["name"]]["te"][0, 1] = 0.0
        j["nodes"] = nodes
    for key in SCALAR_INPUTS:
        if key in wrt:
            gr = gmap.get(id(t[key])) if t.get(key) is not None else None
            j[key] = 0.0 if gr is None else float(np.asarray(gr, dtype=float))
    if "controls" in wrt:
        ctrl = {}
        for name in base.get("control_names", []):
            gr = gmap.get(id(t[f"controls:{name}"]))
            ctrl[name] = 0.0 if gr is None else float(np.asarray(gr, dtype=float))
        j["controls"] = ctrl
    if "sections" in wrt:
        sec = {}
        for key in ("a0", "alpha_L0", "Cd0", "Cm0"):
            gr = gmap.get(id(t[key]))
            sec[key] = np.zeros_like(base[key]) if gr is None else np.asarray(gr, dtype=float)
        j["sections"] = sec
    if "reference" in wrt:
        ref = {}
        for key in ("S_ref", "b_ref", "c_ref"):
            gr = gmap.get(id(t[key]))
            ref[key] = 0.0 if gr is None else float(np.asarray(gr, dtype=float))
        gr = gmap.get(id(t["ref_point"]))
        ref["ref_point"] = np.zeros(3) if gr is None else np.asarray(gr, dtype=float).reshape(3)
        j["reference"] = ref
    if "planform" in wrt:
        nsec = model.b.get("_planform", {}).get("nsec", {})
        pf: dict = {}
        for name, n_s in nsec.items():
            entry: dict = {}
            for key in ("semi_span", "sweep_le", "dihedral", "incidence"):
                gr = gmap.get(id(t[f"planform:{name}:{key}"]))
                entry[key] = 0.0 if gr is None else float(np.asarray(gr, dtype=float))
            gr = gmap.get(id(t[f"planform:{name}:position"]))
            entry["position"] = (np.zeros(3) if gr is None
                                 else np.asarray(gr, dtype=float).reshape(3).copy())
            secs = []
            for jj in range(int(n_s)):
                d: dict = {}
                for key in ("chord", "twist", "y_frac", "alpha_L0"):
                    tkey = f"planform:{name}:sec{jj}:{key}"
                    gr = gmap.get(id(t[tkey])) if tkey in t else None
                    d[key] = 0.0 if gr is None else float(np.asarray(gr, dtype=float))
                for key in ("x_le", "z_le"):
                    tkey = f"planform:{name}:sec{jj}:{key}"
                    if tkey not in t:
                        d[key] = None
                    else:
                        gr = gmap.get(id(t[tkey]))
                        d[key] = 0.0 if gr is None else float(np.asarray(gr, dtype=float))
                secs.append(d)
            entry["sections"] = secs
            pf[name] = entry
        j["planform"] = pf
    return j


def _is_panel3d(settings: Any) -> bool:
    """Return True when the settings select the 3D panel solver.

    Parameters
    ----------
    settings : SolverSettings or None
        Solver settings (None is the default, the vortex lattice).

    Returns
    -------
    bool
        True for solver_type ``"panel3d"`` (or ``"3dp"``).
    """
    from ventorum.solvers.factory import resolve_solver_type

    return resolve_solver_type(None if settings is None else settings.solver_type) == "panel3d"


#: Defaults of the V1 coupling settings of :func:`gradients` and
#: :func:`ventorum.sensitivity.check.check_gradients`. The inviscid path does not
#: use these settings, so without a coupling a value other than its default
#: raises ``ValueError``.
_V1_SETTING_DEFAULTS = {"decambering": "one_variable", "max_iter": 50, "tol": 1e-6, "relaxation": 1.0}


def _refuse_v1_keywords_without_coupling(**given: Any) -> None:
    """Raise ValueError when a keyword of the V1 coupling is given without a coupling.

    ``polars`` counts as given when it is not None. ``decambering``,
    ``max_iter``, ``tol`` and ``relaxation`` count as given when they differ
    from their defaults (``_V1_SETTING_DEFAULTS``). The inviscid path uses
    none of them, so it would ignore them without a message.

    Parameters
    ----------
    **given : object
        The keywords ``polars``, ``decambering``, ``max_iter``, ``tol`` and
        ``relaxation`` of the call, by name.

    Raises
    ------
    ValueError
        If one or more of these keywords is given. The message names each one.
    """
    names = [name for name, value in given.items()
             if (value is not None if name == "polars" else value != _V1_SETTING_DEFAULTS[name])]
    if not names:
        return
    listed = ", ".join(repr(name) for name in names)
    if len(names) == 1:
        raise ValueError(
            f"The keyword {listed} is used only by the V1 viscous coupling "
            "(coupling='v1'). It was given without a coupling and would be ignored. "
            f"Set coupling='v1' or remove {listed}.")
    raise ValueError(
        f"The keywords {listed} are used only by the V1 viscous coupling "
        "(coupling='v1'). They were given without a coupling and would be ignored. "
        "Set coupling='v1' or remove them.")


def gradients(
    geometry: Any,
    condition: Any,
    settings: Any = None,
    *,
    outputs: tuple[str, ...] = ("CL", "CD", "Cm"),
    wrt: tuple[str, ...] = ("alpha", "nodes"),
    axes: str = "body",
    method: str = "auto",
    coupling: str | None = None,
    polars: Any = None,
    decambering: str = "one_variable",
    max_iter: int = 50,
    tol: float = 1e-6,
    relaxation: float = 1.0,
) -> GradientResult:
    """Compute exact gradients of scalar solver outputs by the discrete adjoint.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry. It is not changed. The mesh topology is fixed.
    condition : FlightCondition
        Flight condition. Angles in rad, height in m.
    settings : SolverSettings or None
        Solver settings: ``"vlm"``, ``"linear"``, ``"nonlinear"`` or
        ``"panel3d"``, with linear or tabulated airfoils, control deflections
        and body rates. The 3D panel solver gives the gradients with respect
        to the flight-condition inputs only (Morino Kutta, fixed geometry; see
        :mod:`ventorum.sensitivity.panel3d_adjoint`). The Fourier solver is
        refused (``GradientScopeError``), and so is a nonlinear solve that
        did not converge.
        A nonzero ``asymmetric_seed`` is refused
        (``GradientScopeError``): the adjoint differentiates the unseeded
        converged state. Hysteresis is not an option of the gradient
        functions.
    outputs : tuple of str
        Scalar outputs from ``"CL", "CY", "CDi", "CDp", "CD", "Cl", "Cm", "Cn"``.
        Vector outputs go through :func:`gradient_vjp`.
    wrt : tuple of str
        Inputs from ``"nodes", "alpha", "beta", "V_inf", "rho", "h", "phi",
        "sections", "reference", "planform", "controls", "p", "q", "r", "mach"``.
        Derivatives with node inputs are taken at a fixed shared-hinge topology.
        With slender bodies, the flight-condition inputs work for all outputs,
        and ``"nodes"`` for the outputs without the load of the bodies in the
        field of the surfaces: not for ``"Cm"``, and not for ``"CL"`` if a
        surface clears a body, a fin crosses it beside its axis or an end of
        the body is inside the chord of a surface (``GradientScopeError``).
        Lengths in m, angles in rad, rates in rad/s, ``y_frac``
        dimensionless, Mach number in [-] per unit Mach. ``"planform"`` gives per surface the semi-span [m],
        sweep_le, dihedral and incidence [rad], position [m] and per-section
        lists (chord [m], twist [rad], x_le [m] or None, z_le [m] or None,
        y_frac [-], alpha_L0 [rad]); it cannot be combined with ``"nodes"``
        and needs linear airfoils. ``"h"`` needs a height in the condition
        (``GradientScopeError`` in free air). ``"controls"`` gives per control name the
        derivative per unit deflection [1/rad] (all controls with one name
        move together). ``"p"``, ``"q"``, ``"r"`` are the body rates
        [rad/s] (flight-dynamics body axes); the notes give the
        nondimensional derivatives. ``"mach"`` gives the derivative per unit
        Mach number [-]; it needs mach set in the condition (at mach 0 the
        derivative is 0, at mach None it is refused).
    axes : str
        Axes of the moments: ``"body"``, ``"stability"`` or ``"wind"``.
    method : str
        Path of the partial derivatives: ``"auto"`` (the ``grad_vjp``
        choice of the machine profile; without a profile the compiled
        kernels: Numba on the CPU, NVIDIA Warp on the GPU), ``"kernels"``
        (the compiled vector-Jacobian-product kernels) or ``"reference"``
        (the PyTorch reference copy). All paths give the same gradients to
        round-off.
    coupling : str or None, optional
        Viscous coupling of the solve: None (default, inviscid), ``"v1"``
        (the alpha-correction coupling, see
        :func:`ventorum.viscous.alpha_correction.solve_viscous`) or
        ``"v2_strip_ibl"`` (refused: no adjoint yet). With ``"v1"`` the
        inputs are ``"alpha", "beta", "V_inf", "rho", "h", "reference"`` and
        ``polars`` is required; ``"nodes"``, ``"planform"``, ``"sections"``,
        ``"controls"``, ``"mach"``, ``"phi"`` and the rates are refused in
        this stage. A polar table or a live polar source that varies with the
        Reynolds number refuses ``"V_inf"`` and ``"rho"``, and with body rates
        also ``"alpha"``, ``"beta"`` and ``"reference"`` because the strip
        Reynolds number uses the local onset speed; a height axis or a
        live polar source that supports ground effect refuses ``"h"``. In
        ground effect such a height-reading polar also refuses ``"alpha"`` and
        ``"reference"``: the ground-plane normal rotates with alpha and its
        offset moves with the reference point, so the strip section images
        and the polar read height change with those inputs, and the adjoint
        freezes that dependence in this stage. With a nonzero bank angle the
        ground normal also rotates with beta, so ``"beta"`` is refused too; at
        zero bank ``"beta"`` stays available because the ground normal does not
        depend on beta. With body rates the correction column uses the local
        strip onset, so the ``"reference"`` gradient includes the rotation centre
        (the moment reference point). The 3D panel solver is refused too. A
        vortex lattice with ``fixed_control_points=True`` gives the gradient
        for every section lift slope: the coupling and the reference copy keep
        the fixed control points (three quarters of each panel) without the
        section slope rows (the modified alpha method, see the theory page of
        the V1 coupling).
    polars : object, optional
        Section polars of the V1 coupling (see :func:`~ventorum.viscous.alpha_correction.solve_viscous`).
        Used only with ``coupling='v1'``; a non-None value without a coupling raises
        ``ValueError``.
    decambering : str, optional
        Decambering mode of the V1 coupling: ``"one_variable"`` (default).
        ``"two_variable"``, ``"moment_only"`` and ``"fixed_lift"`` are refused
        in this stage. Used only with ``coupling='v1'``; another value without
        a coupling raises ``ValueError``.
    max_iter, tol, relaxation : int, float, float, optional
        Settings of the V1 coupling solve: the iteration limit (default 50),
        the tolerance (default 1e-6) and the relaxation factor (default 1.0).
        Used only with ``coupling='v1'``; a value other than the default
        without a coupling raises ``ValueError``.

    Returns
    -------
    GradientResult
        Values, jacobian, device, precisions, method, path of the partials,
        forward mismatch, solve counts, symmetry flag and notes.

    Raises
    ------
    ValueError
        For an unknown output or input name, a refused configuration, a
        non-finite input, or a V1 coupling keyword given without a coupling.
        With ``coupling="v1"`` also
        :class:`~ventorum.sensitivity.errors.GradientScopeError` (a
        ``ValueError``) when the production state does not solve the
        lattice system of the reference copy (the backward-error check of
        the V1 state).
    RuntimeError
        When the reference copy differs from the production result above
        the tolerance: the gradient would not match the reported result.
    """
    outs, ins = _check_names(outputs, wrt)
    if coupling is None:
        _refuse_v1_keywords_without_coupling(
            polars=polars, decambering=decambering, max_iter=max_iter, tol=tol,
            relaxation=relaxation)
    if _is_panel3d(settings):
        # Stage B: the 3D panel adjoint of the flight-condition inputs. The
        # dispatch comes before the generic vector-output check: gradient_vjp
        # refuses the panel solver, so the panel message must name the covered
        # outputs instead of recommending it.
        if coupling is not None:
            raise GradientScopeError(
                "The 3D panel solver has no adjoint of a viscous coupling in this "
                f"stage (coupling={coupling!r}): use the vortex lattice or the "
                "lifting line for the coupling gradients.")
        if method != "auto":
            raise GradientScopeError(
                f"The 3D panel adjoint has one path of the partial derivatives; "
                f"method={method!r} is not available for it. Use method='auto'.")
        from ventorum.sensitivity.panel3d_adjoint import gradients_panel3d

        return gradients_panel3d(
            geometry, condition, settings, outputs=outs, wrt=ins, axes=axes,
        )
    for o in outs:
        if o in VECTOR_OUTPUTS:
            raise ValueError(
                f"Output {o!r} is a vector output; use gradient_vjp with seeds.")
    if coupling is not None:
        if polars is None:
            raise ValueError("The V1 coupling needs the section polars ('polars').")
        if coupling != "v1":
            raise GradientScopeError(
                f"The viscous adjoint of coupling {coupling!r} is not available yet; "
                "only 'v1' is (see the notes of the gradient documentation).")
        from ventorum.sensitivity.viscous import viscous_gradients

        return viscous_gradients(
            geometry, condition, settings, polars=polars, outputs=outs, wrt=ins, axes=axes,
            method=method, decambering=decambering, max_iter=max_iter, tol=tol,
            relaxation=relaxation)
    prep = _prepare_case(geometry, condition, settings, axes, ins, outs, method)

    def _make(outputs: dict) -> list:
        return [(o, outputs[o]) for o in outs]

    values, jacobian, worst, n_adj = _adjoint_solve(prep, ins, _make)
    notes = [
        "Discrete adjoint of the production solve (Martins and Hwang 2013; Martins and Ning 2021, ch. 6).",
        "The mesh topology is fixed (spanwise stations, chordwise count and fractions).",
    ]
    if "nodes" in ins:
        notes.append("Derivatives with node inputs are taken at a fixed shared-hinge topology.")
    if "planform" in ins:
        notes.append(
            "The planform chain runs through a differentiable port of the geometry builder: "
            "the spanwise stations move with the parameters, their count does not change. "
            "Root and tip span fractions are pinned (0 and 1); symmetric surfaces must "
            "keep position y at 0.")
        if prep["production_symmetric"]:
            notes.append("Planform inputs use the full system, also for symmetric cases.")
        notes.extend(prep["model"].b.get("_planform", {}).get("notes", []))
    notes.extend(_case_notes(prep, ins))
    notes.extend(_height_notes(prep, outs, ins))
    notes.extend(_bc_check_notes(prep))
    notes.extend(_rate_notes(prep, jacobian, outs, ins))
    if bool(prep["model"].b.get("mach_active", False)):
        notes.append(
            "Compressibility correction (mach > 0): the Prandtl-Glauert stretch "
            "about the moment reference point is in the differentiable reference; "
            "the chain rule includes the change of the stretched geometry with "
            "alpha, beta and mach. The Trefftz plane is unchanged.")
    if prep["precision"] == "float32":
        notes.append(
            "Float32 gradients: the gradient gate of float32 is 1e-3 relative; check_gradients uses "
            "this tolerance by default for float32 gradients.")
        if _cpu_kernels_in_float64(prep["partials"]):
            notes.append(CPU_KERNELS_FLOAT64_NOTE)
    notes.extend(_backend_notes(prep))
    from ventorum.gpu.memory import combined_memory_notes

    notes.extend(combined_memory_notes([prep["result"].details.get("notes", ())]))
    return GradientResult(
        values=values, jacobian=jacobian, device=prep["device"],
        precision_primal=prep["precision_primal"], precision_gradient=prep["precision"],
        partials=prep["partials"], forward_mismatch=worst, n_adjoint=n_adj,
        n_solves=1 + prep.get("control_join_solves", 0),
        symmetric=prep["symmetric"], notes=notes)


def _check_seed_shapes(prep: dict, seeds: dict) -> None:
    """Raise ValueError when a seed does not have the shape of its output.

    A scalar output takes a scalar weight. A vector output takes an array
    with the shape of the production array: (n_strips, 3) for
    ``"strip_force"`` and (n_strips,) for ``"section_cl"``. The weighted
    sum broadcasts the seed with the output, so a seed of another shape
    (for example (n_strips, 1)) would give a wrong gradient without an
    error.
    """
    vectors = tuple(o for o in seeds if o in VECTOR_OUTPUTS)
    shapes = {k: arr.shape for k, arr in _production_vectors(prep, vectors).items()}
    for o, w in seeds.items():
        got = np.shape(w)
        want = shapes.get(o, ())
        if got != want:
            raise ValueError(
                f"The seed of output {o!r} has the shape {got}; it must have the shape {want} "
                "(a float for a scalar output, (n_strips, 3) for 'strip_force', "
                "(n_strips,) for 'section_cl').")


def gradient_vjp(
    geometry: Any,
    condition: Any,
    settings: Any = None,
    *,
    seeds: dict,
    wrt: tuple[str, ...] = ("alpha", "nodes"),
    axes: str = "body",
    method: str = "auto",
) -> dict:
    """Compute the gradient of a weighted sum of outputs (vector-Jacobian product).

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry. It is not changed.
    condition : FlightCondition
        Flight condition.
    settings : SolverSettings or None
        Solver settings (same limits as :func:`gradients`).
    seeds : dict
        Output name to weight: a float for scalar outputs, an array of
        shape (n_strips, 3) for ``"strip_force"`` and (n_strips,) for
        ``"section_cl"``.
    wrt : tuple of str
        Inputs, as in :func:`gradients`.
    axes : str
        Axes of the moments.
    method : str
        Path of the partial derivatives, as in :func:`gradients`.

    Returns
    -------
    dict
        Gradient of the weighted sum, same input structure as the jacobian
        of :func:`gradients`. When a lifting line gives the derivative of
        Cm with respect to the height, a RuntimeWarning gives its rating
        UNRELIABLE (:func:`gradients` gives it as a note).

    Raises
    ------
    ValueError
        For an unknown output or input name, a refused configuration, a
        non-finite input, or a seed that does not have the shape of its
        output.
    """
    if not seeds:
        raise ValueError(f"seeds must name at least one output; use one of {list(ALL_OUTPUTS)}.")
    for o in seeds:
        if o not in ALL_OUTPUTS:
            raise ValueError(f"Unknown output {o!r}; use one of {list(ALL_OUTPUTS)}.")
    _, ins = _check_names(tuple(seeds), wrt)
    prep = _prepare_case(geometry, condition, settings, axes, ins, tuple(seeds), method)
    _check_seed_shapes(prep, seeds)
    from ventorum.sensitivity.kernels import get_forced_backend

    if prep["backend_note"] and get_forced_backend() == "tenuon":
        # This function returns no notes: tell the user who forced Tenuon that other kernels run.
        warnings.warn(prep["backend_note"], RuntimeWarning, stacklevel=2)
    import torch

    model: TorchReference = prep["model"]

    def _make(outputs: dict) -> list:
        total = None
        for o, w in seeds.items():
            f = outputs[o]
            if o in SCALAR_OUTPUTS:
                term = float(w) * f
            else:
                wt = torch.as_tensor(np.ascontiguousarray(np.asarray(w)).copy(),
                                     dtype=model.b["dtype"], device=model.b["device"])
                term = (wt * f).sum()
            total = term if total is None else total + term
        assert total is not None
        return [("__vjp__", total)]

    vectors = tuple(o for o in seeds if o in VECTOR_OUTPUTS)
    _, jacobian, _, _ = _adjoint_solve(prep, ins, _make, vectors=vectors)
    # The warning past the maximum lift of the nonlinear lifting line.
    _nonlinear_notes(model)
    # The product has no notes: the rating of the height derivative is a warning.
    used = tuple(o for o, w in seeds.items() if np.any(np.asarray(w) != 0.0))
    for note in _height_notes(prep, used, ins):
        warnings.warn(note, RuntimeWarning, stacklevel=2)
    return jacobian["__vjp__"]

