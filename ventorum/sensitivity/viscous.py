# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Adjoint gradients of the V1 viscous coupling on the lattice solvers.

The converged decambering loop is an implicit function of the inputs: the
strip residual of the coupling is ``r(delta, x) = 0`` (see
:mod:`ventorum.viscous.alpha_correction`). At a converged state the
implicit-function theorem gives the derivative of an output ``f`` as

    df/dx = df/dx|delta - lambda . dr/dx,    J^T lambda = (df/ddelta)^T,

with the coupling Jacobian ``J = dr/ddelta``. The derivative at fixed
correction is the derivative of the coupled system

    R1 = A g - rhs - B delta = 0      (the lattice solve)
    R2 = cl_inv(g) - cl_v(alpha_v) + cl_offset = 0

with the section angle ``alpha_v = alpha0 + cl_inv / a_sec + delta``. On the
lifting line ``cl_inv`` is on the onset speed in the section plane. The
adjoint of ``R1`` reuses the transposed lattice solve of the existing
lattice adjoint (one right-hand side); the adjoint of ``R2`` is a small
dense solve. The lattice part of the derivative is exact (the PyTorch
reference model of :mod:`ventorum.sensitivity.reference`). The section
relation and the right-hand-side column of the correction have a long
analytic chain, so their derivatives are central differences of the
production functions on the perturbed lattice with the same solver.

The reference copy is built from the production lattice, so it has the
control points of the coupling. With ``fixed_control_points=True`` the
vortex-lattice coupling keeps the control points at three quarters of each
panel and assembles the raw influence matrix, without the section slope rows
of the inviscid fixed-point solve: a clean strip of the lattice has the
section lift slope 2 pi, and the section polar supplies the lift law
through the correction. This is the modified alpha method (Proulx-Cabana
et al. 2022, section 2.7; Gallay and Laurendeau 2015). The reference copy
then has no section slope rows either. Each gradient call checks that the
production state solves the lattice system ``R1 = 0`` of the reference
copy, and that the production response to one equal correction of all
strips solves the same system: the componentwise backward errors (Oettli
and Prager 1964; Higham 2002, theorem 7.3) must be below the limit of
:func:`_residual_limit` (1e-9 for a float64 production solve and 1e-5 for a
float32 one).

References
----------
* J. R. R. A. Martins and J. T. Hwang, "Review and unification of methods
  for computing derivatives of multidisciplinary computational models",
  AIAA Journal 51(11), 2013, pp. 2582-2599.
* J. R. R. A. Martins and A. Ning, "Engineering Design Optimization",
  Cambridge University Press, 2021, ch. 6.
* V. Proulx-Cabana, M. T. Nguyen, S. Prothin, G. Michon and E. Laurendeau,
  "A Hybrid Non-Linear Unsteady Vortex Lattice-Vortex Particle Method for
  Rotor Blades Aerodynamic Simulations", Fluids 7(2), 81, 2022,
  sections 2.1 and 2.7.
* S. Gallay and E. Laurendeau, "Nonlinear Generalized Lifting-Line Coupling
  Algorithms for Pre/Poststall Flows", AIAA Journal 53(7), 2015,
  pp. 1784-1792.
* W. Oettli and W. Prager, "Compatibility of approximate solution of linear
  equations with given error bounds for coefficients and right-hand sides",
  Numerische Mathematik 6, 1964, pp. 405-409.
* N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed.,
  SIAM, 2002, theorem 7.3.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ventorum.core.datatypes import TabulatedAirfoil
from ventorum.sensitivity.adjoint import (
    _FLOAT64_ADVICE,
    _RESIDUAL_FLOOR_FLOAT32,
    _RESIDUAL_LIMIT_FLOAT32,
    _RESIDUAL_TOL_FLOAT64,
    GradientResult,
    _above_floor_note,
    _adjoint_use_symmetry,
    _airfoil_tables,
    _backend_notes,
    _backward_error,
    _gradient_device,
    _height_notes,
    _matrix_terms,
    _pack_jacobian,
    _production_values,
    _refuse_asymmetric_seed,
    _refuse_configuration,
    _torch_dtype,
)
from ventorum.sensitivity.errors import GradientScopeError

# Inputs of the V1 adjoint.
VISCOUS_WRT = ("alpha", "beta", "V_inf", "rho", "h", "reference")

# Inputs that the V1 adjoint refuses in this stage, with the reason.
_REFUSED_WRT = {
    "nodes": ("the section relation of a node move needs the differentiable chain of the "
              "section solve, which is not in this stage"),
    "planform": "the planform chain has the same missing section chain as the node inputs",
    "sections": ("the reference model parameterizes the section properties differently from "
                 "the coupling, so its derivative of the section airfoils is not the "
                 "production one"),
    "controls": ("the deflection changes the section polar itself (the deflected airfoil), "
                 "and the derivative of the polar is not in this stage"),
    "mach": "the coupling has no compressibility adjoint in this stage",
    "p": "the body rates are not in this stage",
    "q": "the body rates are not in this stage",
    "r": "the body rates are not in this stage",
}

# Relative step of the central differences of the section relation and of the
# correction column: they are smooth functions of a small step.
_FD_STEP = 1e-6

# Lower limit of the reciprocal condition number of the coupling Jacobian [-]
# below which the gradient is refused. A singular J has no adjoint.
_RCOND_LIMIT = 1e-12

# Limit of the relative difference between the loads of the reference copy and
# the production V1 result when the production coupling solve is float64.
_FORWARD_TOL = 1e-8

# Limit of the same difference when the production coupling solve is float32
# (GPU pipelines): the reference copy runs in float64, so its outputs differ
# from the float32 production values by the float32 round-off.
_FORWARD_TOL_FLOAT32 = 1e-4


def _residual_limit(precision_primal: str) -> float:
    """Return the refusal limit [-] of the backward-error check of the V1 state.

    The check (:func:`_coupling_backward_errors`) runs in float64, the
    precision of the V1 adjoint. By the theorem of Oettli and Prager (1964;
    Higham 2002, theorem 7.3), the backward error of a correct production
    state is not larger than the relative difference between the terms of
    the production data and those of the float64 data of the reference copy,
    plus the residual of the production solve.

    The limits are those of the float64 check of the inviscid gradients
    (:func:`ventorum.sensitivity.adjoint._float64_check_limit`):

    * A float64 production solve (CPU or GPU): the limit is 1e-9
      (``_RESIDUAL_TOL_FLOAT64``). It is not a round-off level: a correct
      state is at the float64 round-off, far below the limit.
    * A float32 production solve (GPU pipelines): the limit is 1e-5
      (``_RESIDUAL_LIMIT_FLOAT32``). This solve refines its solution with
      float64 residuals against its matrix of float32 entries
      (:mod:`ventorum.gpu.viscous_lattice`), so a correct state is at the
      float32 error of the rows of this matrix. Above the round-off floor of
      this error (``_RESIDUAL_FLOOR_FLOAT32``, 32 u = 1.9e-6 with u = 2^-24)
      the result has a note.

    The float32 limit is between the largest backward error of a correct
    state and the smallest one of the section slope rows at a0 = 2 pi (a
    former defect of the reference copy). ``validation/v1_backward_error.py``
    measures both values, writes them into the theory manual
    ("Backward-error check of the V1 state") and stops with an error when a
    limit does not separate them. ``validation/gradient_check_scale.py``
    measures random wings and defects of different sizes. The error message
    of a float32 state recommends to repeat the call in float64, where the
    production state has no float32 round-off.

    References
    ----------
    W. Oettli and W. Prager, "Compatibility of approximate solution of linear
    equations with given error bounds for coefficients and right-hand
    sides", Numerische Mathematik 6, 1964, pp. 405-409. N. J. Higham,
    Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, 2002,
    theorem 7.3.
    """
    if precision_primal == "float64":
        return _RESIDUAL_TOL_FLOAT64
    return _RESIDUAL_LIMIT_FLOAT32


def _coupling_backward_errors(model: Any, t: dict, A: Any, rhs: Any, g: Any, B: Any, delta: Any,
                              G: Any, enough: float) -> tuple[float, float]:
    """Return the componentwise backward errors [-] of the production state and of its response.

    The lattice part of the coupling is ``A g = rhs + B delta``: the matrix
    *A* and the right-hand side *rhs* [m/s] of the reference copy, the
    production circulation *g* per unknown [m^2/s], the correction column
    *B* [m/s] and the converged corrections *delta* [rad]. The backward error
    of Oettli and Prager (see :func:`ventorum.sensitivity.adjoint._backward_error`)
    of the state is

        omega = max_i |A g - rhs - B delta|_i / (s_i + 1e-4 max_k s_k)

    with the row scale ``s = E |g| + f`` and
    ``f_i = max(|rhs + B delta|_i, t_i + (|B| |delta|)_i)``, where
    ``t_i`` is the magnitude of the onset terms of row ``i`` before they
    cancel (``model.b["_rhs_terms"]`` of the last forward pass) and
    ``|B| |delta|`` the magnitude of the correction terms. ``E`` is the
    magnitude of the wing part plus that of the ground-image part of each
    matrix entry (:func:`ventorum.sensitivity.adjoint._matrix_terms`; ``|A|``
    in free air). Very near the ground the two parts almost cancel, and a
    correct float32 state has a round-off of the size of the parts. The part
    of the largest scale covers the round-off of a surface almost without
    load beside a loaded one.

    The values with the scale ``|A|`` are upper limits of these values. When
    both are not above *enough*, or in free air, the function returns them.
    So the matrix is assembled a second time only for a state above *enough*
    in ground effect. *t* holds the input tensors of the reference copy.

    An error of column ``j`` of *A* has the factor ``g_j`` in this value. So
    the state does not show a wrong column whose circulation is zero (a wing
    at zero lift, or a fin at zero sideslip), but the gradient uses that
    column. The second value is the backward error of the response *G*
    [m^2/s per rad] of the production solve to one equal correction of all
    strips. It uses the system ``A (G 1) = B 1``, with 1 the vector of ones.
    This correction loads all strips, so this one product shows an error of
    each column of *A*.

    The two values test the matrix *A*, the right-hand side *rhs* and the
    correction column *B* at the solution. They do not test the section part
    of the adjoint: the lattice part holds for each correction *delta*, so a
    wrong polar slope or a wrong derivative of *B* leaves both values at the
    round-off.

    Returns
    -------
    state : float
        Backward error of the production state [-].
    response : float
        Backward error of the response to one equal correction [-].
    """
    import torch

    with torch.no_grad():
        total = rhs + B @ delta
        terms = torch.abs(B) @ torch.abs(delta)
        onset = model.b.get("_rhs_terms")
        if onset is not None and tuple(onset.shape) == tuple(terms.shape):
            terms = terms + torch.abs(onset).to(dtype=terms.dtype, device=terms.device)
        states = ((total, g, terms), (B.sum(dim=1), G.sum(dim=1), None))
        state, response = (_backward_error(A, *values) for values in states)
        if t.get("h") is not None and max(state, response) > enough:
            scale = _matrix_terms(model, t, A, g)
            state, response = (_backward_error(A, *values, scale) for values in states)
    return state, response


def viscous_gradients(
    geometry: Any,
    condition: Any,
    settings: Any,
    *,
    polars: Any,
    outputs: tuple[str, ...],
    wrt: tuple[str, ...],
    axes: str,
    method: str,
    decambering: str,
    max_iter: int,
    tol: float,
    relaxation: float,
) -> GradientResult:
    """Compute the adjoint gradients of the V1 viscous coupling.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry. It is not changed.
    condition : FlightCondition
        Flight condition.
    settings : SolverSettings or None
        Lattice settings.
    polars : object
        Section polars, as in :func:`ventorum.viscous.alpha_correction.solve_viscous`.
    outputs : tuple of str
        Scalar outputs.
    wrt : tuple of str
        Inputs, a subset of :data:`VISCOUS_WRT`.
    axes : str
        Axes of the moments.
    method : str
        Path of the partial derivatives.
    decambering : str
        Decambering mode. ``"two_variable"``, ``"moment_only"`` and
        ``"fixed_lift"`` are refused in this stage.
    max_iter, tol, relaxation : int, float, float
        Settings of the coupling solve.

    Returns
    -------
    GradientResult
        Values, jacobian, precisions, path of the partials, solve counts,
        symmetry flag and the validity notes.

    Raises
    ------
    GradientScopeError
        For a refused input, decambering mode, solver or polar, a state that
        did not converge, a singular coupling Jacobian, or a production state
        (or its response to one equal correction of all strips) that does not
        solve the lattice system of the reference copy (the componentwise
        backward error is above :func:`_residual_limit`).
    RuntimeError
        When the loads of the reference copy differ from the production
        result above the forward limit.
    """
    prep, state = _prepare_viscous(
        geometry, condition, settings, polars, axes, wrt, outputs, method,
        decambering, int(max_iter), float(tol), float(relaxation),
    )
    jacobian, notes = _viscous_pass(prep, state, wrt, outputs)
    notes.extend(_height_notes(prep, outputs, wrt))
    return GradientResult(
        values=_viscous_values(prep, outputs),
        jacobian=jacobian,
        device=prep["device"],
        precision_primal=prep["precision_primal"],
        precision_gradient=prep["precision"],
        partials=prep["partials"],
        forward_mismatch=prep["forward_mismatch"],
        n_adjoint=len(outputs),
        n_solves=prep["n_solves"],
        symmetric=prep["symmetric"],
        notes=notes,
    )


def _varying_polar_axes(polars: Any) -> tuple[bool, bool]:
    """Return whether the section polars vary with the Reynolds number and the height.

    A polar table (or a dict, list or tuple of them) with more than one
    Reynolds number gives another polar at each Reynolds number; a table with
    a height axis of more than one entry gives another polar at each height.
    A live polar source (an object with a callable ``polar`` method, the
    :class:`~ventorum.aero.polar_source.SectionPolarSource` protocol) runs at
    the strip Reynolds number on each solve, so its polar varies with the
    Reynolds number; a source that supports ground effect also runs at the
    strip height and varies with the height.
    """
    from ventorum.aero.polar_table import PolarTable, source_supports_ground

    re_varies = False
    height_varies = False
    stack = [polars]
    while stack:
        item = stack.pop()
        if isinstance(item, PolarTable):
            re_varies = re_varies or np.asarray(item.Re).size > 1
            height_varies = height_varies or (
                item.h_over_c is not None and np.asarray(item.h_over_c).size > 1)
        elif callable(getattr(item, "polar", None)):
            re_varies = True
            height_varies = height_varies or source_supports_ground(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return re_varies, height_varies


def _refuse_ground_height_inputs(state: dict, condition: Any, wrt: tuple[str, ...]) -> None:
    """Refuse ground-plane inputs in ground effect with a height-reading polar.

    In ground effect the normal of the ground plane rotates with alpha, with
    beta when the bank angle is not zero, and its offset moves with the moment
    reference point. A polar that reads the height (a polar table with a height
    axis, or a live polar source with ground effect) gives more than the polar
    itself: the strip sections of both models have ground images (in
    ``a_sec``, and on the lattice also in ``alpha0`` and ``alpha0_ta``), and
    the polar read height depends on the ground plane. The V1 adjoint freezes
    that dependence in this stage, so the gradient with respect to alpha,
    reference or (with a nonzero bank) beta would miss it. At zero bank the
    ground normal does not depend on beta, so beta stays available. A polar
    of one ground height does not read the height of the strip. The ground
    line of its section relation turns with the onset, and
    :class:`_SectionDifference` has this term.
    """
    if condition.h is None:
        return
    banked = float(getattr(condition, "phi", 0.0)) != 0.0
    checked = ("alpha", "reference", "beta") if banked else ("alpha", "reference")
    offending = [w for w in checked if w in wrt]
    if not offending:
        return
    uses_height = np.asarray(state.get("uses_height", ()), dtype=bool)
    reads_height = uses_height & ~np.isfinite(state.get("polar_height", np.full(uses_height.size, np.nan)))
    strips = np.asarray(state.get("strips", ()), dtype=int)
    if not reads_height.size or not bool(np.any(reads_height[strips])):
        return
    names = ", ".join(repr(w) for w in offending)
    message = (
        f"The V1 adjoint does not support the input(s) {names} in ground effect when the "
        "section polars read the height (a polar table with a height axis or a live polar "
        "source with ground effect). The ground plane rotates with alpha and its offset moves "
        "with the moment reference point, so the strip section images and the polar read height "
        "depend on those inputs.")
    if banked:
        message += (
            " The bank angle is not zero, so the ground normal also rotates with beta and the "
            "beta gradient is refused too.")
    message += (
        " The V1 adjoint freezes that dependence in this stage. Request 'beta' at zero bank "
        "(the ground normal does not depend on beta at zero bank), a polar without a height "
        "axis, or a free-air condition.")
    raise GradientScopeError(message)


def _prepare_viscous(
    geometry: Any,
    condition: Any,
    settings: Any,
    polars: Any,
    axes: str,
    wrt: tuple[str, ...],
    outputs: tuple[str, ...],
    method: str,
    decambering: str,
    max_iter: int,
    tol: float,
    relaxation: float,
) -> tuple[dict, dict]:
    """Run the V1 solve with the state hook and build the reference model.

    Returns (prep, state). *prep* holds the aircraft, settings, lattice,
    result, model, input tensors, device, precision and path of the partials,
    as the dict of the lattice adjoint.
    """
    from ventorum.core.datatypes import Aircraft, LiftingSurface, SolverSettings
    from ventorum.solvers.factory import resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import (
        validate_aircraft,
        validate_flight_condition,
        validate_solver_settings,
    )
    from ventorum.aero.system import has_rates
    from ventorum.viscous.alpha_correction import solve_viscous

    from ventorum.sensitivity.adjoint import (
        _reference_layout,
        build_reference,
        make_input_tensors,
    )
    from ventorum.sensitivity.kernels import METHODS, _resolve

    if decambering in ("moment_only", "fixed_lift"):
        raise GradientScopeError(
            f"The V1 adjoint does not support decambering={decambering!r}. The converged "
            "residual of the one-variable lift-matching mode ('one_variable') is differentiated "
            "by the adjoint; this mode does not have that residual. Use decambering='one_variable'.")
    if decambering == "two_variable":
        raise GradientScopeError(
            "The V1 adjoint does not support two-variable decambering yet: the derivative of the "
            "finite-wing circulation moment with respect to the input is not in the differentiable "
            "chain, so the moment gradient would be incomplete. Use decambering='one_variable'.")
    unsupported = [w for w in wrt if w not in VISCOUS_WRT]
    if unsupported:
        from ventorum.sensitivity.adjoint import ALL_WRT

        if any(w not in ALL_WRT for w in unsupported):
            raise ValueError(f"Unknown input {unsupported[0]!r}.")
        reasons = [f"{w!r}: {_REFUSED_WRT[w]}" for w in unsupported if w in _REFUSED_WRT]
        raise GradientScopeError(
            f"The V1 viscous adjoint does not support the input(s) {unsupported!r} yet. "
            + (" ".join(reasons) + " " if reasons else "")
            + f"Supported inputs: {list(VISCOUS_WRT)}.")
    re_varies, height_varies = _varying_polar_axes(polars)
    if re_varies and ("V_inf" in wrt or "rho" in wrt):
        raise GradientScopeError(
            "The section polars change with the Reynolds number (a polar table with more than "
            "one Reynolds number, or a live polar source evaluated at the strip Reynolds number "
            "from V_inf and rho). The V1 adjoint freezes the polar selection in this stage, so "
            "the gradient with respect to V_inf or rho would miss that term. Request another "
            "input, use a table with one Reynolds number, or use a fixed polar.")
    if re_varies and has_rates(condition):
        offending = [w for w in ("alpha", "beta", "reference") if w in wrt]
        if offending:
            names = ", ".join(repr(w) for w in offending)
            raise GradientScopeError(
                "The section polars change with the Reynolds number (a polar table with more than "
                "one Reynolds number, or a live polar source evaluated at the strip Reynolds number). "
                "With body rates (p, q or r not zero) the strip Reynolds number uses the local onset "
                "speed, which depends on alpha, beta and the reference point. The V1 adjoint freezes "
                f"the polar selection in this stage, so the gradient with respect to {names} would "
                "miss that term. Set the body rates to zero, request another input, use a table with "
                "one Reynolds number, or use a fixed polar.")
    if height_varies and "h" in wrt:
        raise GradientScopeError(
            "The section polars change with the height (a polar table with a height axis of more "
            "than one entry, or a live polar source with ground effect). The V1 adjoint freezes "
            "the polar selection in this stage, so the gradient with respect to h would miss that "
            "term. Request another input, use a source without ground effect, or use a table with one "
            "height entry. The effects of the thickness and of the viscosity then do not change with h.")
    if axes not in ("body", "stability", "wind"):
        raise ValueError(f"'axes' must be one of ['body', 'stability', 'wind'], got {axes!r}.")
    if method not in METHODS:
        raise ValueError(f"Unknown gradient method {method!r}; use one of {list(METHODS)}.")
    ac = Aircraft(name="SingleWing", surfaces=[geometry]) if isinstance(geometry, LiftingSurface) else geometry
    ac = ac.clone()
    st = canonical_settings(settings.clone() if settings is not None else SolverSettings())
    _refuse_asymmetric_seed(st)
    validate_flight_condition(condition)
    validate_solver_settings(st)
    canonical = resolve_solver_type(st.solver_type)
    if canonical == "panel3d":
        raise GradientScopeError(
            "The V1 viscous adjoint supports the lattice solvers only (model 'vlm' or "
            "'llt'): the 3D panel coupling has no adjoint in this stage. Use solver_type "
            "'vlm', 'linear', 'nonlinear' or 'fourier'.")
    # The coupling maps the lattice solver: the vortex lattice, or the linear
    # lifting line (the coupling does not use the nonlinear section law).
    model = "vlm" if canonical == "vlm" else "llt"
    st_ref = st.clone()
    st_ref.solver_type = "vlm" if model == "vlm" else "linear"
    _refuse_configuration(ac, condition, st_ref, resolve_solver_type(st_ref.solver_type), wrt)
    validate_aircraft(ac)
    state: dict = {}
    result_list = solve_viscous(
        ac, condition, st_ref, polars, model=model, decambering=decambering,
        max_iter=max_iter, tol=tol, relaxation=relaxation, _state=state,
    )
    result = result_list[0] if isinstance(result_list, list) else result_list
    if not state or not state.get("converged"):
        raise GradientScopeError(
            "The V1 coupling did not converge: the gradient of a state that does not solve "
            "the coupling equations is not defined. Change the case (for example the angle of "
            "attack) or the settings (max_iter, tol).")
    lattice = state["lattice"]
    loads_lattice = state["loads_lattice"]
    production_symmetric = bool(result.symmetry_used)
    surfaces_symmetric = all(bool(sl.is_symmetric) for sl in lattice.surfaces)
    controls_symmetric = all(bool(c.symmetric) for s in ac.surfaces for c in getattr(s, "controls", []))
    symmetric = _adjoint_use_symmetry(production_symmetric, wrt, outputs, surfaces_symmetric,
                                      controls_symmetric)
    n_solves = 1
    if production_symmetric and not symmetric:
        # The fold is not valid for a requested input or output (for
        # example a sideslip): solve the base again in the full system. The
        # solution is the same to round-off, and the adjoint then uses the
        # system it differentiates.
        st_ref = st_ref.clone()
        st_ref.use_symmetry = False
        state = {}
        result_list = solve_viscous(
            ac, condition, st_ref, polars, model=model, decambering=decambering,
            max_iter=max_iter, tol=tol, relaxation=relaxation, _state=state,
        )
        result = result_list[0] if isinstance(result_list, list) else result_list
        production_symmetric = False
        if not state or not state.get("converged"):
            raise GradientScopeError(
                "The V1 coupling did not converge in the full system: the gradient of a state "
                "that does not solve the coupling equations is not defined.")
        lattice = state["lattice"]
        loads_lattice = state["loads_lattice"]
        n_solves += 1
    _refuse_ground_height_inputs(state, condition, wrt)
    device = _gradient_device(result)
    # The V1 adjoint runs in float64 on the device of the production solve.
    # The production coupling solve can run in float32 on the GPU; its
    # precision sets the forward check limit and is reported in the note.
    precision = "float64"
    dispatch = result.details.get("dispatch") or {}
    precision_primal = str(dispatch.get("precision") or result.details.get("precision")
                           or "float64")
    # The reference copy is built from the production lattice, so it keeps the
    # control points of the coupling: the fixed points (three quarters of each
    # panel) when the lattice has them, else the control-point shift. The
    # coupling assembles the raw influence matrix at these points on the CPU
    # and the GPU, without the section slope rows of the inviscid fixed-point
    # solve: the section polar supplies the lift law.
    layout = _reference_layout(ac, st_ref, lattice, symmetric)
    ref_model, base = build_reference(ac, condition, st_ref, lattice, axes, device, precision,
                                      symmetric, layout=layout, section_rows=False)
    # The polar reads of the coupling: the airfoils of the load lattice.
    dtype = _torch_dtype(precision)
    tables, lin = _airfoil_tables(loads_lattice, state["umap"].unknown_panels, device, dtype)
    ref_model.b["tables"] = tables
    ref_model.b["lin_strip_mask"] = lin
    if state["two_variable"]:
        # The two-variable coupling carries the section couple on the
        # vortices: the polar moment is left out of its loads.
        import torch

        ref_model.b["strip_camber"] = torch.ones(int(lattice.n_strips), dtype=torch.bool,
                                                device=ref_model.b["device"])
    for i, af in enumerate(loads_lattice.airfoils):
        if isinstance(af, TabulatedAirfoil):
            continue
        base["Cd0"][i] = float(getattr(af, "Cd0", 0.0))
        base["Cm0"][i] = float(getattr(af, "Cm0", 0.0))
    t = make_input_tensors(ref_model, base, wrt, device, precision)
    path, backend, backend_note = _resolve(method, device, int(lattice.n_panels), precision)
    ref_model.b["vjp_backend"] = backend if path == "kernels" else None
    prep = {
        "aircraft": ac, "settings": st_ref, "condition": condition, "canonical": canonical,
        "result": result, "lattice": lattice, "model": ref_model, "base": base, "t": t,
        "device": device, "precision": precision, "precision_primal": precision_primal,
        "symmetric": symmetric, "production_symmetric": production_symmetric,
        "axes": axes, "partials": f"{path}:{backend}", "backend_note": backend_note, "reference_layout": layout,
        "forward_mismatch": 0.0, "n_solves": n_solves,
    }
    return prep, state


def _viscous_values(prep: dict, outputs: tuple[str, ...]) -> dict[str, float]:
    """Return the production V1 values of the outputs."""
    prod = _production_values(prep)
    return {k: prod[k] for k in outputs if k in prod}


def _viscous_pass(prep: dict, state: dict, wrt: tuple[str, ...],
                  outputs: tuple[str, ...]) -> tuple[dict, list[str]]:
    """Run the coupled adjoint for every output; return (jacobian, notes)."""
    import torch

    from ventorum.gpu import linalg
    from ventorum.viscous.alpha_correction import _MomentLookup

    model = prep["model"]
    t = prep["t"]
    base = prep["base"]
    lattice = prep["lattice"]
    device = prep["device"]
    dtype = model.b["dtype"]
    dev = torch.device(device)
    unreliable = np.flatnonzero(np.asarray(state.get("two_unreliable", ()), dtype=bool))
    if unreliable.size:
        raise GradientScopeError(
            f"The section polar of strip(s) {unreliable.tolist()} reads an interval with a "
            "UNRELIABLE two-solution flag: the loads at that angle depend on the start route "
            "of the 2D solve, so the derivative is not defined there. Change the angle or use "
            "a polar from one solution route.")
    n_s = int(lattice.n_strips)
    strips = np.asarray(state["strips"], dtype=np.int64)
    n_ind = strips.size
    two_variable = bool(state["two_variable"])
    m_full = np.asarray(state["m"], dtype=float)
    m_ind = m_full[strips]
    a_sec_ind = np.asarray(state["a_sec"], dtype=float)[strips]
    alpha0_ind = np.asarray(state["alpha0"], dtype=float)[strips]
    alpha0_ta_ind = np.asarray(state["alpha0_ta"], dtype=float)[strips]

    # Full strip of every independent strip (the mirror of the fold of the
    # production solve; the reference model may use the full system).
    col = np.empty(n_s, dtype=np.int64)
    col[strips] = np.arange(n_ind)
    if strips.size < n_s:
        left = np.flatnonzero(~np.asarray(lattice.strip_is_right, dtype=bool))
        mirror = np.asarray(lattice.strip_mirror, dtype=np.int64)
        col[left] = col[mirror[left]]
    col_t = torch.as_tensor(col, dtype=torch.int64, device=dev)
    strips_t = torch.as_tensor(strips, dtype=torch.int64, device=dev)

    # The coupling Jacobian at the converged state (the formula of the
    # Newton step of the coupling).
    D = np.asarray(state["D"], dtype=float)
    if two_variable:
        mode2_shift = np.asarray(state["mode2_shift"], dtype=float)[strips]
        _, cm_slope = _MomentLookup(state["polars"], strips)(np.asarray(state["alpha_v"], dtype=float)[strips])
        d_alpha = np.eye(n_ind, 2 * n_ind) - D[:n_ind] / a_sec_ind[:, None]
        d_alpha[:, n_ind:] += np.diag(mode2_shift)
        jac = -D - np.vstack((m_ind[:, None] * d_alpha, cm_slope[:, None] * d_alpha))
    else:
        jac = -(1.0 - (m_ind / a_sec_ind))[:, None] * D - np.diag(m_ind)
    cond = np.linalg.cond(jac) if jac.size else 1.0
    rcond = 0.0 if (not np.isfinite(cond) or cond == 0.0) else 1.0 / float(cond)
    if rcond < _RCOND_LIMIT:
        raise GradientScopeError(
            f"The coupling Jacobian is singular at this state (reciprocal condition number "
            f"{rcond:.1e}). The solution is at a fold of the decambering loop: the gradient is "
            "not defined. Change the case (for example the angle of attack).")
    jac_t = torch.as_tensor(np.ascontiguousarray(jac.T), dtype=dtype, device=dev)

    # Leaves: circulation, corrections, the section relation, the column B and
    # the inputs of the reference model. The circulation is the converged one.
    prod_col = np.asarray(state["umap"].panel_column, dtype=np.int64)
    model_col = np.asarray(model.b["panel_column_full"].cpu(), dtype=np.int64)
    n_model = int(model.b["n_unknowns"])
    delta_ind = np.asarray(state["delta_ind"], dtype=float)
    g0_prod = np.asarray(state["gamma0"], dtype=float) + np.asarray(state["G"], dtype=float) @ delta_ind
    g0 = _map_unknowns(g0_prod, prod_col, model_col, n_model)
    G_np = _map_unknowns(np.asarray(state["G"], dtype=float), prod_col, model_col, n_model)
    B_np = _map_unknowns(np.asarray(state["B"], dtype=float), prod_col, model_col, n_model)
    g_var = torch.as_tensor(np.ascontiguousarray(g0), dtype=dtype,
                            device=dev).requires_grad_(True)
    delta_var = torch.as_tensor(np.ascontiguousarray(state["delta_ind"]), dtype=dtype,
                                device=dev).requires_grad_(True)
    a_sec_t = torch.as_tensor(np.ascontiguousarray(a_sec_ind), dtype=dtype,
                             device=dev).requires_grad_(True)
    alpha0_t = torch.as_tensor(np.ascontiguousarray(alpha0_ind), dtype=dtype,
                              device=dev).requires_grad_(True)
    alpha0_ta_t = torch.as_tensor(np.ascontiguousarray(alpha0_ta_ind), dtype=dtype,
                                 device=dev).requires_grad_(True)
    B_t = torch.as_tensor(np.ascontiguousarray(B_np), dtype=dtype,
                          device=dev).requires_grad_(True)
    cm_t = torch.zeros(n_ind, dtype=dtype, device=dev, requires_grad=True)
    t["viscous_cm"] = cm_t[col_t]
    # The ground moment of the lattice that the section polars hold: its change with the flow direction enters the
    # gradient through zero offsets on M0 and M1.
    ground_leaves = []
    if state.get("ground_moment") is not None:
        for key, value in zip(("viscous_ground_cm0", "viscous_ground_cm1"), state["ground_moment"]):
            leaf = torch.zeros(n_ind, dtype=dtype, device=dev, requires_grad=True)
            ground_leaves.append(leaf)
            t[key] = (torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=dev) + leaf)[col_t]
    cl_offset = a_sec_t * (alpha0_t - alpha0_ta_t)
    m0 = torch.as_tensor(np.ascontiguousarray(m_ind), dtype=dtype, device=dev)
    delta_1 = delta_var[:n_ind]
    delta_2 = delta_var[n_ind:] if two_variable else None

    # First pass: the strip lift of the lattice (it does not read the section
    # angle), to form the coupled section angle.
    t["viscous_alpha"] = torch.as_tensor(
        np.ascontiguousarray(np.asarray(state["alpha_v"], dtype=float)), dtype=dtype, device=dev)
    first, _, _ = model.forward(t, g_var)
    cl_inv = first["section_cl_plane"][strips_t]
    alpha_v = alpha0_t + cl_inv / a_sec_t + delta_1
    if two_variable:
        shift_t = torch.as_tensor(np.ascontiguousarray(mode2_shift), dtype=dtype, device=dev)
        alpha_v = alpha_v + shift_t * delta_2
    t["viscous_alpha"] = alpha_v[col_t]
    outputs_t, A, rhs = model.forward(t, g_var)
    A_det = A.detach()
    # R1: the lattice residual with the correction column (two columns in
    # the two-variable mode: the lift and the camber mode).
    R1 = A @ g_var - rhs - B_t @ delta_var
    # The production state must solve R1 = 0 of the reference copy. The
    # forward check cannot see a wrong matrix of the copy, because the loads
    # of the copy come from the production circulation. The response to one
    # equal correction shows a wrong column whose circulation is zero.
    G = torch.as_tensor(np.ascontiguousarray(G_np), dtype=dtype, device=dev)
    limit = _residual_limit(prep["precision_primal"])
    single = prep["precision_primal"] != "float64"
    # A float32 state below the round-off floor needs no note and no smaller value.
    enough = min(limit, _RESIDUAL_FLOOR_FLOAT32) if single else limit
    state_error, response_error = _coupling_backward_errors(
        model, t, A_det, rhs.detach(), g_var.detach(), B_t.detach(), delta_var.detach(), G, enough)
    # The larger value. A value that is not a number stays not a number.
    omega = float(np.max([state_error, response_error]))
    parts = f"{state_error:.2e} for the state and {response_error:.2e} for the response"
    advice = _FLOAT64_ADVICE if single else "Use central differences of solve_viscous."
    if not np.isfinite(omega) or omega > limit:
        raise GradientScopeError(
            "The production V1 state does not solve the lattice system of the reference copy "
            "of the gradient, or its response to one equal correction of all strips does not: the "
            f"componentwise backward error is {omega:.3g} (limit {limit:.3g} for a "
            f"{prep['precision_primal']} production solve; {parts}). "
            "Either the reference copy does not have the matrix or the right-hand side of the "
            "coupling, or the production solve did not solve its lattice system to the round-off "
            "of its precision (see the refinement note of a float32 GPU solve). The adjoint would "
            f"not be the derivative of the reported result. {advice}")
    # R2: the strip residual, linearized at the converged state (the same
    # derivatives as the residual of the coupling).
    R2 = cl_inv - m0 * alpha_v + cl_offset
    if two_variable:
        # The moment residual, linearized at the converged state. Its
        # x-dependence through the circulation moment is not in the chain,
        # so the public entry refuses two-variable decambering (see
        # _prepare_viscous).
        base2 = np.asarray(state["base"], dtype=float)[n_ind:]
        D2 = D[n_ind:]
        base2_t = torch.as_tensor(np.ascontiguousarray(base2), dtype=dtype, device=dev)
        D2_t = torch.as_tensor(np.ascontiguousarray(D2), dtype=dtype, device=dev)
        cm_slope_t = torch.as_tensor(np.ascontiguousarray(cm_slope), dtype=dtype, device=dev)
        R2 = torch.cat((R2, base2_t - D2_t @ delta_var - cm_slope_t * alpha_v))

    leaves = [v for v in t.values() if isinstance(v, torch.Tensor) and v.is_leaf and v.requires_grad]
    extra = [a_sec_t, alpha0_t, alpha0_ta_t, B_t]
    jacobian: dict = {}
    # One pass per output for the right-hand sides, then one transposed
    # lattice solve for all outputs (one right-hand side each).
    pending: list[dict] = []
    for name in outputs:
        f = outputs_t[name]
        grads = torch.autograd.grad(f, [g_var, delta_var, *extra, *leaves, cm_t, *ground_leaves], retain_graph=True,
                                    allow_unused=True)
        gf, f_cm = list(grads[:-1 - len(ground_leaves)]), grads[-1 - len(ground_leaves)]
        f_ground = grads[len(grads) - len(ground_leaves):]
        fg = _zeros(gf[0], g_var)
        fd = _zeros(gf[1], delta_var)
        lam2 = linalg.solve(jac_t, fd + fg @ G)
        gr2 = torch.autograd.grad((lam2 * R2).sum(), [g_var, *extra, *leaves],
                                 retain_graph=True, allow_unused=True)
        pending.append({"name": name, "gf": gf, "gr2": gr2, "cm": _scalar(_zeros(f_cm, cm_t)),
                        "ground": [_scalar(_zeros(g, leaf)) for g, leaf in zip(f_ground, ground_leaves)],
                        "rhs1": fg - _zeros(gr2[0], g_var)})
    lam_all = linalg.solve(A_det.T, torch.stack([p["rhs1"] for p in pending], dim=1))
    section_diff = _SectionDifference(prep, state, (prod_col, model_col, n_model))
    for j, item in enumerate(pending):
        gf, gr2 = item["gf"], item["gr2"]
        gr1 = torch.autograd.grad((lam_all[:, j] * R1).sum(), extra + leaves,
                                 retain_graph=True, allow_unused=True)
        gmap: dict = {}
        for v, gfx, g2, g1 in zip(leaves, gf[2 + len(extra):], gr2[1 + len(extra):],
                                 gr1[len(extra):]):
            if gfx is None and g2 is None and g1 is None:
                gmap[id(v)] = None
                continue
            total = ((gfx if gfx is not None else 0.0)
                     - (_zeros(g2, v) if g2 is not None else 0.0)
                     - (g1 if g1 is not None else 0.0))
            gmap[id(v)] = total.detach().cpu().numpy()
        part_a = _total(gf[2], gr2[1], gr1[0])
        part_a0 = _total(gf[3], gr2[2], gr1[1])
        part_a0ta = _total(gf[4], gr2[3], gr1[2])
        part_b = _total(gf[5], gr2[4], gr1[3])
        entry = _pack_jacobian(model, t, gmap, wrt, base, bool(prep["symmetric"]))
        _add_section_terms(entry, section_diff, wrt, part_a, part_a0, part_a0ta, item["cm"], part_b,
                           item["ground"])
        jacobian[item["name"]] = entry
    prep["forward_mismatch"] = _forward_difference(prep, outputs_t, outputs)
    notes = _validity_notes(state, rcond, two_variable, prep["precision_primal"],
                            prep["device"])
    floor_text = f"; float32 round-off floor {_RESIDUAL_FLOOR_FLOAT32:.2g}" if single else ""
    notes.append(
        "Backward-error check: the production state and its response to one equal correction of "
        "all strips solve the lattice system of the reference copy with the componentwise "
        f"backward error {omega:.2e} (limit {limit:.2g}{floor_text}; {parts}).")
    if single and omega > _RESIDUAL_FLOOR_FLOAT32:
        notes.append(_above_floor_note(omega, "the coupling matrix"))
    notes.append(
        f"One gradient call: {int(prep['n_solves'])} V1 solve(s), {section_diff.builds} lattice "
        f"build(s) for the leaf differences, 1 transposed lattice solve with {len(outputs)} "
        f"right-hand side(s) and {len(outputs)} dense solve(s) of the {jac.shape[0]} x "
        f"{jac.shape[1]} coupling Jacobian.")
    notes.extend(_backend_notes(prep))
    return jacobian, notes


def _forward_tolerance(prep: dict) -> float:
    """Return the forward output difference limit for the precision of the primal.

    The reference copy runs in float64. A float32 production coupling solve
    (GPU pipelines) differs from it by the float32 round-off, so its limit is
    :data:`_FORWARD_TOL_FLOAT32` instead of :data:`_FORWARD_TOL`.
    """
    return _FORWARD_TOL if prep["precision_primal"] == "float64" else _FORWARD_TOL_FLOAT32


def _forward_difference(prep: dict, outputs_t: dict, outputs: tuple[str, ...]) -> float:
    """Return the largest relative difference between the model loads and the V1 result.

    Raises RuntimeError when it is above :data:`_FORWARD_TOL` for a float64
    production solve (or :data:`_FORWARD_TOL_FLOAT32` for a float32 one): the
    gradient would not be the gradient of the reported result.
    """
    tol = _forward_tolerance(prep)
    prod = _production_values(prep)
    worst = 0.0
    bad = []
    for name in outputs:
        if name not in prod:
            continue
        value = float(outputs_t[name].detach().cpu())
        ref = float(prod[name])
        scale = max(abs(ref), 1e-3)
        rel = abs(value - ref) / scale
        worst = max(worst, rel)
        if rel > tol:
            bad.append(name)
    if bad:
        raise RuntimeError(
            f"The reference copy differs from the production viscous result above "
            f"{tol:g} (outputs: {', '.join(bad)}; worst {worst:.3g}). "
            "The gradient would not be the gradient of the reported result.")
    return worst


def _zeros(value: Any, like: Any) -> Any:
    import torch

    return torch.zeros_like(like) if value is None else value


def _map_unknowns(values: np.ndarray, prod_col: np.ndarray, model_col: np.ndarray,
                  n_model: int) -> np.ndarray:
    """Map values of the production unknowns to the unknowns of the reference model.

    The production lattice may be folded (symmetric) while the adjoint uses
    the full system, or the reverse. A full-panel array is the production
    value of each panel; the model unknown is the mean of its panels, as the
    production circulation is mapped in the lattice adjoint.
    """
    values = np.asarray(values, dtype=float)
    if values.shape[0] == n_model and np.array_equal(prod_col, model_col):
        return values
    shape = values.shape
    flat = values.reshape(shape[0], -1)
    full = flat[prod_col]
    count = np.bincount(model_col, minlength=n_model)
    out = np.zeros((n_model, flat.shape[1]))
    for k in range(flat.shape[1]):
        out[:, k] = np.bincount(model_col, weights=full[:, k], minlength=n_model) / np.maximum(count, 1)
    return out.reshape((n_model,) + shape[1:])


def _scalar(value: Any) -> np.ndarray:
    """Return a leaf gradient as a numpy array (empty when it is None)."""
    if value is None:
        return np.zeros(0)
    return np.asarray(value.detach().cpu(), dtype=float)


def _total(first: Any, second: Any, third: Any = None) -> np.ndarray:
    """Return the numpy value ``first - second - third`` (None counts as zero)."""
    values = [_scalar(first), _scalar(second), _scalar(third)]
    shape = next(v.shape for v in values if v.size)
    out = np.zeros(shape)
    for i, v in enumerate(values):
        if v.size:
            out = out + v if i == 0 else out - v
    return out


def _add_section_terms(entry: dict, fd: _SectionDifference, wrt: tuple[str, ...],
                       part_a: np.ndarray, part_a0: np.ndarray, part_a0ta: np.ndarray,
                       part_cm: np.ndarray, part_b: np.ndarray, part_ground: list | tuple = ()) -> None:
    """Add the central-difference terms of the section relation and B to *entry*.

    The extra term of an output is ``part_a . da_sec/dx + part_a0 . dalpha0/dx
    + part_a0ta . dalpha0_ta/dx + part_cm . dcm_flap/dx + part_b . dB/dx``, plus
    ``part_ground[0] . dM0/dx + part_ground[1] . dM1/dx`` of the ground moment,
    with the differences of the production functions on the perturbed lattice.
    """
    if part_a.size == 0:
        return
    ground = list(part_ground) or [np.empty(0), np.empty(0)]
    for key, (da, da0, da0ta, dcm, db, dm0, dm1) in fd.terms(wrt).items():
        if key == ("reference", "ref_point"):
            # The first axis of each difference is the coordinate k = 0, 1, 2 of the reference point.
            target = entry["reference"]["ref_point"]
            for k in range(3):
                target[k] = float(target[k]) + sum(
                    float(np.dot(part.ravel(), change[k].ravel()))
                    for part, change in ((part_b, db), (part_a, da), (part_a0, da0), (part_a0ta, da0ta), (part_cm, dcm),
                                         (ground[0], dm0), (ground[1], dm1))
                    if change.size)
            continue
        value = 0.0
        if da.size:
            value += float(np.dot(part_a, da))
        if da0.size:
            value += float(np.dot(part_a0, da0))
        if da0ta.size:
            value += float(np.dot(part_a0ta, da0ta))
        if dcm.size:
            value += float(np.dot(part_cm, dcm))
        if dm0.size:
            value += float(np.dot(ground[0], dm0) + np.dot(ground[1], dm1))
        if db.size:
            value += float(np.dot(part_b.ravel(), db.ravel()))
        _add_entry(entry, key, value)


def _add_entry(entry: dict, key: tuple[str, str | None], value: float) -> None:
    """Add *value* to one scalar of a packed jacobian."""
    group, sub = key
    if sub is None:
        entry[group] = float(entry.get(group, 0.0)) + value
    else:
        entry[group][sub] = float(entry[group][sub]) + value


class _SectionDifference:
    """Central differences of the section relation and B on the perturbed lattice.

    The quantities are ``a_sec`` [1/rad], ``alpha0`` [rad], ``alpha0_ta``
    [rad], the section moment that the coupling adds for a flap ``cm_flap``
    [-] and the correction column ``B`` [m/s] of the independent strips.
    The cache holds the pair of perturbed lattices of each input parameter.
    """

    def __init__(self, prep: dict, state: dict, unknown_map: tuple) -> None:
        from ventorum.solvers.factory import make_solver

        self.prep = prep
        self.state = state
        self.unknown_map = unknown_map
        self.solver = make_solver(prep["settings"].solver_type)
        self.cache: dict[tuple, tuple] = {}
        # Number of perturbed lattice builds (the cache misses).
        self.builds = 0
        self.strips = np.asarray(state["strips"], dtype=np.int64)
        # The state holds the height flag of all strips; the section
        # functions index it by the solved strips.
        n_all = int(state["lattice"].n_strips)
        self.uses_height = np.asarray(state.get("uses_height", np.zeros(n_all)), dtype=bool)[self.strips]
        self.polar_height = np.asarray(state.get("polar_height", np.full(n_all, np.nan)), dtype=float)[self.strips]
        self.flap_factor = np.asarray(state.get("flap_factor", np.full(n_all, np.nan)), dtype=float)[self.strips]
        # The ground line of a polar of one height turns with the onset of its strip.
        self.lines = bool(np.any(np.isfinite(self.polar_height)))
        self.two_variable = bool(state["two_variable"])
        self.shape = None
        if self.two_variable:
            from ventorum.viscous.alpha_correction import _chord_position, _clean_section_points

            lattice = state["lattice"]
            panels = state["umap"].unknown_panels
            pc = _clean_section_points(lattice)[2]
            self.shape = _chord_position(lattice, panels, pc[panels], at_control=True) - 0.5

    def terms(self, wrt: tuple[str, ...]) -> dict[tuple[str, str | None], tuple]:
        """Return the derivative tuple of each requested input parameter.

        Only the quantities that depend on the parameter are evaluated:
        the section relation depends on the height, the correction column on
        the flow direction, the speed and, with body rates, the rotation
        centre (the reference point). The density changes neither. With a
        polar of one ground height, the section relation depends on the
        direction of the onset too (:func:`_polar_ground_lines` of the coupling).
        """
        from ventorum.aero.system import has_rates

        out: dict[tuple[str, str | None], tuple] = {}
        condition = self.prep["condition"]
        rates = has_rates(condition)
        need = ("section", "B") if self.lines else ("B",)
        for key in ("alpha", "beta", "V_inf"):
            if key in wrt:
                # The speed changes the direction of the onset only with body rates.
                out[(key, None)] = self.diff((key, None), float(getattr(condition, key)),
                                            need=need if key != "V_inf" or rates else ("B",))
        if "h" in wrt and condition.h is not None:
            out[("h", None)] = self.diff(("h", None), float(condition.h), need=("section",))
        if "reference" in wrt and rates:
            rp = np.asarray(self.prep["aircraft"].moment_reference(), dtype=float).reshape(3)
            components = [self.diff(("reference", k), float(rp[k]), need=need) for k in range(3)]
            out[("reference", "ref_point")] = tuple(np.stack(part) for part in zip(*components))
        return out

    def diff(self, key: tuple[str, str | None], x0: float, need: tuple[str, ...]) -> tuple:
        """Return the derivative tuple of one parameter by a central difference."""
        step = _FD_STEP if key[0] in ("alpha", "beta") else _FD_STEP * max(abs(x0), 1.0)
        plus = self.evaluate(key, x0 + step, need)
        minus = self.evaluate(key, x0 - step, need)
        return tuple((p - m) / (2.0 * step) for p, m in zip(plus, minus))

    def evaluate(self, key: tuple[str, str | None], value: float,
                 need: tuple[str, ...] = ("section", "B")) -> tuple:
        """Return (a_sec, alpha0, alpha0_ta, cm_flap, B, M0, M1) on the perturbed lattice.

        The quantities not in *need* are returned as empty arrays.
        """
        # The perturbed value is part of the key: a central difference reads the
        # same parameter at two values, and a key without the value would return
        # the first evaluation for both and give a zero difference.
        cache_key = (key, float(value), need)
        if cache_key in self.cache:
            return self.cache[cache_key]
        self.builds += 1
        prep = self.prep
        if key[0] == "reference":
            # Perturb one coordinate of the moment reference point [m].
            ac = prep["aircraft"].clone()
            cond = prep["condition"]
            point = np.asarray(ac.moment_reference(), dtype=float).reshape(3).copy()
            point[int(key[1])] = float(value)
            ac.ref_point = point
            ac.compute_reference_values()
            rp = ac.moment_reference()
        else:
            ac = prep["aircraft"].clone()
            cond = dataclasses.replace(prep["condition"], **{key[0]: value})
            ac.compute_reference_values()
            rp = ac.moment_reference()
        st = prep["settings"]
        lattice = self.solver.build(ac, st, cond, None, rp)
        if prep["canonical"] == "vlm" and lattice.fixed_control_points:
            # The coupling assembles the raw influence matrix.
            lattice = dataclasses.replace(lattice, fixed_control_points=False)
        ground, _h, _notes, _wd = self.solver._case_setup(lattice, cond, st, ac.c_ref, None, rp)
        from ventorum.aero.system import freestream_direction, has_rates, rotation_velocity
        from ventorum.viscous.alpha_correction import (
            _clean_read_shift,
            _ground_section_moment,
            _llt_section_slopes,
            _polar_ground_lines,
            _rhs_derivative,
            _strip_control,
            _strip_onset_derivative,
            _thin_airfoil_zero_lift,
            _vlm_section_lines,
        )
        from ventorum.geometry.controls import flap_moment_derivative

        strips = self.strips
        model = "vlm" if prep["canonical"] == "vlm" else "llt"
        speed = float(cond.V_inf)
        direction = freestream_direction(cond.alpha, cond.beta)
        if has_rates(cond) and (key[0] == "reference" or self.lines):
            # Body rates: the production correction column uses the local
            # onset with the rotation about the moment reference point.
            onset = speed * direction[None, :] + rotation_velocity(cond, lattice.qc_mid[strips], rp)
            speed = np.linalg.norm(onset, axis=1)
            direction = onset / speed[:, None]
        if "section" in need:
            lines = _polar_ground_lines(lattice, model, direction, strips, self.polar_height)
            if model == "vlm":
                a_sec, alpha0, alpha0_clean = _vlm_section_lines(
                    lattice, strips, ground, self.uses_height, polar_lines=lines)
                if lattice.n_chord > 1:
                    alpha0_ta, turn = _thin_airfoil_zero_lift(
                        lattice, ac, strips, a_sec, alpha0, alpha0_clean, ground, self.uses_height, lines, self.flap_factor)
                    # The loads take the thin-airfoil flap moment out of the polar moment. A flapped table of
                    # one height has the ground factor of the flap shift at the attitude of the strip.
                    cm_flap = np.zeros(len(strips))
                    for i, s in enumerate(strips):
                        _, hinge = _strip_control(lattice, ac, int(s))
                        if hinge is not None:
                            cm_flap[i] = -flap_moment_derivative(hinge) * turn[i]
                else:
                    alpha0_ta = alpha0.copy()
                    cm_flap = np.zeros(len(strips))
            else:
                a_sec = _llt_section_slopes(lattice, strips, ground, self.uses_height, lines)
                alpha0 = np.asarray(lattice.alpha_L0[strips], dtype=float)
                alpha0_ta = alpha0.copy()
                cm_flap = np.zeros(len(strips))
        else:
            a_sec = alpha0 = alpha0_ta = cm_flap = np.empty(0)
        m0 = m1 = np.empty(0)
        if "section" in need and self.state.get("ground_moment") is not None:
            shift = _clean_read_shift(lattice, ac, strips, self.flap_factor, turn)
            moment = _ground_section_moment(lattice, strips, ground, self.uses_height, lines,
                                            self.state["moment_data"], shift)
            m0, m1 = (np.zeros(len(strips)), np.zeros(len(strips))) if moment is None else moment
        if "B" in need:
            u_strip = _strip_onset_derivative(lattice, model, direction, strips)
            B = _rhs_derivative(lattice, model, self.state["umap"], speed, u_strip, strips)
            if self.two_variable:
                B = np.hstack((B, self.shape[:, None] * B))
            prod_col, model_col, n_model = self.unknown_map
            B = _map_unknowns(B, prod_col, model_col, n_model)
        else:
            B = np.empty((0, 0))
        out = (np.asarray(a_sec, dtype=float), np.asarray(alpha0, dtype=float),
               np.asarray(alpha0_ta, dtype=float), cm_flap, np.asarray(B, dtype=float),
               np.asarray(m0, dtype=float), np.asarray(m1, dtype=float))
        self.cache[cache_key] = out
        return out


def _validity_notes(state: dict, rcond: float, two_variable: bool,
                    precision_primal: str = "float64", device: str = "cpu") -> list[str]:
    """Return the validity notes of one V1 gradient."""
    where = "GPU" if device == "cuda" else "CPU"
    notes = [
        "Discrete adjoint of the V1 viscous coupling (Martins and Hwang 2013; Martins and Ning 2021, ch. 6).",
        "The converged state of the coupling is the implicit function: the adjoint solves the "
        "coupling Jacobian at the converged corrections.",
        "The section relation and the correction column use central differences of the production "
        "functions on the perturbed lattice; with body rates the correction column follows the "
        "local onset and includes the reference-point term. The polar selection is frozen at the "
        "converged state, and live polar sources are refused for V_inf, rho and ground-supported h. "
        "With body rates a polar that changes with the Reynolds number also refuses alpha, beta and "
        "reference, because the strip Reynolds number uses the local onset speed. "
        "In ground effect, a height-reading polar also refuses alpha and reference, and beta at a "
        "nonzero bank angle.",
        f"The gradient runs in float64; the production coupling solve ran in {precision_primal} "
        f"on the {where}.",
    ]
    post = np.flatnonzero(np.asarray(state["post_stall"], dtype=bool))
    if post.size:
        notes.append(
            f"Post-stall strips {post.tolist()}: the polar is past its lift extremum and the branch "
            "may not be unique. The gradient is valid on the reported branch only. A nearby cold "
            "solve can return another close root, so the production output need not be "
            "differentiable there.")
    outside = np.flatnonzero(np.asarray(state["outside"], dtype=bool))
    if outside.size:
        notes.append(
            f"Table end: the polar of strip(s) {outside.tolist()} holds its end value. The gradient "
            "is one-sided there (valid while the step stays outside the table).")
    gap = np.flatnonzero(np.asarray(state["gap"], dtype=bool))
    if gap.size:
        notes.append(f"Polar gap: strip(s) {gap.tolist()} read across a bridged interval of the polar.")
    two = np.flatnonzero(np.asarray(state.get("two_solution", ()), dtype=bool))
    if two.size:
        ratings = state.get("two_rating")
        levels = sorted({str(ratings[i]) for i in two
                         if ratings is not None and i < len(ratings) and ratings[i] is not None})
        level = f" at {', '.join(levels)}" if levels else ""
        notes.append(
            f"Two-solution flagged polar intervals on strip(s) {two.tolist()}{level}: the loads "
            "at a flagged angle depend on the start route of the 2D solve. The gradient is of "
            "the returned branch (the UNRELIABLE level is refused).")
    if state["non_unique"]:
        notes.append(
            f"Non-unique post-stall solution: {int(state['n_branches']) + 1} converged branches exist. "
            "The gradient is of the returned branch.")
    extended = state["polar_extended"]
    if extended:
        notes.append(
            f"Live section polars extended by the coupling ({len(extended)}): the knot set is frozen "
            "at the converged state.")
    if two_variable:
        notes.append("Two-variable decambering: the gradient includes the section moment residual.")
    if rcond < 1e-8:
        notes.append(
            f"The coupling Jacobian is ill-conditioned (reciprocal condition number {rcond:.1e}): "
            "the gradient is unreliable near this fold.")
    return notes
