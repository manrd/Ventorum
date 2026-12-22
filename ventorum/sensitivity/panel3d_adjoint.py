# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Adjoint gradients of the 3D panel solver for flight-condition inputs.

The 3D panel solve is a linear system ``A mu = b`` for the body doublets
``mu`` [m^2/s] (:class:`ventorum.panel3d.solver.PanelSolver`). The matrix
``A`` holds the body influence, the mirror or ground-image influence and the
wake strips folded on the trailing-edge columns. The right-hand side is
``b = -B sigma``, with the source strengths ``sigma = -n . V_onset``. One
factorization serves all conditions of a configuration (unit-onset
superposition), so the discrete adjoint reuses the factors:

    A^T lambda_j = (df_j/dmu)^T
    df_j/dx = df_j/dx|mu + lambda_j . (db/dx - dA/dx mu)

for each scalar output ``f_j`` (CL, CY, Cl, Cm, Cn and the Trefftz CDi) and
each flight-condition input ``x`` (alpha, beta, V_inf, rho, p, q, r and the
ground height h). This is the Lagrangian method at the converged state
(Martins and Hwang 2013; Martins and Ning 2021, ch. 6). No automatic
differentiation runs through the solve.

In free air the geometry does not move with the condition: ``dA/dx = 0``
and ``db/dx`` follows from the analytic derivative of the onset. In ground
effect the ground plane turns with the attitude (its normal is the lift
direction turned by the bank angle) and the wake direction is the free
stream projected on it, so ``A``, ``B sigma`` and the Trefftz geometry
change with alpha, beta and h. Their derivatives are central differences of
the assembly in float64 (the panel kernels and the mesh are unchanged by
the condition), assembled on the host for every backend so that the
precision of the production solve does not enter the differences. The
far-field switch is a non-smooth choice between two formulas, so the
near/far choice of every pair is frozen at the base geometry on both sides
of the difference: the derivative is then the one of the selected smooth
branch. The result notes report the smallest relative distance of a pair
from its switch. In ground effect they also warn when it is below ten
assembly steps, where a central difference of the production solve can
cross the switch; in free air the matrix does not depend on the condition,
so no pair can cross it and the note gives the margin only.

On a half mesh the symmetric and the antisymmetric systems solve the two
parity parts of the doublets. The full-mesh doublet vector is
``[sym + asym, sym - asym]``, so the two adjoint right-hand sides are the
sum and the difference of the body and mirror parts of ``df/dmu``. When the
production solve uses the full-mesh sub-solver for a lateral condition, the
adjoint uses that sub-solver. At a symmetric base condition, some lateral
inputs need the full mesh only in their perturbed solves: p and r with a
reference point off the symmetry plane (their onsets mix the two parities)
and, in ground effect, beta (both wake sheets turn to the same side). For
these inputs the adjoint keeps the half-mesh factors and adjoint vectors and
takes the residual derivative ``X`` from the full-mesh assembly. It maps to
the parity parts as ``(X_right + X_left) / 2`` and ``(X_right - X_left) / 2``.

References
----------
* J. R. R. A. Martins and J. T. Hwang, "Review and unification of methods
  for computing derivatives of multidisciplinary computational models",
  AIAA Journal 51(11), 2013, pp. 2582-2599.
* J. R. R. A. Martins and A. Ning, "Engineering Design Optimization",
  Cambridge University Press, 2021, ch. 6.
* J. L. Hess and A. M. O. Smith, "Calculation of potential flow about
  arbitrary bodies", Progress in Aerospace Sciences 8, 1967, pp. 1-138:
  the source-doublet panel method.
* L. Morino and C. C. Kuo, "Subsonic potential aerodynamics for complex
  configurations: a general theory", AIAA Journal 12(2), 1974, pp. 191-197:
  the wake doublet condition.
* E. Trefftz, "Prandtlsche Tragflaechen- und Propeller-Theorie", Zeitschrift
  fuer angewandte Mathematik und Mechanik 1, 1921: the Trefftz-plane drag.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ventorum.aero.system import (
    freestream_direction,
    is_symmetric_condition,
    lift_direction,
)
from ventorum.core.datatypes import FlightCondition
from ventorum.panel3d.post import (
    _condition_arrays,
    _integrate_batch,
    _surface_velocity_batch,
    _trefftz_batch,
    _trefftz_factors,
)
from ventorum.panel3d.solver import (
    PanelSolver,
    transposed_lu_solve,
)
from ventorum.sensitivity.errors import GradientScopeError

#: Inputs of :func:`gradients` that the 3D panel adjoint covers.
PANEL_WRT = ("alpha", "beta", "V_inf", "rho", "h", "p", "q", "r")

#: Outputs of :func:`gradients` that the 3D panel adjoint covers. ``"CD"``
#: is the total drag of the production result, which is the Trefftz drag.
PANEL_OUTPUTS = ("CL", "CY", "CDi", "CD", "Cl", "Cm", "Cn")

#: Requested output name -> field of the panel result. The total drag of the
#: production result is the Trefftz induced drag (it has no profile drag).
_OUTPUT_ALIAS = {"CD": "CDi"}

_RATE_NAMES = ("p", "q", "r")

#: Inputs that move the ground configuration (plane normal or wake direction).
_GROUND_INPUTS = ("alpha", "beta", "h")

# Base finite-difference steps, as the check module uses.
_STEP_ANGLE = 1.0e-4
_STEP_RELATIVE = 1.0e-4

#: Relative step of the assembly differences in ground effect. The
#: difference of the float64 assembly has a truncation error of order
#: step^2 and a round-off floor of order eps / step (amplified by the LU
#: solve). Measured on a ground case (h=0.5 m, beta 3 deg, 6 x 5 half
#: mesh), the largest relative change of the gradient between consecutive
#: steps of a ladder is 8e-8 from 1e-4 to 3e-5, 1e-7 to 1e-5, 3e-7 to
#: 3e-6, 7e-7 to 1e-6 and 1.5e-6 to 3e-7: below 1e-5 the round-off grows
#: as 1/step. The truncation at 1e-5 is below the round-off.
_ASSEMBLY_STEP = 1.0e-5


def _check_panel_names(outputs: Any, wrt: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Check the output and input names of a panel gradient call."""
    outs = tuple(outputs)
    ins = tuple(wrt)
    if not outs:
        raise ValueError(f"No output requested; use one or more of {list(PANEL_OUTPUTS)}.")
    if not ins:
        raise ValueError(f"No input requested; use one or more of {list(PANEL_WRT)}.")
    for o in outs:
        if o == "CDp":
            raise GradientScopeError(
                "The 3D panel solver does not report a profile drag (CDp is None in its "
                "result); its total drag CD is the Trefftz induced drag. Use output 'CD' "
                "or 'CDi'.")
        if o in ("strip_force", "section_cl"):
            raise GradientScopeError(
                f"Output {o!r} is a vector output; gradient_vjp is not available for the "
                "3D panel solver. Use a scalar output.")
        if o not in PANEL_OUTPUTS:
            raise GradientScopeError(
                f"Output {o!r} is not available for the 3D panel solver; use one of "
                f"{list(PANEL_OUTPUTS)}.")
    for w in ins:
        if w not in PANEL_WRT:
            raise GradientScopeError(
                f"Input {w!r} is not covered by the 3D panel adjoint (stage B covers the "
                f"flight-condition inputs {list(PANEL_WRT)}). The geometry inputs (nodes, "
                "planform, sections, controls), the reference values, phi and mach are "
                "later stages; they raise GradientScopeError for now.")
    return outs, ins


def _prepare_case(ac: Any, condition: FlightCondition, settings: Any) -> dict:
    """Build the mesh and the panel solver of one gradient case.

    Follow the setup of :meth:`ventorum.solvers.panel3d.PanelMethodSolver.solve`
    for the mesh, the reference values and the backend choice. Force the
    direct ground LU and keep the factors (adjoint gradient call).
    """
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.mesh import _check_no_node_displacements
    from ventorum.solvers.panel3d import (
        _CHORD_SPACINGS,
        _DEFAULT_N_CHORD,
        _KUTTA_OPTIONS,
        _build_geometry,
        _ground_of,
        _has_antisymmetric_control,
        _option,
        PanelMethodSolver,
    )
    from ventorum.utils.validation import (
        _check_dense_matrix_size,
        _validate_solver_settings,
        check_flight_condition_values,
        check_symmetric_root_on_plane,
        validate_aircraft,
    )

    validate_aircraft(ac)
    if ac.bodies:
        raise GradientScopeError(
            "The 3D panel adjoint does not cover slender bodies (stage B covers lifting "
            "surfaces). Use solver_type 'vlm' for a body gradient, or remove the bodies.")
    _validate_solver_settings(settings, panel_surfaces=ac.surfaces)
    check_flight_condition_values(condition)
    mach = getattr(condition, "mach", None)
    if mach is not None and float(mach) > 0.0:
        raise GradientScopeError(
            "The 3D panel method has no compressibility correction (mach > 0). "
            "Use mach=None or solver_type 'vlm'.")
    for surf in ac.surfaces:
        check_symmetric_root_on_plane(surf)
        _check_no_node_displacements(surf)
    auto = ac._auto_reference_values()
    ac.compute_reference_values(auto=auto)
    s_ref, b_ref, c_ref = float(ac.S_ref), float(ac.b_ref), float(ac.c_ref)
    ref_point = np.asarray(ac.moment_reference(), dtype=np.float64)

    kutta = _option(settings, "panel_kutta", "morino", _KUTTA_OPTIONS)
    if kutta != "morino":
        raise GradientScopeError(
            "The 3D panel adjoint covers the Morino Kutta condition only (stage B). "
            "The pressure Kutta adjoint is a later stage; use panel_kutta='morino'.")
    chord_spacing = _option(settings, "panel_chord_spacing", "cosine", _CHORD_SPACINGS)
    wake_length = getattr(settings, "panel_wake_length", None)
    if wake_length is not None:
        wake_length = float(wake_length)
    n_chord = (int(settings.n_chord) if getattr(settings, "n_chord", None) is not None
               else _DEFAULT_N_CHORD)
    use_symmetry = bool(getattr(settings, "use_symmetry", True))
    scale_root_thickness = bool(getattr(settings, "panel_scale_root_thickness", True))

    ground = _ground_of(condition, None, ref_point)
    all_surfs_sym = all(s.is_symmetric for s in ac.surfaces) and not _has_antisymmetric_control(ac)
    all_conds_sym = is_symmetric_condition(condition, ground)
    use_half = bool(use_symmetry and all_surfs_sym and all_conds_sym)

    section_coords = []
    for surf in ac.surfaces:
        coords = []
        for sec in surf.sections:
            shape = getattr(sec, "shape", None)
            coords.append(airfoil("0012").coords if shape is None else airfoil(shape).coords)
        section_coords.append(coords)

    geometry = _build_geometry(
        ac, settings, section_coords, n_chord, chord_spacing, use_half, scale_root_thickness
    )
    mesh = geometry.mesh
    _check_dense_matrix_size(geometry.n_panels)

    in_ground = ground is not None
    # One condition: one configuration (the ground group or the free-air one).
    n_configs = 1
    resolver = PanelMethodSolver()
    backend, device, precision, reason = resolver._resolve_backend(
        settings, geometry.n_panels, n_configs, in_ground
    )
    solver = PanelSolver(
        mesh,
        wake_length=wake_length,
        S_ref=s_ref,
        b_ref=b_ref,
        c_ref=c_ref,
        ref_point=ref_point,
        kutta="morino",
        backend=backend,
        dtype=precision if backend == "gpu" else None,
        # Fixed decision: a gradient call uses the direct LU, not Krylov.
        ground_solver="direct",
    )
    solver._keep_factors_adjoint = True
    grounds = None if ground is None else [ground]
    results = solver.solve_conditions([condition], grounds=grounds)
    return {
        "aircraft": ac,
        "condition": condition,
        "settings": settings,
        "solver": solver,
        "result": results[0],
        "ground": ground,
        "ref_point": ref_point,
        "backend": backend,
        "device": device,
        "precision": precision,
        "half": bool(use_half),
        "reason": reason,
    }


#: Inputs that keep a symmetric state symmetric (as the lattice adjoint).
_SYMMETRIC_WRT = ("alpha", "V_inf", "rho", "h", "q")

#: Outputs that keep a symmetric state symmetric (longitudinal only).
_SYMMETRIC_OUTPUTS = ("CL", "CDi", "CD", "Cm")


def _symmetric_gradient(wrt: tuple[str, ...], outputs: tuple[str, ...]) -> bool:
    """Return True when the folded symmetric system gives the exact adjoint.

    The fold constrains the doublets to the symmetric subspace. A derivative
    with respect to an antisymmetric input (beta, p, r) or of an
    antisymmetric output (CY, Cl, Cn) needs the antisymmetric system, also
    when the base condition is symmetric.
    """
    return (all(w in _SYMMETRIC_WRT for w in wrt)
            and all(o in _SYMMETRIC_OUTPUTS for o in outputs))


def _solve_unit(case: dict, wrt: tuple[str, ...], outputs: tuple[str, ...]) -> None:
    """Select the solver and configuration of the adjoint of one condition.

    In ground effect with a lateral condition on a half mesh, the production
    solve uses the full-mesh sub-solver. Its system is the one to transpose.
    On a half mesh with a symmetric base condition but an antisymmetric
    input or output, solve the antisymmetric system too (the production
    solve did not need it).
    """
    solver = case["solver"]
    condition = case["condition"]
    coeffs = solver._condition_coeffs(condition)
    key, wake_dir, ground = solver._config_key(condition, None)
    if solver.mesh.half and not solver._symmetric_config(wake_dir, ground):
        unit = solver._full_mesh_solver()
        key = unit._config_key(condition, None)[0]
    else:
        unit = solver
    cfg = unit._configs.get(key)
    if cfg is None:
        raise RuntimeError("The panel solve did not keep the configuration of the condition.")
    parities = unit._parities_needed([coeffs])
    if (unit.mesh.half and parities == ["sym"]
            and not _symmetric_gradient(wrt, outputs)):
        # The antisymmetric response is needed by the adjoint even though
        # the condition has no antisymmetric part. Protect the factors of the
        # base configuration from the factor pool.
        unit._protected_factors.add(cfg.key)
        try:
            unit._ensure(cfg, ["sym", "asym"])
        finally:
            unit._protected_factors.discard(cfg.key)
        parities = ["sym", "asym"]
    missing = [p for p in parities if cfg.systems.get(p) is None]
    if missing:
        raise RuntimeError(
            f"The adjoint needs the LU factors of parity {missing}, but the solve dropped them."
        )
    case.update({"unit": unit, "cfg": cfg, "parities": parities, "coeffs": coeffs})


def _parity_states(case: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the full-mesh doublets and the parity parts of one condition.

    The full-mesh vector of a half mesh is ``[sym + asym, sym - asym]`` (the
    right half and its mirror). A full mesh has one parity, ``"full"``.
    """
    unit = case["unit"]
    cfg = case["cfg"]
    coeffs = case["coeffs"]
    parts = {}
    mu = np.zeros(len(unit.centroids), dtype=np.float64)
    for parity in case["parities"]:
        _, cols = unit._parity_sign_cols(parity)
        part = cfg.unit_mu[:, list(cols)] @ coeffs[list(cols)]
        parts[parity] = part
        mu += part
    if not unit.mesh.half:
        mu_full = mu
    else:
        left = parts["sym"] - parts.get("asym", np.zeros_like(parts["sym"]))
        mu_full = np.concatenate([mu, left])
    return mu_full, parts


def _trefftz_wash(factors: Any, gv: np.ndarray) -> np.ndarray:
    """Return the normal wash [m/s] of one vortex strength vector of the Trefftz plane.

    Use the same strip formula as :func:`ventorum.panel3d.post._trefftz_batch`:
    ``gv`` holds the strength of each trailing vortex (right end, left end,
    and in ground effect their images with the sign pattern of the source).
    """
    vy, vz, ny, nz, _ = factors
    return np.sum(gv[None, :] * vy, axis=-1) * ny + np.sum(gv[None, :] * vz, axis=-1) * nz


def _trefftz_wash_length(factors: Any, gamma: np.ndarray, ground: bool) -> np.ndarray:
    """Return ``w_n,s l_s`` [m] of the Trefftz plane for one circulation vector.

    Use the same strip formula as :func:`ventorum.panel3d.post._trefftz_batch`:
    the wash of the trailing vortices (and their ground images) times the strip
    length.
    """
    gv = np.concatenate([gamma, -gamma])
    if ground:
        gv = np.concatenate([gv, -gv])
    return _trefftz_wash(factors, gv) * factors[4]


def _trefftz_wash_transpose(factors: Any, z: np.ndarray, ground: bool) -> np.ndarray:
    """Return ``K^T z`` [m/s], with K the wash matrix ``d wash / d gamma``.

    The wash matrix is not symmetric (each strip has its own length and
    evaluation point), so the derivative of ``gamma . wash`` needs both
    ``K gamma`` and ``K^T gamma``. The rows of K are the strips and its
    columns are the vortex strengths: ``K[s, t]`` is the wash at strip s of a
    unit strength t at the right end, minus the left end (and, in ground
    effect, minus the image ends, plus their images). The transpose product
    is the same sum with the strip weights on the columns.
    """
    vy, vz, ny, nz, _ = factors
    w_y = z * ny
    w_z = z * nz
    t = vy.T @ w_y + vz.T @ w_z
    n = z.size
    signs = (1.0, -1.0) if not ground else (1.0, -1.0, -1.0, 1.0)
    return sum(sign * t[k * n:(k + 1) * n] for k, sign in enumerate(signs))


def _post_outputs(unit: PanelSolver, condition: FlightCondition, mu_full: np.ndarray,
                  gamma: np.ndarray, factors: Any, ground: bool) -> dict[str, float]:
    """Return the six panel outputs of a fixed doublet state for one condition.

    Use the batch functions of the production CPU path: the same formulas as
    :meth:`PanelSolver._evaluate_results_batch`.
    """
    geom = unit._full_geom
    coeffs = unit._condition_coeffs(condition)
    gradient = (unit._grad_op @ mu_full).reshape(-1, 3)
    omega = coeffs[3:] * np.array([-1.0, 1.0, -1.0])
    onset = (coeffs[:3] - np.cross(
        omega, np.asarray(geom.centroid) - unit.ref_point[None, :]
    ))[None, :, :]
    _, speed, rho, lift, drag = _condition_arrays([condition])
    rates = np.array([bool(np.any(coeffs[3:] != 0.0))])
    _, cp = _surface_velocity_batch(onset, geom.normal, gradient[None], speed, rates)
    forces = _integrate_batch(
        cp, geom, speed, rho, lift, drag, unit.S_ref, unit.b_ref, unit.c_ref, unit.ref_point,
    )
    if gamma.size:
        cdi = _trefftz_batch(gamma[None, :], speed, rho, unit.S_ref, factors, ground)
    else:
        cdi = np.zeros(1)
    out = {name: float(values[0]) for name, values in forces.items()}
    out["CDi"] = float(cdi[0])
    return out


def _near_state_partials(case: dict) -> dict[str, np.ndarray]:
    """Return the doublet gradient of the near-field outputs on the full mesh."""
    unit = case["unit"]
    condition = case["condition"]
    mu_full = case["mu_full"]
    geom = unit._full_geom
    gradient = (unit._grad_op @ mu_full).reshape(-1, 3)
    coeffs = case["coeffs"]
    omega = coeffs[3:] * np.array([-1.0, 1.0, -1.0])
    onset = (coeffs[:3] - np.cross(
        omega, np.asarray(geom.centroid) - unit.ref_point[None, :]
    ))[None, :, :]
    speed = np.array([float(condition.V_inf)])
    rates = np.array([bool(np.any(coeffs[3:] != 0.0))])
    velocity, _ = _surface_velocity_batch(onset, geom.normal, gradient[None], speed, rates)

    alpha = float(condition.alpha)
    beta = float(condition.beta)
    l_hat = lift_direction(alpha)
    u_hat = freestream_direction(alpha, beta)
    y_hat = np.cross(l_hat, u_hat)
    area = np.asarray(geom.area)
    normal = np.asarray(geom.normal)
    arm = np.asarray(unit._moment_points) - np.asarray(unit.ref_point)[None, :]
    cross_rn = np.cross(arm, normal)
    s_ref, b_ref, c_ref = unit.S_ref, unit.b_ref, unit.c_ref
    dforce = {
        "CL": -area * (normal @ l_hat) / s_ref,
        "CY": -area * (normal @ y_hat) / s_ref,
        "Cl": area * cross_rn[:, 0] / (s_ref * b_ref),
        "Cm": -area * cross_rn[:, 1] / (s_ref * c_ref),
        "Cn": area * cross_rn[:, 2] / (s_ref * b_ref),
    }
    v = velocity[0]
    inv_v2 = 2.0 / float(condition.V_inf) ** 2
    return {name: inv_v2 * (unit._grad_op.T @ (weight[:, None] * v).reshape(-1))
            for name, weight in dforce.items()}


def _half_mapping(unit: PanelSolver, full: np.ndarray) -> dict[str, np.ndarray]:
    """Return the parity parts of a full-mesh vector from the half-mesh parts.

    ``full = [body, mirror]``; ``sym = body + mirror`` and
    ``asym = body - mirror`` for the right half.
    """
    if not unit.mesh.half:
        return {"full": full}
    n = len(unit.centroids)
    body = full[:n]
    mirror = full[n:]
    return {"sym": body + mirror, "asym": body - mirror}


def _output_state_partials(case: dict, outs: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return dF/d(state) with shape (N, n_out) for each parity.

    The state of a parity is the part of the right-half doublets that its
    system solves. The near-field loads and the Trefftz drag give the full
    mesh gradient first; the half mapping then splits it.
    """
    unit = case["unit"]
    cfg = case["cfg"]
    condition = case["condition"]
    mu_full = case["mu_full"]
    n_out = len(outs)
    full_partials = np.zeros((mu_full.size, n_out), dtype=np.float64)

    near = [o for o in outs if o != "CDi"]
    if near:
        state = _near_state_partials(case)
        for o in near:
            full_partials[:, outs.index(o)] = state[o]

    if "CDi" in outs:
        k = outs.index("CDi")
        wake = cfg.full_wake
        gamma = case["gamma"]
        if gamma.size:
            factors = case["trefftz_factors"]
            ground = cfg.ground is not None
            wash_len = _trefftz_wash_length(factors, gamma, ground)
            d_quadratic = wash_len + _trefftz_wash_transpose(
                factors, gamma * factors[4], ground)
            speed = float(condition.V_inf)
            dcdi = -d_quadratic / (speed**2 * unit.S_ref)
            dmu = np.zeros(mu_full.size, dtype=np.float64)
            np.add.at(dmu, wake.wake_up, dcdi)
            np.subtract.at(dmu, wake.wake_lo, dcdi)
            full_partials[:, k] = dmu
    return _half_mapping(unit, full_partials)


def _coeff_derivative(condition: FlightCondition, name: str) -> np.ndarray:
    """Return d(coeffs)/dx of the six unit-onset weights for one input."""
    alpha = float(condition.alpha)
    beta = float(condition.beta)
    v_inf = float(condition.V_inf)
    d = np.zeros(6)
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    if name == "alpha":
        d[:3] = v_inf * np.array([-sa * cb, 0.0, ca * cb])
    elif name == "beta":
        d[:3] = v_inf * np.array([-ca * sb, -cb, -sa * sb])
    elif name == "V_inf":
        d[:3] = np.array([ca * cb, -sb, sa * cb])
    elif name in _RATE_NAMES:
        d[3 + _RATE_NAMES.index(name)] = 1.0
    return d


def _base_step(unit: PanelSolver, condition: FlightCondition, name: str) -> float:
    """Return the base finite-difference step of one input."""
    if name in ("alpha", "beta"):
        return _STEP_ANGLE
    if name == "V_inf":
        return _STEP_RELATIVE * abs(float(condition.V_inf))
    if name == "rho":
        return _STEP_RELATIVE * abs(float(condition.rho))
    if name == "h":
        return _STEP_RELATIVE * abs(float(condition.h))
    if name in _RATE_NAMES:
        length = unit.b_ref if name in ("p", "r") else unit.c_ref
        return _STEP_RELATIVE * 2.0 * abs(float(condition.V_inf)) / max(length, 1e-12)
    return _STEP_ANGLE


def _factors_at(unit: PanelSolver, condition: FlightCondition, cache: dict) -> Any:
    """Return the Trefftz factors of a perturbed ground condition (no solve).

    The factors depend on the attitude and the height only; the cache reuses
    them across the outputs of one input and step.
    """
    key = (round(float(condition.alpha), 15), round(float(condition.beta), 15),
           None if condition.h is None else round(float(condition.h), 15))
    if key not in cache:
        config_key, wake_dir, ground = unit._config_key(condition, None)
        cfg = unit._new_config(config_key, wake_dir, ground)
        cache[key] = _trefftz_factors(cfg.full_wake, cfg.wake_dir, cfg.ground)
    return cache[key]


def _direct_derivatives(case: dict, outs: tuple[str, ...], name: str) -> dict[str, float]:
    """Return df/dx of all outputs at the fixed doublet state (central Richardson).

    Differentiate the production post-processing only: the onset, the speed,
    the axes and (in ground effect) the Trefftz factors of the condition.
    One evaluation gives all outputs.
    """
    unit = case["unit"]
    condition = case["condition"]
    cfg = case["cfg"]
    mu_full = case["mu_full"]
    gamma = case["gamma"]
    factors0 = case["trefftz_factors"]
    x0 = float(getattr(condition, name))
    h = _base_step(unit, condition, name)
    if h == 0.0:
        return dict.fromkeys(outs, 0.0)
    ground = cfg.ground is not None
    move_ground = ground and name in _GROUND_INPUTS
    cache = case.setdefault("factors_cache", {})

    def evaluate(value: float) -> dict[str, float]:
        cond = dataclasses.replace(condition, **{name: value})
        factors = _factors_at(unit, cond, cache) if move_ground else factors0
        return _post_outputs(unit, cond, mu_full, gamma, factors, ground)

    def diff(step: float) -> dict[str, float]:
        plus = evaluate(x0 + step)
        minus = evaluate(x0 - step)
        return {o: (plus[o] - minus[o]) / (2.0 * step) for o in outs}

    coarse = diff(h)
    fine = diff(0.5 * h)
    return {o: (4.0 * fine[o] - coarse[o]) / 3.0 for o in outs}


def _far_margin(unit: PanelSolver, cfg: Any = None) -> float:
    """Return the smallest relative distance of a pair from the far-field switch.

    The pair set is target centroid against source panel: the body, the
    mirror on a half mesh, the wake strip panels, and in ground effect their
    ground images. A value small against the finite-difference step means
    that a pair can cross the switch.
    """
    from ventorum.panel3d.kernels import _precompute_geometry

    if not np.isfinite(unit.far_ratio):
        return float("inf")
    targets = np.asarray(unit.centroids)
    panel_sets = [unit.body_verts]
    if unit.mesh.half:
        panel_sets.append(unit._body_verts_m)
    ground = None
    if cfg is not None:
        panel_sets.append(cfg.wake.panels)
        if unit.mesh.half and cfg.wake_panels_m is not None:
            panel_sets.append(cfg.wake_panels_m)
        ground = cfg.ground
    sets = []
    for panels in panel_sets:
        if panels is None or len(panels) == 0:
            continue
        geom = _precompute_geometry(np.asarray(panels, dtype=np.float64))
        sets.append((np.asarray(geom.far_centre), np.asarray(geom.diameter)))
    if ground is not None:
        normal, offset = np.asarray(ground[0], dtype=float), float(ground[1])
        for centre, panel_diam in list(sets):
            height = centre @ normal - offset
            sets.append((centre - 2.0 * height[:, None] * normal[None, :], panel_diam))
    best = np.inf
    for centre, diam in sets:
        for start in range(0, len(targets), 256):
            rows = targets[start:start + 256]
            r = np.linalg.norm(rows[:, None, :] - centre[None, :, :], axis=-1)
            thr = float(unit.far_ratio) * diam[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.abs(r / thr - 1.0)
            rel = np.where(thr > 0.0, rel, np.inf)
            best = min(best, float(np.min(rel)))
    return best


def _host_pair(unit: PanelSolver, panels: np.ndarray, cols: tuple[int, ...],
               far_ratio: float, want_rhs: bool = True) -> tuple:
    """Assemble one panel set with the numpy kernels on the host in float64.

    Returns ``(C, R)``: the doublet potentials with shape (N, M) [-] and,
    with *want_rhs*, the source sums with shape (N, K) in m^2/s per unit
    onset. The host assembly is the float64 reference of every backend, so
    the adjoint differences do not depend on the precision of the
    production solve.
    """
    from ventorum.panel3d.kernels import doublet_pair_matrix, pair_system

    if not want_rhs:
        return doublet_pair_matrix(unit.centroids, panels, None, 1.0, far_ratio=far_ratio), None
    sigma = np.ascontiguousarray(unit._unit_sigma[:, list(cols)])
    return pair_system(unit.centroids, panels, None, 1.0, sigma, far_ratio=far_ratio)


def _far_mask_base(unit: PanelSolver, panels: np.ndarray) -> np.ndarray:
    """Return the far-field mask of a panel set at the base geometry.

    The targets are the collocation points of the solver, which do not move
    with the flight condition.
    """
    from ventorum.panel3d.kernels import _far_mask, _precompute_geometry

    geom = _precompute_geometry(np.asarray(panels, dtype=np.float64))
    return _far_mask(np.asarray(unit.centroids, dtype=np.float64), geom, float(unit.far_ratio))


def _frozen_pair(unit: PanelSolver, panels: np.ndarray, base_panels: np.ndarray,
                 cols: tuple[int, ...], want_rhs: bool = True) -> tuple:
    """Assemble one panel set with the near/far choice of the base geometry.

    The far-field switch is a non-smooth choice between the exact and the
    far formula. Assemble both formulas and select each pair with the mask
    of the base geometry, so that the difference over the step is the
    derivative of one smooth branch, also when a pair is within the step of
    its switch.

    Returns ``(C, R)``: the doublet potentials with shape (N, M) [-] and,
    with *want_rhs*, the source sums with shape (N, K) in m^2/s per unit
    onset.
    """
    from ventorum.panel3d.kernels import doublet_pair_matrix, source_potential

    mask = _far_mask_base(unit, base_panels)
    c = doublet_pair_matrix(unit.centroids, panels, None, 1.0, far_ratio=np.inf)
    if mask.any():
        c_far = doublet_pair_matrix(unit.centroids, panels, None, 1.0, far_ratio=0.0)
        c = np.where(mask, c_far, c)
    if not want_rhs:
        return c, None
    s = source_potential(unit.centroids, panels, far_ratio=np.inf)
    if mask.any():
        s_far = source_potential(unit.centroids, panels, far_ratio=0.0)
        s = np.where(mask, s_far, s)
    sigma = np.ascontiguousarray(unit._unit_sigma[:, list(cols)])
    return c, s @ sigma


def _ground_system(unit: PanelSolver, cfg: Any, parity: str,
                   base_cfg: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one ground system on the host in float64.

    Returns ``(A, R)``: the doublet matrix with shape (N, N) [-] and the
    source sums with shape (N, K) in m^2/s per unit onset. The sets are the
    body, the mirror on a half mesh, their ground images and the wake strips
    with their images, as in :meth:`PanelSolver._ground_matrix`, but with
    the numpy kernels on the host for every backend. No factorization.

    With *base_cfg* the near/far choice of every pair comes from that
    configuration (frozen far-field mask, see :func:`_frozen_pair`).
    """
    from ventorum.panel3d.images import reflect_panels_plane
    from ventorum.panel3d.kutta import strip_influence_matrix
    from ventorum.panel3d.solver import _fold_wake

    sign, cols = unit._parity_sign_cols(parity)
    normal, offset = cfg.ground
    half = bool(unit.mesh.half)
    body_m = unit._body_verts_m if half else None
    image = reflect_panels_plane(unit.body_verts, normal, offset)
    image_m = reflect_panels_plane(body_m, normal, offset) if half else None
    wake, wake_m = cfg.wake.panels, cfg.wake_panels_m
    wake_g = reflect_panels_plane(wake, normal, offset)
    wake_yg = reflect_panels_plane(wake_m, normal, offset) if wake_m is not None else None
    if base_cfg is None:
        base_image = base_image_m = None
        base_wake = base_wake_m = base_wake_g = base_wake_yg = None
    else:
        b_normal, b_offset = base_cfg.ground
        base_image = reflect_panels_plane(unit.body_verts, b_normal, b_offset)
        base_image_m = reflect_panels_plane(body_m, b_normal, b_offset) if half else None
        base_wake, base_wake_m = base_cfg.wake.panels, base_cfg.wake_panels_m
        base_wake_g = reflect_panels_plane(base_wake, b_normal, b_offset)
        base_wake_yg = (reflect_panels_plane(base_wake_m, b_normal, b_offset)
                        if base_wake_m is not None else None)

    def assemble(panels: np.ndarray | None, base_panels: np.ndarray | None,
                 want_rhs: bool = True) -> tuple:
        if panels is None or len(panels) == 0:
            return None, None
        if base_panels is None:
            return _host_pair(unit, panels, cols, unit.far_ratio, want_rhs)
        return _frozen_pair(unit, panels, base_panels, cols, want_rhs)

    mat_a = rhs = None
    for panels, base_panels, s in (
        (unit.body_verts, None, 1.0),
        (body_m, None, sign),
        (image, base_image, 1.0),
        (image_m, base_image_m, sign),
    ):
        block, sums = assemble(panels, base_panels)
        if block is None:
            continue
        mat_a = s * block if mat_a is None else mat_a + s * block
        rhs = s * sums if rhs is None else rhs + s * sums
    d_strip = None
    for panels, base_panels, s in (
        (wake, base_wake, 1.0),
        (wake_m, base_wake_m, sign),
        (wake_g, base_wake_g, 1.0),
        (wake_yg, base_wake_yg, sign),
    ):
        block, _ = assemble(panels, base_panels, False)
        if block is None:
            continue
        block = strip_influence_matrix(block, cfg.wake.strip_panel_indices)
        d_strip = s * block if d_strip is None else d_strip + s * block
    if d_strip is not None:
        _fold_wake(mat_a, d_strip, cfg.wake)
    return mat_a, rhs


def _config_of(unit: PanelSolver, condition: FlightCondition) -> Any:
    """Return the configuration of one condition (wake geometry, no matrices)."""
    key, wake_dir, ground = unit._config_key(condition, None)
    return unit._new_config(key, wake_dir, ground)


def _assemble_ground(unit: PanelSolver, condition: FlightCondition, parity: str) -> tuple:
    """Return ((A, source sums), cfg) of a ground configuration for one parity.

    Body influence, ground image influence, wake strips and their images
    at the ground plane of the condition, on the host in float64 (see
    :func:`_ground_system`). No factorization.
    """
    cfg = _config_of(unit, condition)
    return _ground_system(unit, cfg, parity), cfg


def _ground_system_derivative(unit: PanelSolver, condition: FlightCondition, name: str,
                              parity: str, base_cfg: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """Return dA/dx and d(source sums)/dx of a ground system by central differences.

    The panel kernels are smooth in the plane offset and in the attitude, so
    the truncation error of a central difference of the float64 assembly is
    of order step^2. The round-off is of order eps / step per entry, and the
    LU solve of the adjoint amplifies it: the step (_ASSEMBLY_STEP) is large
    enough that the round-off stays below the truncation. The far-field mask
    is frozen at *base_cfg* (the base condition), so a pair that is within
    the step of its switch keeps the formula of the base geometry.
    """
    x0 = float(getattr(condition, name))
    scale = 1.0 if name in ("alpha", "beta") else max(abs(x0), 1.0e-2)
    step = _ASSEMBLY_STEP * scale
    plus = dataclasses.replace(condition, **{name: x0 + step})
    minus = dataclasses.replace(condition, **{name: x0 - step})
    a_p, rhs_p = _ground_system(unit, _config_of(unit, plus), parity, base_cfg)
    a_m, rhs_m = _ground_system(unit, _config_of(unit, minus), parity, base_cfg)
    return (a_p - a_m) / (2.0 * step), (rhs_p - rhs_m) / (2.0 * step), step


def _to_host(value: Any) -> np.ndarray:
    """Return a numpy float64 host array of a numpy array or torch tensor."""
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64)
    import torch

    return value.detach().to(dtype=torch.float64, device="cpu").numpy()


def _panel_values(result: Any) -> dict[str, float]:
    """Return the scalar outputs of a PanelResult."""
    cdi = float(result.CDi_trefftz)
    return {
        "CL": float(result.CL),
        "CY": float(result.CY),
        "CDi": cdi,
        "CD": cdi,
        "Cl": float(result.Cl),
        "Cm": float(result.Cm),
        "Cn": float(result.Cn),
    }


def _needs_full_mesh_residual(unit: PanelSolver, cfg: Any, name: str) -> bool:
    """Return True if a lateral input needs the full-mesh residual derivative.

    About a reference point off the symmetry plane, the roll and yaw unit
    onsets are not antisymmetric: they also hold a uniform heave ``-p y_ref``
    and a surge ``r y_ref`` [m/s], so they mix the two parities, in free air
    and in ground effect. In ground effect a beta perturbation also turns
    both wake sheets of a half mesh to the same side, not as a mirror pair.
    The production solve uses the full-mesh sub-solver for these
    conditions, so the adjoint differentiates that full-mesh system. The
    other inputs keep the half-mesh path.
    """
    if not unit.mesh.half:
        return False
    if name in ("p", "r") and float(unit.ref_point[1]) != 0.0:
        return True
    return cfg.ground is not None and name == "beta"


def _full_mesh_residual(
    case: dict,
    outs: tuple[str, ...],
    ins: tuple[str, ...],
    lambdas: dict[str, np.ndarray],
) -> dict:
    """Return the full-mesh adjoint residual terms for those inputs.

    The half-mesh factors give the adjoint vectors of the symmetric and
    antisymmetric parity states. The source sums of the lateral inputs (and
    in ground effect the matrix and source-sum derivatives) are assembled on
    the full mesh, where the wake and the onset columns have their
    production geometry. The full residual maps to the parity states as
    ``(X_right + X_left) / 2`` and ``(X_right - X_left) / 2``. In free air
    the matrix does not depend on the condition, so the residual is
    ``-R_full dc`` with the float64 host source sums ``R_full`` of the full
    body (no difference and no stored source matrix).
    """
    from ventorum.panel3d.kernels import source_rhs

    unit = case["unit"]
    condition = case["condition"]
    coeffs = case["coeffs"]
    mu_full = case["mu_full"]
    n_half = len(unit.centroids)
    full_unit = unit._full_mesh_solver()
    ground_deriv = {}
    if case["cfg"].ground is None:
        full_rhs = source_rhs(full_unit.centroids, full_unit.body_verts,
                              full_unit._unit_sigma, far_ratio=full_unit.far_ratio)
    else:
        full_cfg = _config_of(full_unit, condition)
        _, full_rhs = _ground_system(full_unit, full_cfg, "full")
        for name in ins:
            if name in _GROUND_INPUTS:
                ground_deriv[name] = _ground_system_derivative(
                    full_unit, condition, name, "full", full_cfg
                )
    residual = {}
    for name in ins:
        dc = _coeff_derivative(condition, name)
        db = -full_rhs @ dc
        if name in ground_deriv:
            d_a, d_rhs, _ = ground_deriv[name]
            db = db - d_rhs @ coeffs
            db = db - d_a @ mu_full
        residual[name] = (
            0.5 * (db[:n_half] + db[n_half:]),
            0.5 * (db[:n_half] - db[n_half:]),
        )
    values = {}
    for name in ins:
        x_sym, x_asym = residual[name]
        out = {}
        for k, o in enumerate(outs):
            total = 0.0
            if "sym" in lambdas:
                total += float(lambdas["sym"][:, k] @ x_sym)
            if "asym" in lambdas:
                total += float(lambdas["asym"][:, k] @ x_asym)
            out[o] = total
        values[name] = out
    return values


def _adjoint(case: dict, outs: tuple[str, ...], ins: tuple[str, ...]) -> tuple[dict, dict, float]:
    """Run the adjoint solves and return (values, jacobian, forward mismatch)."""
    unit = case["unit"]
    cfg = case["cfg"]
    condition = case["condition"]
    coeffs = case["coeffs"]
    parities = case["parities"]
    result = case["result"]

    values = _panel_values(result)

    # Trefftz factors and circulation of the base configuration.
    unit._trefftz_geometry(cfg)
    case["trefftz_factors"] = cfg.trefftz_factors
    wake = cfg.full_wake
    case["gamma"] = case["mu_full"][wake.wake_up] - case["mu_full"][wake.wake_lo]

    # dF/d(state) and the transposed solves, all outputs together per parity.
    state_partials = _output_state_partials(case, outs)
    lambdas = {}
    for parity in parities:
        rhs = np.column_stack([state_partials[parity][:, k] for k in range(len(outs))])
        lambdas[parity] = transposed_lu_solve(cfg.systems[parity], rhs)

    full_names = tuple(n for n in ins if _needs_full_mesh_residual(unit, cfg, n))
    half_names = tuple(n for n in ins if n not in full_names)
    full_values = (
        _full_mesh_residual(case, outs, full_names, lambdas)
        if full_names else {}
    )

    # Source sums of the base condition per parity.
    base_rhs = {}
    if half_names:
        for parity in parities:
            if cfg.ground is None:
                base_rhs[parity] = _to_host(unit._body_system(parity)[1])
            else:
                _, rhs = _ground_system(unit, cfg, parity)
                base_rhs[parity] = rhs

    jacobian: dict = {o: {} for o in outs}
    for name in ins:
        dc = _coeff_derivative(condition, name)
        ground_deriv = None
        if (cfg.ground is not None and name in _GROUND_INPUTS
                and name not in full_names):
            ground_deriv = {
                parity: _ground_system_derivative(unit, condition, name, parity, cfg)
                for parity in parities
            }
        direct = _direct_derivatives(case, outs, name)
        for o in outs:
            total = direct[o]
            if name in full_names:
                total += full_values[name][o]
            else:
                for parity in parities:
                    _, cols = unit._parity_sign_cols(parity)
                    c_p = coeffs[list(cols)]
                    dc_p = dc[list(cols)]
                    rhs_p = base_rhs[parity]
                    db = -rhs_p @ dc_p
                    if ground_deriv is not None:
                        d_a, d_rhs, _ = ground_deriv[parity]
                        db = db - d_rhs @ c_p
                        db = db - d_a @ case["parts"][parity]
                    total += float(lambdas[parity][:, outs.index(o)] @ db)
            jacobian[o][name] = float(total)

    # Forward mismatch: the production result against the post-processing of
    # its own doublets. As in the lattice forward check, force components
    # share the scale of the force vector and moment components share the
    # scale of the moment vector, with the same force floor; the Trefftz
    # drag uses its own value, or the force floor at an exact zero.
    from ventorum.sensitivity.adjoint import _FORCE_SCALE_FLOOR, _FORCE_VECTOR, _MOMENT_VECTOR

    again = _post_outputs(unit, condition, case["mu_full"], case["gamma"],
                          case["trefftz_factors"], cfg.ground is not None)
    force_scale = max(max(abs(values[k]) for k in _FORCE_VECTOR), _FORCE_SCALE_FLOOR)
    moment_scale = max(max(abs(values[k]) for k in _MOMENT_VECTOR), force_scale)
    worst = 0.0
    for o in outs:
        ref = values[o]
        got = again.get(o, ref)
        if o in _FORCE_VECTOR:
            denom = force_scale
        elif o in _MOMENT_VECTOR:
            denom = moment_scale
        else:
            denom = abs(ref) if ref != 0.0 else force_scale
        if not (np.isfinite(got) and np.isfinite(ref)):
            worst = float("inf")
            continue
        rel = abs(got - ref) / denom if denom > 0.0 else (0.0 if got == ref else float("inf"))
        worst = max(worst, rel)
    return values, jacobian, worst


def gradients_panel3d(
    geometry: Any,
    condition: FlightCondition,
    settings: Any,
    *,
    outputs: tuple[str, ...] = ("CL", "CD", "Cm"),
    wrt: tuple[str, ...] = ("alpha",),
    axes: str = "body",
) -> Any:
    """Compute adjoint gradients of the 3D panel solver for flight-condition inputs.

    Entry point of :func:`ventorum.gradients` for ``solver_type="panel3d"``
    (stage B: Morino Kutta, fixed geometry). See the module notes for the
    method and the limits.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry. It is not changed.
    condition : FlightCondition
        Flight condition. Angles in rad, height in m.
    settings : SolverSettings
        Solver settings. The Kutta condition must be ``"morino"``.
    outputs : tuple of str
        Outputs from ``"CL", "CY", "CDi", "CD", "Cl", "Cm", "Cn"``.
    wrt : tuple of str
        Inputs from ``"alpha", "beta", "V_inf", "rho", "h", "p", "q", "r"``.
    axes : str
        Axes of the moments (the panel result reports body-axis moments;
        the value is kept for the interface).

    Returns
    -------
    GradientResult
        Values, jacobian, device, precisions, method, partials, forward
        mismatch, solve counts, symmetry flag and notes.
    """
    from ventorum.sensitivity.adjoint import GradientResult
    from ventorum.solvers.lattice_base import as_aircraft

    outs, ins = _check_panel_names(outputs, wrt)
    if axes != "body":
        raise GradientScopeError(
            f"The 3D panel result reports body-axis moments only, so axes={axes!r} is not "
            "covered by its adjoint. Use axes='body'.")
    if "h" in ins and condition.h is None:
        raise GradientScopeError(
            "Input 'h' needs a height in the flight condition (FlightCondition h [m], ground "
            "effect); the condition has h=None.")
    ac = as_aircraft(geometry).clone()
    # The validation of the settings edits its fields; keep the caller's.
    settings = settings.clone()
    case = _prepare_case(ac, condition, settings)
    # CD is the Trefftz drag; solve each distinct output once.
    unique = tuple(dict.fromkeys(_OUTPUT_ALIAS.get(o, o) for o in outs))
    _solve_unit(case, ins, unique)
    mu_full, parts = _parity_states(case)
    case["mu_full"] = mu_full
    case["parts"] = parts

    values_u, jacobian_u, worst = _adjoint(case, unique, ins)
    values = {o: values_u[_OUTPUT_ALIAS.get(o, o)] for o in outs}
    jacobian = {o: dict(jacobian_u[_OUTPUT_ALIAS.get(o, o)]) for o in outs}
    unit = case["unit"]
    cfg = case["cfg"]
    precision = case["precision"]
    margin = _far_margin(unit, cfg)
    notes = [
        "Discrete adjoint of the Morino 3D panel solve (Martins and Hwang 2013; "
        "Martins and Ning 2021, ch. 6).",
        "The mesh and the wake are frozen at the base geometry, and so is the "
        "near/far choice of every far-field pair in the assembly differences "
        f"(the closest pair is {margin:.3g} relative from its switch).",
        "The panel result has no profile drag: CD is the Trefftz induced drag.",
    ]
    if cfg.ground is not None and margin < 10.0 * _ASSEMBLY_STEP:
        notes.append(
            f"The closest pair is {margin:.3g} relative from the far-field switch, below "
            f"ten assembly steps ({10.0 * _ASSEMBLY_STEP:.3g}): central differences of the "
            "production solve can disagree with this gradient there, because they cross "
            "the switch. Use one-sided differences on the side away from it.")
    if "rho" in ins:
        notes.append(
            "The panel coefficients do not depend on rho (only Cp enters): every d/drho "
            "is zero to round-off.")
    if cfg.ground is not None:
        notes.append(
            "Ground effect: the gradient call uses the direct LU (no Krylov). The "
            "derivatives of the system matrix, the source sums and the Trefftz factors "
            "with respect to alpha, beta and h use central differences of the float64 "
            "assembly, because the ground plane turns with the attitude.")
    if unit.mesh.half:
        notes.append(
            "Half mesh: the symmetric and the antisymmetric systems give the two "
            "parity parts of the adjoint." if len(case["parities"]) > 1 else
            "Half mesh: the symmetric system gives the adjoint.")
    if precision == "float32":
        notes.append(
            "Float32 gradients (GPU float32 factors): the gradient gate of float32 is "
            "1e-3 relative; check_gradients uses this tolerance by default.")
    if case["backend"] != "numpy":
        notes.append(f"Panel backend: {case['backend']} ({case['reason']}).")
    return GradientResult(
        values={o: values[o] for o in outs},
        jacobian=jacobian,
        device="cuda" if case["backend"] == "gpu" else "cpu",
        precision_primal=precision,
        precision_gradient=precision,
        partials=("factors:torch" if case["backend"] == "gpu" else f"factors:{unit.cpu_lu}"),
        forward_mismatch=worst,
        n_adjoint=len(case["parities"]),
        n_solves=1,
        symmetric=bool(unit.mesh.half),
        notes=notes,
    )
