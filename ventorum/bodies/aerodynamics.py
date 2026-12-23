"""Isolated slender bodies in incompressible potential flow.

M. M. Munk (NACA Report 184), R. T. Jones (NACA Report 835) and
J. R. Spreiter (NACA Report 962) give the cross-flow momentum method.
H. Multhopp (NACA TM 1036) uses the square of the local fuselage width
in the pitching moment integral. See the theory chapter on bodies.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from ventorum.aero.system import freestream_direction, lift_direction, rotation_velocity, side_direction
from ventorum.bodies.geometry import SlenderBody, validate_body
from ventorum.core.datatypes import FlightCondition
from ventorum.core.errors import InputError
from ventorum.reference.analytic3d import ellipsoid_coefficients
from ventorum.utils.validation import (
    _check_array,
    _check_reference_values,
    _finite_value,
    check_flight_condition_values,
)

#: Largest number of (target, point) pairs in one chunk of :func:`line_velocity`.
_PAIR_CHUNK = 200_000

# Tenuon calls of line_velocity since the last reset, per thread: a solve
# calls it in its own thread, so the marks of parallel cases do not mix.
_run_state = threading.local()


def _tenuon_selected() -> bool:
    """Return True when the manual Tenuon kernel backend selection is active."""
    from ventorum.aero import vortex as _vortex

    if _vortex._backend_setting() != "tenuon":
        return False
    from ventorum.utils import tenuon as _tp

    if not _tp.available():
        return False
    return _vortex.get_kernel_backend() == "tenuon"


def _note_tenuon_run() -> None:
    """Record that one :func:`line_velocity` call of this thread ran on the Tenuon kernel."""
    _run_state.count = int(getattr(_run_state, "count", 0)) + 1


def consume_tenuon_run() -> bool:
    """Return True when a Tenuon ``line_velocity`` call ran in this thread since the reset, and reset the mark."""
    used = int(getattr(_run_state, "count", 0)) > 0
    _run_state.count = 0
    return used


def reset_tenuon_run() -> None:
    """Forget the Tenuon ``line_velocity`` marks of earlier solves in this thread."""
    _run_state.count = 0


@dataclass(frozen=True, slots=True)
class BodyLoads:
    """Loads of one body about the specified reference point.

    :func:`isolated_loads` and ``SolverResult.details["body_loads"]`` give the
    isolated body with its ground image. ``details["body_induced_loads"]``
    gives the load in the field of the lifting surfaces.

    Attributes
    ----------
    force : numpy.ndarray
        Force [N] in geometry axes.
    moment : numpy.ndarray
        Moment [N m] in geometry axes.
    CL, CY : float
        Lift and side force coefficients [-] in wind axes.
    Cl, Cm, Cn : float
        Roll, pitch and yaw moment coefficients [-] in flight-dynamics axes.
    """

    force: np.ndarray
    moment: np.ndarray
    CL: float
    CY: float
    Cl: float
    Cm: float
    Cn: float


def lamb_factor(fineness: float) -> float:
    """Return the apparent-mass difference k2 - k1 [-] of a prolate spheroid.

    Use the axial and transverse integrals of H. Lamb, Hydrodynamics
    (1932), article 114. The fineness [-] is length divided by diameter.
    """
    f = _finite_value("fineness", fineness)
    if f < 1:
        raise InputError("The fineness of a prolate spheroid must be at least one.")
    axial, transverse, _ = ellipsoid_coefficients(f, 1.0, 1.0)
    return transverse / (2 - transverse) - axial / (2 - axial)


def _couple_factors(body: SlenderBody) -> tuple[float, float]:
    """Return the finite-length factors [-] of the couple of the lateral and of the vertical cross flow.

    Each factor is the couple of an ellipsoid divided by its slender limit
    (H. Lamb, Hydrodynamics, 1932, article 114). The ellipsoid has the
    length, the largest width and the largest height of the complete body,
    as for the load in the field of the lifting surfaces. Both factors of a
    round body are k2 - k1. The first factor is negative for a body that is
    wider than long, and the second one for a body that is higher than long.
    """
    width, height = np.max(body.width), np.max(body.height)
    # The scale does not change the integrals. This one gives a round body each digit of lamb_factor.
    size = np.sqrt(width * height)
    k1, ky, kz = (value / (2 - value) for value in
                  ellipsoid_coefficients(body.length / size, width / size, height / size))
    return float((ky - k1) * (width / height)), float((kz - k1) * (height / width))


def _middle(body: SlenderBody) -> np.ndarray:
    """Return the centre of the section at half the length of the complete body in local axes [m]."""
    x = 0.5 * (body.x[0] + body.x[-1])
    return np.array([x, 0.0, 0.0 if body.centerline_z is None else np.interp(x, body.x, body.centerline_z)])


def isolated_loads(
    body: SlenderBody,
    condition: FlightCondition,
    S_ref: float,
    b_ref: float,
    c_ref: float,
    ref_point: np.ndarray | None = None,
) -> BodyLoads:
    """Compute the isolated free-air loads by cross-flow momentum.

    Use the Munk moment with Multhopp's elliptic-section weighting.
    The body is alone in the stream: :mod:`ventorum.bodies.induced` gives
    the load in the field of the lifting surfaces.
    Integrate by parts to retain the exact endpoint terms at a blunt base.

    The force is the flux of cross momentum through the end of the body, or
    through the separation station. The cross flow at an end far from the
    nose is two-dimensional, so the finite length does not change the force.
    A closed body has no force. A first station with a size is a solid front
    face. There is no momentum ahead of it, so the momentum of this station
    is a force on the face. The finite length changes the couple about
    the middle of the complete body. The factors of this couple in pitch and
    in yaw are exact for a closed ellipsoid (H. Lamb, Hydrodynamics, 1932,
    article 114). Both are k2 - k1 for a round body. The force then moves
    from the middle to the reference point. H. J. Allen and E. W. Perkins
    (NACA Report 1048, equation 2) give the force per unit length.
    L. H. Jorgensen (NASA TR R-474, equation 2.1) writes it with k2 - k1 and
    then uses one. ``validation/open_end.py`` compares the load of bodies
    with an open end and with a front face with a boundary solution.

    Parameters
    ----------
    body : SlenderBody
        Body geometry [m] and attitude [rad].
    condition : FlightCondition
        Speed [m/s], angles [rad], rates [rad/s] and density [kg/m^3].
        This free-air contribution excludes ground and wing interference.
    S_ref : float
        Reference area [m^2].
    b_ref, c_ref : float
        Reference span and chord [m].
    ref_point : array_like or None
        Moment and rotation centre [m] in geometry axes. None uses the origin.

    Returns
    -------
    BodyLoads
        Forces [N], moments [N m] and coefficients [-].
    """
    validate_body(body)
    check_flight_condition_values(condition)
    _check_reference_values(S_ref, b_ref, c_ref)
    ref = np.zeros(3) if ref_point is None else _check_array("ref_point [m]", ref_point, (3,))
    origin, axes = body._frame()
    x = body.x
    if body.separation_x is not None:
        x = np.append(x[x < body.separation_x], body.separation_x)
    z = np.zeros_like(x) if body.centerline_z is None else np.interp(x, body.x, body.centerline_z)
    dx, dz = np.diff(x), np.diff(z)
    arms = (origin - ref) + np.outer(x, axes[:, 0]) + np.outer(z, axes[:, 2])
    middle = (origin - ref) + axes @ _middle(body)
    # Resolve the stream in the body frame. Keep the small angles in rad
    # so that the linear lift and moment slopes are independent of angle.
    u = freestream_direction(condition.alpha, condition.beta) @ axes
    angles = np.array([np.arcsin(np.clip(u[1], -1, 1)), np.arctan2(u[2], u[0])])
    onset = np.broadcast_to(angles, (len(x), 2)).copy()
    rotation = rotation_velocity(condition, arms)
    if rotation is not None:
        onset += (rotation @ axes[:, 1:]) / condition.V_inf

    # A local change of slope can give two cross-flow values at one
    # station. Use the slope of each interval on its two ends.
    slope = dz / dx
    flow = np.stack((onset[:-1], (onset[:-1] + onset[1:]) / 2, onset[1:]), axis=1)
    flow[:, :, 1] -= slope[:, None]
    stations = np.column_stack((x[:-1], (x[:-1] + x[1:]) / 2, x[1:]))
    if body.profile == "spheroid":
        added = body.area(stations)[..., None]
    else:
        height = np.interp(stations, body.x, body.height)
        width = np.interp(stations, body.x, body.width)
        added = np.pi / 4 * np.stack((height**2, width**2), axis=-1)
    momentum = (condition.rho * condition.V_inf**2 * added * flow) @ axes[:, 1:].T

    # The integral of r cross dP is [r cross P] - integral(dr cross P).
    # P is cubic at most on each interval. Simpson integration is exact.
    # P is zero ahead of the nose, also if the first station has a size.
    force = momentum[-1, -1]
    mean = (momentum[:, 0] + 4 * momentum[:, 1] + momentum[:, 2]) / 6
    dr = np.outer(dx, axes[:, 0]) + np.outer(dz, axes[:, 2])
    couple = np.cross(arms[-1] - middle, force) - np.cross(dr, mean).sum(axis=0)
    # The separation station limits the integral. The complete body sets
    # the factors of the couple about its middle. The force has no factor.
    # Only the vertical momentum gives a couple about the local y axis.
    lateral, vertical = _couple_factors(body)
    couple = lateral * couple + (vertical - lateral) * (couple @ axes[:, 1]) * axes[:, 1]
    moment = couple + np.cross(middle, force)

    return _body_loads(force, moment, condition, S_ref, b_ref, c_ref)


def _body_loads(force, moment, condition, S_ref, b_ref, c_ref):
    """Resolve force [N] and moment [N m] with aircraft area [m^2], span and chord [m]."""
    scale = 0.5 * condition.rho * condition.V_inf**2 * S_ref
    return BodyLoads(
        force=force, moment=moment,
        CL=float(force @ lift_direction(condition.alpha) / scale),
        CY=float(force @ side_direction(condition.alpha, condition.beta) / scale),
        Cl=float(-moment[0] / (scale * b_ref)), Cm=float(moment[1] / (scale * c_ref)),
        Cn=float(-moment[2] / (scale * b_ref)),
    )


def _pitch_loads(lift, moment, condition, S_ref, c_ref):
    """Return the record of a lift [N] and a pitching moment [N m] with aircraft area [m^2] and chord [m].

    The force is along the lift direction. The side force, the rolling
    moment and the yawing moment are exactly zero.
    """
    scale = 0.5 * condition.rho * condition.V_inf**2 * S_ref
    return BodyLoads(
        force=lift * lift_direction(condition.alpha), moment=np.array([0.0, moment, 0.0]),
        CL=float(lift / scale), CY=0.0, Cl=0.0, Cm=float(moment / (scale * c_ref)), Cn=0.0,
    )


def interference_factors(tau: float) -> tuple[float, float]:
    """Return the mid-wing factors K_W(B) and K_B(W) [-] for diagnostics.

    J. R. Spreiter (NACA Report 962) and W. C. Pitts, J. N. Nielsen and
    G. E. Kaattari (NACA Report 1307) use the exposed wing as the reference.
    The radius divided by total semi-span is 0 <= tau < 1 [-].
    """
    t = _finite_value("tau", tau)
    if not 0 <= t < 1:
        raise InputError("The radius ratio tau must satisfy 0 <= tau < 1.")
    d = 1 - t
    total = (1 + t)**2
    if t <= 0.5:
        body = 2 * ((1 + t*t)**2 * np.arctan(t) + t * (1 - t*t) - np.pi * t*t) / (np.pi * d*d)
    else:
        # Write atan(t) = pi/4 - atan(x). Cancel the common d^2 before
        # division. The remainder x - atan(x) starts with x^3/3.
        x = d / (1 + t)
        if x < 0.02:
            y = x*x
            remainder = x**3 * (1/3 - y * (1/5 - y * (1/7 - y * (1/9 - y/11))))
        else:
            remainder = x - np.arctan(x)
        body = total / 2 + 2 / np.pi * ((1 + t*t)**2 * remainder / d**2 - x * (1 + t + t*t))
    return float(total - body), float(body)


def line_velocity(
    targets: np.ndarray, points: np.ndarray, sources: np.ndarray, doublets: np.ndarray,
) -> np.ndarray:
    """Sum the velocity of discrete line sources and doublets.

    Use the free-space potential of J. Katz and A. Plotkin, Low-Speed
    Aerodynamics (2001). Include each axial quadrature weight in the
    strength. A circular cylinder has doublet density 2 S v_perp [m^3/s].
    Evaluate row chunks of targets to bound the temporary storage.

    Parameters
    ----------
    targets : array_like
        Evaluation points [m], shape (m, 3). Keep them off the singularities.
    points : array_like
        Quadrature points on the body axis [m], shape (n, 3).
    sources : array_like
        Volume fluxes [m^3/s], shape (n,). Positive is outward.
    doublets : array_like
        Vector doublet strengths [m^4/s], shape (n, 3).

    Returns
    -------
    numpy.ndarray
        Induced velocity [m/s] in geometry axes, shape (m, 3).
    """
    targets = _check_array("targets [m]", targets, (None, 3))
    points = _check_array("points [m]", points, (None, 3))
    sources = _check_array("sources [m^3/s]", sources, (len(points),))
    doublets = _check_array("doublets [m^4/s]", doublets, (len(points), 3))
    # Use C-ordered target rows. Then the sum over the points runs in the
    # same order for every memory layout of the input, as in a loop over
    # the targets.
    targets = np.ascontiguousarray(targets)
    if _tenuon_selected():
        from ventorum.utils import tenuon as _tp

        targets_c = np.ascontiguousarray(targets, dtype=np.float64)
        if len(targets_c) == 0:
            _note_tenuon_run()
            return np.empty((0, 3), dtype=np.float64)
        if len(points) == 0:
            _note_tenuon_run()
            return np.zeros_like(targets_c)
        points_c = np.ascontiguousarray(points, dtype=np.float64)
        sources_c = np.ascontiguousarray(sources, dtype=np.float64)
        doublets_c = np.ascontiguousarray(doublets, dtype=np.float64)
        velocity = np.empty((len(targets_c), 3), dtype=np.float64)
        try:
            _tp.core().laplace_line_singularity_eval_into(
                targets_c, points_c, sources_c, doublets_c, velocity, None, 0,
            )
        except ValueError as exc:
            raise InputError("A velocity target coincides with a line singularity.") from exc
        _note_tenuon_run()
        return velocity
    velocity = np.empty_like(targets)
    # One temporary of about _PAIR_CHUNK entries holds a target chunk.
    step = max(1, min(len(targets), _PAIR_CHUNK // max(1, len(points))))
    for start in range(0, len(targets), step):
        stop = min(len(targets), start + step)
        delta = targets[start:stop, None, :] - points[None, :, :]
        r2 = np.einsum("ijk,ijk->ij", delta, delta)
        if np.any(r2 == 0):
            raise InputError("A velocity target coincides with a line singularity.")
        radial = sources[None, :] - 3 * np.einsum("ijk,jk->ij", delta, doublets) / r2
        velocity[start:stop] = np.sum(
            (radial[:, :, None] * delta + doublets[None, :, :]) / (r2 * np.sqrt(r2))[:, :, None],
            axis=1,
        )
    return velocity / (4 * np.pi)
