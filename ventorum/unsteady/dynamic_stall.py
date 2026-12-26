"""Implicit section matching for the prescribed-wake lattice.

Use the single attachment state of M. Goman and A. Khrabrov (1994),
Journal of Aircraft 31(5), 1109-1115, or the low-speed vortex model
of W. Sheng, R. A. McD. Galbraith and F. N. Coton (2007, 2008).
Use the Kirchhoff relation of
J. G. Leishman and T. S. Beddoes (1989), Journal of the American
Helicopter Society 34(3), 3-17. The lattice already supplies the wake
lag and the apparent mass. Only the change due to separation goes into
the section law. The two modes follow R. Mukherjee and A. Gopalarathnam
(2006) and the steady V1 section moment correction of Stadlberger (2016).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from scipy import linalg as sl

from ventorum.aero.system import GroundPlane
from ventorum.core.constants import MACH_LIMIT_INCOMPRESSIBLE
from ventorum.core.datatypes import LinearAirfoil, TabulatedAirfoil
from ventorum.core.errors import InputError
from ventorum.viscous._strip_reads import gap_flags, read_strips, resolve_strips
from ventorum.viscous.alpha_correction import (
    _chord_position,
    _clean_section_points,
    _GROUND_LIFT_NOTE,
    _POLAR_HEIGHT_NOTE,
    _StripPolars,
)


#: Start of the warning for a strip solve that did not converge. The
#: result builders apply the numerical trust penalty when they find it.
NOT_CONVERGED_NOTE = "The strip Newton solve did not converge."
#: Start of the warning for the low-Mach stall model above Mach 0.3. The
#: result builders apply the compressibility penalty when they find it.
LOCAL_MACH_NOTE = "The peak local Mach number"

# The agent reserves both Newton attempts and all line search trials.
_NEWTON_ITERATIONS = 50
_MAX_HALVINGS = 10


@dataclass(frozen=True, slots=True)
class GomanKhrabrov:
    """Set the Goman and Khrabrov (1994) separation lag.

    Parameters
    ----------
    tau1, tau2 : float
        Relaxation time and stall delay in units of c/(2 V) [-]. Use the
        local chord c [m] and onset speed V [m/s]. The NACA 0015 ramp
        values of Goman and Khrabrov (1994, p. 1111) are 0.52 and 4.5
        in units of c/V. Set both to zero for the static polar.
    """

    tau1: float = 1.04
    tau2: float = 9.0

    def __post_init__(self) -> None:
        for name in ("tau1", "tau2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise InputError(f"{name} must be a finite nonnegative number in units of c/(2 V).")


@dataclass(frozen=True, slots=True)
class ShengGalbraithCoton:
    """Set the low-Mach stall delay and the leading-edge vortex loads.

    Use the NACA 0012 onset and return data of W. Sheng, R. A. McD.
    Galbraith and F. N. Coton (2007, 2008, J. Solar Energy Engineering
    130, 031013, Table 1 and Eqs. 7 to 19). Use the vortex strength of
    E. Dyachuk (2015, Table 3.1). The numerical defaults for t_v and
    t_vl come from P. F. Melani et al. (2024, Table 5). In their
    Beddoes-Leishman model these values set vortex decay and convection
    time, respectively. Their Eq. A.37 gives the signed arm factor b2
    and uses the convection time in the moment phase.
    The separation lag before onset and the vortex feed follow
    E. Dyachuk and A. Goude (2015, Energies 8, 1353-1372, Eqs. 10 to
    13). The arm law follows G. Bangga, T. Lutz and
    M. Arnold (2020, wes-2020-75, Eqs. 26 and 27).
    These defaults need calibration for the section and flow.

    Parameters
    ----------
    alpha_ss, alpha_ds0 : float
        Static stall angle and intercept of the fast ramp fit [rad].
        Measure the magnitudes from the section zero-lift angle [rad].
    r0 : float
        Reduced pitch rate at the break in the onset fit [rad per
        semichord travel time].
    t_alpha, t_r : float
        Angle lag and recovery lag in units of c/(2 V) [-]. Use the
        local chord c [m] and speed V [m/s].
    t_v, t_vl : float
        Time to the peak of the vortex pulse and scale of the squared
        cosine decay in units of c/(2 V) [-]. Here t_v also sets the
        moment phase and the time scale for loss of attachment.
        The pulse ends at t_v + t_vl / 2.
    b1, b2 : float
        Vortex normal force gain [-] and signed moment arm factor [-].
        A negative b2 gives a nose-down moment at positive incidence.
    t_f : float
        Separation time before onset in units of c/(2 V) [-].
        Dyachuk and Goude (2015) use 3 for this time constant.
    """

    alpha_ss: float = math.radians(14.95)
    alpha_ds0: float = math.radians(18.73)
    r0: float = 0.01
    t_alpha: float = 3.90
    t_v: float = 6.0
    t_vl: float = 7.5
    t_r: float = 5.82
    b1: float = 0.75
    b2: float = -0.25
    t_f: float = 3.0

    def __post_init__(self) -> None:
        for name in ("alpha_ss", "alpha_ds0", "r0", "t_alpha", "t_v", "t_vl", "t_r", "b1", "b2", "t_f"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise InputError(f"{name} must be a finite number.")
            if name not in ("b1", "b2") and value <= 0:
                raise InputError(f"{name} must be positive.")
        if self.alpha_ds0 < self.alpha_ss:
            raise InputError("alpha_ds0 must be at least alpha_ss [rad].")
        if self.b1 < 0:
            raise InputError("b1 must be nonnegative.")


def _validate_model(polars, model):
    """Check the section inputs before the lattice march."""
    if polars is None:
        raise InputError("dynamic_stall requires section polars.")
    if model is not None and not isinstance(model, (GomanKhrabrov, ShengGalbraithCoton)):
        raise InputError("dynamic_stall must be a GomanKhrabrov or ShengGalbraithCoton instance or None.")


# Gauss-Legendre nodes and weights on the unit interval.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(4)
_RULE = tuple(zip(0.5 * (1 + _NODES), 0.5 * _WEIGHTS, strict=True))


def _delayed_reads(model, initial):
    """Return the polar reads after the current lookup for one residual."""
    if initial or model is None:
        return 0
    if isinstance(model, ShengGalbraithCoton):
        return 1
    return len(_RULE) if model.tau1 > 0 else int(model.tau2 > 0)


@dataclass(frozen=True, slots=True)
class _StripStep:
    """Specify the basis and polar operations for one strip solve."""

    two: bool
    rebuild: bool
    initial: bool
    reads: int


def _strip_step(step, model, n_chord, has_cm, *, same_lu, previous_two):
    """Plan one solve from the step index, section data and bound factor.

    A steady sheet, its load and a trim probe all use step zero.
    A repeated later step reads the previous accepted state but can
    reuse the basis of the last trial.
    """
    two = n_chord > 1 and has_cm
    rebuild = not same_lu or previous_two != two
    initial = step == 0
    return _StripStep(two, rebuild, initial, 1 + _delayed_reads(model, initial))


def _integrate(previous, ratio, forcing, xp):
    """Advance attachment [-] over dt/tau1 [-] with the exponential kernel.

    Integrate in the cumulative weight of the exponential. This gives
    the exact step response and keeps positive weights for a stiff lag.
    The forcing takes a fraction of the time step in [0, 1].
    """
    weight = -xp.expm1(-ratio)
    mean = 0.0
    for node, w in _RULE:
        fraction = 1 + xp.log1p(-node * weight) / ratio
        mean = mean + w * forcing(fraction)
    return previous + weight * (mean - previous)


def _kirchhoff(cl, slope, linear, a0, xp):
    """Invert the static lift law. Return X [-] and dX/dalpha [1/rad]."""
    valid = xp.abs(linear) > 1e-12
    denom = xp.where(valid, linear, xp.ones_like(linear))
    ratio = xp.where(valid, cl / denom, xp.ones_like(linear))
    root = xp.sqrt(xp.clip(ratio, 0.25, 1.0))
    x = (2 * root - 1)**2
    derivative = 2 * (2 * root - 1) / root * (slope - ratio * a0) / denom
    return x, xp.where((ratio > 0.25) & (ratio < 1), derivative, xp.zeros_like(x))


def _factor(x, derivative, xp):
    """Return the Kirchhoff lift factor [-] and its slope [1/rad]."""
    root = xp.sqrt(xp.clip(x, 0.0, 1.0))
    return 0.25 * (1 + root)**2, 0.25 * (1 + root) * derivative / xp.clip(root, 1e-15, None)


def _dynamic_target(data, alpha, cl, slope, previous, model, ds, rate, xp):
    """Evaluate the trial state from the last accepted step, without changing it."""
    a0, zero = data["polar_slope"], data["polar_zero"]
    linear = a0 * (alpha - zero)
    static, d_static = _kirchhoff(cl, slope, linear, a0, xp)
    if not _delayed_reads(model, previous is None):
        return cl, slope, static, alpha
    delayed = alpha - (model.tau2 / ds) * rate

    def forcing(fraction):
        angle = previous[2] + fraction * (delayed - previous[2])
        lift, m = read_strips(data, angle, xp)[:2]
        state, derivative = _kirchhoff(lift, m, a0 * (angle - zero), a0, xp)
        return xp.stack((state, fraction * derivative))

    if model.tau1 == 0:
        x, dx = forcing(1.0)
    else:
        old = xp.stack((previous[1], xp.zeros_like(alpha)))
        x, dx = _integrate(old, ds / model.tau1, forcing, xp)
    # Keep the tabulated value even if the static ratio needed clipping.
    f, df = _factor(x, dx, xp)
    f0, df0 = _factor(static, d_static, xp)
    return cl + linear * (f - f0), slope + a0 * (f - f0) + linear * (df - df0), x, delayed


def _onset_side(data, delayed, model, xp):
    """Return the signed onset flag for the next step from the accepted angle [rad]."""
    offset = delayed - data["polar_zero"]
    peak = xp.where(offset >= 0, data["has_max"], data["has_min"])
    return xp.where(peak & (xp.abs(offset) >= model.alpha_ss), xp.sign(offset), xp.zeros_like(offset))


def _vortex(age, model, xp):
    """Return the pulse gain and moment arm [-] at age in semichord times [-].

    Stop at the first zero of the decay in Sheng et al. (2008), Eq. 16b.
    The squared cosine would otherwise give another pulse without onset.
    The arm follows the centre of pressure law of Leishman and Beddoes
    (1989) as given by G. Bangga, T. Lutz and M. Arnold (2020), Wind
    Energy Science preprint wes-2020-75, Eqs. 26 and 27, p. 5. There
    the cosine phase stays in [0, pi] while the vortex crosses the
    chord. Here the pulse peaks at t_v, when the vortex reaches the
    trailing edge. Hold the arm after t_v. Thus the centre of pressure
    does not move forward again during the decay.
    """
    phase = math.pi * xp.clip(age / model.t_v, 0.0, 1.0)
    growth = xp.sin(0.5 * phase)**1.5
    decay = xp.cos(math.pi * xp.clip((age - model.t_v) / model.t_vl, 0.0, 0.5))**2
    gain = xp.where(age < model.t_v + 0.5 * model.t_vl, model.b1 * growth * decay, xp.zeros_like(age))
    return gain, model.b2 * (1 - xp.cos(phase))


def _sheng_target(data, alpha, cl, slope, previous, model, ds, rate, xp):
    """Return trial loads [-], section slopes [1/rad] and the vortex state.

    Follow Sheng et al. (2008), Eqs. 7 to 17. Invert the supplied lift
    curve for separation as in the Goman-Khrabrov path. Before onset
    use E. Dyachuk and A. Goude (2015), Eqs. 10 to 12. After onset apply
    the return time to recovery. Keep the trigger fixed during
    all Newton iterations and free-flight trials of this step. The
    recovery target uses the lagged angle, and the recovery adds the
    lag T_r. This double lag can give late reattachment.
    """
    a0, zero = data["polar_slope"], data["polar_zero"]
    linear = a0 * (alpha - zero)
    static, d_static = _kirchhoff(cl, slope, linear, a0, xp)
    end = model.t_v + 0.5 * model.t_vl
    if not _delayed_reads(model, previous is None):
        # A steady start above the threshold has already shed its vortex.
        age = xp.where(xp.abs(alpha - zero) >= model.alpha_ss, end, -xp.ones_like(alpha))
        null = xp.zeros_like(alpha)
        return cl, slope, static, alpha, null, null, null, alpha, static, age

    _, old_x, _, _, _, old_alpha, old_lag, old_target, side, old_age = previous
    # Negative age arms the trigger. A spent pulse stays at its end
    # until the accepted incidence drops below the threshold.
    elapsed = xp.clip(old_age, 0.0, end) + ds
    age = xp.where(side != 0, xp.clip(elapsed, 0.0, end), -xp.ones_like(ds))

    # Exact first-order lag for linear incidence over the step. The
    # kinematic rate is independent of the trial turns. Apply the shift
    # only on the outward stroke, on either side of zero lift.
    ratio = ds / model.t_alpha
    w = -xp.expm1(-ratio)
    d_lag = 1 - w / ratio
    lag = old_lag + w * (old_alpha - old_lag) + d_lag * (alpha - old_alpha)
    shift = (model.alpha_ds0 - model.alpha_ss) * xp.clip(rate / (ds * model.r0), -1.0, 1.0)
    delayed = lag - xp.where((old_alpha - zero) * rate > 0, shift, xp.zeros_like(shift))
    polar, m = read_strips(data, delayed, xp)[:2]
    target, d_target = _kirchhoff(polar, m, a0 * (delayed - zero), a0, xp)
    d_target = d_target * d_lag

    # Before onset, D = f' - X decays for a full step. The change
    # in f' contributes at midstep. Write X as a weighted sum to
    # retain small increments and keep X in [0, 1].
    before = age < 0
    half_weight = -xp.expm1(-0.5 * ds / model.t_f)
    after_weight = xp.where(target > old_x, -xp.expm1(-ds / model.t_r), -xp.expm1(-ds / model.t_v))
    weight = xp.where(before, half_weight, after_weight)
    change = target - old_x
    change = xp.where(before, change + (1 - half_weight) * (old_target - old_x), change)
    x = old_x + weight * change
    dx = weight * d_target
    f, df = _factor(x, dx, xp)
    f0, df0 = _factor(static, d_static, xp)
    lift = cl + linear * (f - f0)
    slope = slope + a0 * (f - f0) + linear * (df - df0)

    # Project the vortex normal force into lift and drag. The feed is the
    # lagged attachment minus the static value, C_N^v = B1 (f'' - f) V_x,
    # of E. Dyachuk and A. Goude (2015), Energies 8, 1353-1372, Eqs. 10
    # to 13. An adverse attachment difference cannot feed a vortex of
    # the opposite sign.
    gain, arm = _vortex(age, model, xp)
    feeding = (x > static) & (side * (alpha - zero) > 0)
    gain = xp.where(feeding, side * gain, xp.zeros_like(gain))
    normal = gain * (x - static)
    d_normal = gain * (dx - d_static)
    drag = normal * xp.sin(alpha)
    lift = lift + normal * xp.cos(alpha)
    slope = slope + d_normal * xp.cos(alpha) - drag
    return lift, slope, x, delayed, drag, arm * normal, arm * d_normal, lag, target, age


def _dense(xp):
    """Return the module of the dense solves of *xp*: numpy, or PyTorch with one GPU call at a time."""
    if xp is np:
        return np.linalg
    from ventorum.gpu import linalg

    return linalg


def _match(data, base, response, previous, model, ds, rate, xp):
    """Match circulation lift and, with two modes, the 2D pitch couple.

    The affine response maps strip turns [rad] to Cl [-]. Derivatives
    include the dependence of the new separation state on the trial
    angle. The accepted state is immutable during the line search.
    """
    n = len(base)
    two = response.shape[1] == 2 * n
    a = data["a_sec"]
    zero, cm_cl, turn = data["section_moment"].T
    identity = xp.diag(xp.ones_like(a))
    incidence = identity
    if two:
        incidence = xp.hstack((identity, xp.diag(data["mode2_shift"])))
        moment_response = cm_cl[:, None] * response
        moment_response[:, n:] += xp.diag(turn)
    d_alpha = response / a[:, None] + incidence

    def evaluate(delta):
        cl = base + response @ delta
        alpha = data["alpha0"] + cl / a + incidence @ delta
        polar, m, cd, cm, dcm, stalled, outside = read_strips(data, alpha, xp)
        extra = ()
        if isinstance(model, ShengGalbraithCoton):
            lift, slope, x, delayed, drag, vortex_cm, derivative, lag, target, age = _sheng_target(
                data, alpha, polar, m, previous, model, ds, rate, xp,
            )
            extra = (alpha, lag, target, age)
            cd, cm, dcm = cd + drag, cm + vortex_cm, dcm + derivative
        else:
            lift, slope, x, delayed = _dynamic_target(data, alpha, polar, m, previous, model, ds, rate, xp)
            vortex_cm = xp.zeros_like(cm)
        residual = cl - (lift - data["cl_offset"])
        jac = response - slope[:, None] * d_alpha
        couple = cm + data["cm_offset"] - (zero + cm_cl * cl)
        if two:
            residual = xp.hstack((residual, turn * delta[n:] - couple))
            jac = xp.vstack((jac, moment_response - dcm[:, None] * d_alpha))
            couple = xp.zeros_like(cm)
        else:
            couple = xp.where(data["has_cm"], couple, vortex_cm)
        return residual, jac, (alpha, x, delayed, cd, couple, stalled, outside, lift - polar, extra)

    def newton(delta):
        residual, jac, result = evaluate(delta)
        forward_only = False
        for _ in range(_NEWTON_ITERATIONS):
            if float(xp.abs(residual).max()) < 1e-12:
                break
            try:
                step = _dense(xp).solve(jac, -residual)
            except xp.linalg.LinAlgError:
                break
            cost = residual @ residual
            weight = 1.0
            while weight >= 1 / (1 << _MAX_HALVINGS):
                trial = delta + weight * step
                limited = forward_only
                if two:
                    turn_size = xp.abs(trial[:n]) + 0.5 * xp.abs(trial[n:])
                    limited = limited or bool((turn_size > math.pi).any())
                    if limited:
                        scale = xp.clip(turn_size / (0.5 * math.pi), 1.0, None)
                        trial = trial / xp.hstack((scale, scale))
                r, j, values = evaluate(trial)
                if bool(r @ r <= (1 - 1e-4 * weight) * cost):
                    delta, residual, jac, result = trial, r, j, values
                    forward_only = limited
                    break
                weight *= 0.5
            else:
                break
        return delta, result, xp.abs(residual)

    start = xp.zeros_like(incidence[0]) if previous is None else previous[0]
    if len(start) != response.shape[1]:
        start = xp.hstack((start[:n], xp.zeros_like(base))) if two else start[:n]
    delta, result, residual = newton(start)
    if float(residual.max()) >= 1e-12:
        # A line search can stop at a nonzero local minimum on one side
        # of a sharp polar peak. Reflect the affected trial angles across
        # the nearest knot. Use the local sensitivity for the restart only.
        alpha = result[0]
        knots = data["starts"]
        index = xp.abs(knots - alpha[:, None]).argmin(1)
        shift = knots[data["rows"], index] - alpha
        active = (residual[:n] >= 0.5 * residual.max()) & xp.isfinite(data["lo"])
        sensitivity = xp.diag(d_alpha[:, :n])
        active = active & (xp.abs(sensitivity) > 1e-12)
        seed = delta.copy() if xp is np else delta.clone()
        seed[:n] += 2 * xp.where(active, shift, xp.zeros_like(shift)) / xp.where(active, sensitivity, xp.ones_like(shift))
        other, values, errors = newton(seed)
        if float(errors.max()) < float(residual.max()):
            delta, result, residual = other, values, errors
    return delta, result, residual.max()


#: Margin [rad] by which alpha_ss can exceed the static lift peak of the
#: supplied polar before a warning. The value is 1 deg.
ONSET_PEAK_MARGIN = math.radians(1.0)


def _late_onset_note(data, model):
    """Return a note if alpha_ss is above the polar lift peak of a strip, else None.

    The cubic segments are monotone between the knots, so each interior
    extremum of the static lift is at a knot. Measure the peak angles
    [rad] from the polar zero-lift angle, on each side of zero lift.
    """
    starts = data["starts"]
    valid = np.isfinite(starts)
    lift = data["coeff"][:, :, 3, 0]
    rows = np.arange(len(starts))
    high = starts[rows, np.where(valid, lift, -np.inf).argmax(1)] - data["polar_zero"]
    low = data["polar_zero"] - starts[rows, np.where(valid, lift, np.inf).argmin(1)]
    late = (data["has_max"] & (model.alpha_ss > high + ONSET_PEAK_MARGIN)) | (
        data["has_min"] & (model.alpha_ss > low + ONSET_PEAK_MARGIN))
    if not late.any():
        return None
    peak = np.degrees(np.where(data["has_max"], high, np.inf).min())
    return (f"alpha_ss is {math.degrees(model.alpha_ss):.4g} deg, more than 1 deg above the static lift peak "
            f"of {int(late.sum())} strips (lowest positive peak {peak:.4g} deg from zero lift). "
            "The vortex onset can be late. Set alpha_ss from the section polar.")


class _StripCoupling:
    """Cache the strip response and the V1 reads for one time march."""

    def __init__(self, march, aircraft, polars, model):
        self.model = model
        self.resolver = _StripPolars(polars, aircraft)
        entries = polars.values() if isinstance(polars, dict) else [polars]
        self.use_speed = any(not isinstance(p, (LinearAirfoil, TabulatedAirfoil)) for p in entries)
        self.key = None
        self.keys = ()
        self.cpu = {}
        self.diagnostics = np.zeros((march.n_steps + 1, 6 if isinstance(model, ShengGalbraithCoton) else 5))
        self.notes = []
        self.mach = 0.0
        lattice = march.lattice
        panels = np.arange(lattice.n_panels)
        cp = _clean_section_points(lattice)[2]
        self.shape = _chord_position(lattice, panels, cp, at_control=True) - 0.5

    def _data(self, march, velocity, body, rotation, reference, store, upload):
        """Update the section reads only when the polar inputs change. *body* is the strip onset in lattice axes [m/s]."""
        lattice = march.lattice
        ground = march.ground
        if ground is not None:
            normal = ground.normal if rotation is None else ground.normal @ rotation
            offset = ground.offset - ground.normal @ reference + normal @ march.rp
            ground = GroundPlane(normal, offset)
        dd = march.prev_dd
        if dd is None and march.ctrl_rig is not None:
            dd = march.ctrl_rig.dd_edges[0]
        direction = body / np.maximum(np.linalg.norm(body, axis=1), 1e-12)[:, None]
        key = (
            None if dd is None else dd[:, 2].tobytes(),
            None if ground is None else (ground.normal.tobytes(), ground.offset),
            velocity.tobytes() if self.use_speed else None,
            # The ground line of a polar of one height follows the onset.
            direction.tobytes() if np.any(np.isfinite(self.resolver.last_polar_height)) else None,
        )
        if self.key != key or "polar_data" not in store:
            if dd is not None:
                field = lattice.geom_cache["flap_field"]
                moved = dict(field, strip_angle=field["strip_angle"] + dd[:, 2])
                # A lattice that is built without a deflection has no separate normals of the clean section.
                clean = lattice.normal_bc if lattice.normal_bc_clean is None else lattice.normal_bc_clean
                lattice = replace(lattice, normal_bc=march.normal_bc_b, normal_bc_clean=clean,
                                  geom_cache=dict(lattice.geom_cache, flap_field=moved))
            data = resolve_strips(
                self.resolver, lattice, march.condition, ground, velocity, direction=direction,
                references=march.viscous_airfoils if march.step == 0 else None,
            )
            if march.step == 0:
                march.viscous_height = data["uses_height"]
            self.has_cm = bool(data["has_cm"].all())
            notes = [self.resolver.fallback_note(lattice, np.arange(lattice.n_strips)), self.resolver.steep_note()]
            if not any(note.startswith(_POLAR_HEIGHT_NOTE) for note in self.notes):
                # The note names the heights of the strips, which change at each step of a motion. Keep the first one.
                notes.append(self.resolver.height_note())
            if np.any(np.isfinite(self.resolver.last_image_height) & ~data["use_circ"]):
                notes.append(_GROUND_LIFT_NOTE)
            if isinstance(self.model, ShengGalbraithCoton):
                notes.append(_late_onset_note(data, self.model))
            for note in notes:
                if note and note not in self.notes:
                    self.notes.append(note)
            self.keys = tuple(data)
            store["polar_data"] = tuple(upload(array) for array in data.values())
            self.key = key
        return dict(zip(self.keys, store["polar_data"], strict=True))

    def _response(self, march, lu, store, upload, xp):
        """Factor each onset turn into chord and normal components.

        Reuse both basis responses when only the onset velocity changes.
        The LU object changes with the controls or the ground images.
        """
        self.plan = _strip_step(
            march.step, self.model, march.n_chord, self.has_cm,
            same_lu=store.get("strip_lu") is lu[0], previous_two=store.get("two_modes"),
        )
        if self.plan.rebuild:
            lattice = march.lattice
            strips = lattice.panel_strip
            normal = march.normal_bc_b
            columns = np.eye(lattice.n_strips)[strips]
            rhs = []
            for vec in (lattice.normal, lattice.chord_dir):
                block = np.sum(normal * vec[strips], axis=1)[:, None] * columns
                if self.plan.two:
                    block = np.hstack((block, self.shape[:, None] * block))
                rhs.append(block)
            basis = upload(np.hstack(rhs))
            change = sl.lu_solve(lu, basis) if xp is np else _dense(xp).lu_solve(*lu, basis)
            store["strip_basis"] = change
            store["strip_lu"] = lu[0]
            store["two_modes"] = self.plan.two
        return store["strip_basis"]

    def correct(self, march, gamma, lu, onset, speed, rotation, reference, kinematic, *, steady=False):
        """Return corrected bound strengths [m^2/s] before the load and wake updates."""
        if march._gpu_state is None:
            xp, store, upload = np, self.cpu, np.asarray
        else:
            import torch

            xp, store = torch, march._gpu_state.tensors

            def upload(array):
                return torch.as_tensor(array, device=gamma.device)

        body = onset if rotation is None else onset @ rotation
        data = self._data(march, speed, body, rotation, reference, store, upload)
        basis = self._response(march, lu, store, upload, xp)
        n = march.n_strips
        size = basis.shape[1] // 2
        chordwise = np.sum(body * march.lattice.chord_dir, axis=1)
        normal = np.sum(body * march.lattice.normal, axis=1)
        components = upload(np.tile(np.stack((chordwise, normal)), (1, size // n)))
        change = basis[:, :size] * components[0] - basis[:, size:] * components[1]
        length = march.lattice.chord
        speed = np.maximum(speed, 1e-12)
        scale = upload(2 / (speed * length))
        ds = upload(2 * speed * march.dt / length)
        te = slice(march.n_chord - 1, None, march.n_chord)
        previous = None if self.plan.initial else store.get("viscous")
        current = upload(kinematic)
        rate = xp.zeros_like(current)
        if previous is not None:
            rate = current - previous[3]
            if march.step >= 2:
                rate = 1.5 * rate - 0.5 * (previous[3] - previous[4])
        delta, result, error = _match(
            data, scale * gamma[te], scale[:, None] * change[te], previous, self.model, ds, rate, xp,
        )
        alpha, x, delayed, cd, cm, stalled, outside, overshoot, extra = result
        if extra:
            _, lag, target, age = extra
            active = (age > 0) & (age < self.model.t_v + 0.5 * self.model.t_vl)
            side = _onset_side(data, delayed, self.model, xp)
            if previous is not None:
                side = xp.where(active, previous[-2], side)
            extra = (alpha, lag, target, side, age)
        store["viscous"] = (delta, x, delayed, current, current if previous is None else previous[3], *extra)
        if not steady:
            outside = outside | (delayed < data["lo"]) | (delayed > data["hi"])
            gaps = gap_flags(data, alpha, xp) | gap_flags(data, delayed, xp)
            summary = xp.stack((stalled.sum(), overshoot.max(), outside.sum(), gaps.sum(), error))
            if extra:
                summary = xp.hstack((summary, active.sum().reshape(1)))
            # The part of the one-mode couple at zero lift [-]: the march gives it the sweep factor.
            if self.plan.two:
                cm0 = xp.zeros_like(cm)
            else:
                cm0 = xp.where(data["has_cm"], data["cm_zero"] + data["cm_offset"] - data["section_moment"][:, 0],
                               xp.zeros_like(cm))
            # The existing section forces and the trust history use host arrays.
            output = xp.hstack((alpha, cd, cm, cm0, summary))
            if xp is not np:
                output = output.cpu().numpy()
            march.viscous_alpha[march.step] = output[:n]
            self.cd, self.cm, self.cm0 = output[n:2*n], output[2*n:3*n], output[3*n:4*n]
            self.diagnostics[march.step] = output[4*n:]
        return gamma + change @ delta

    def report(self, last, ground, gpu):
        """Summarise only the accepted history through the last valid step.

        The march sets ``mach``, the peak local onset Mach number [-] of
        that history, before the call.
        """
        mach = getattr(self, "mach", 0.0)
        stalled, peak, outside, gaps, error, *vortices = self.diagnostics[:last + 1].max(axis=0)
        notes = [*self.notes, f"At most {int(stalled)} stalled strips at one step."]
        if self.model is not None:
            if vortices:
                notes.append(f"Sheng-Galbraith-Coton peak dynamic overshoot in section Cl is {peak:.6g}. "
                             "The section constants are uncalibrated for this case.")
                notes.append(f"At most {int(vortices[0])} strips had a leading-edge vortex at one step.")
                if mach > MACH_LIMIT_INCOMPRESSIBLE:
                    notes.append(f"{LOCAL_MACH_NOTE} {mach:.3g} is above {MACH_LIMIT_INCOMPRESSIBLE}. "
                                 "The Sheng-Galbraith-Coton constants are for low Mach numbers only.")
            else:
                notes.append(f"Goman-Khrabrov peak dynamic overshoot in section Cl is {peak:.6g}. "
                             "The time constants are uncalibrated for this case.")
            if ground:
                notes.append("Ground effect uses free-air dynamic stall constants. Their ground dependence is unknown.")
        if outside:
            notes.append(f"At most {int(outside)} strips read outside the polar table. The lookup clamps to its limits.")
        if gaps:
            notes.append(f"At most {int(gaps)} strips read across a gap in the polar.")
        if error >= 1e-12:
            notes.append(f"{NOT_CONVERGED_NOTE} Peak residual is {error:.6g}.")
        if gpu:
            notes.append("The GPU solves the strip equations. The CPU resolves polar inputs and assembles "
                         "section loads because the V1 resolver and the quarter-chord loads use host arrays.")
        return notes
