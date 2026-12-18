"""Apply the first ground image to the line model of a slender body.

Use the steady Lagally force and moment for sources and doublets
(W. E. Cummins, as given by R. M. Fortson, 1974, pp. 29 to 35).
Use the dipole response of J. N. Newman (2018, equations 128 to 130).
"""

from __future__ import annotations

import numpy as np

from ventorum.aero.system import GroundPlane, freestream_direction
from ventorum.bodies import aerodynamics
from ventorum.bodies.geometry import SlenderBody, check_body_clearance
from ventorum.bodies.lattice import _line_elements
from ventorum.core.datatypes import FlightCondition


def _image_field(targets, directions, images, sources, doublets):
    """Return image velocity [m/s] and its derivative along each doublet [m^4/s].

    Differentiate the Katz and Plotkin (2001) line kernel with respect
    to the target [m]. Evaluate row chunks of targets to bound the
    temporary storage. Calculate the derivative one target at a time.
    """
    # C-ordered target rows give the same sum order for every input layout.
    targets = np.ascontiguousarray(targets)
    velocity = np.empty_like(targets)
    gradient = np.empty_like(targets)
    # Read the chunk size at call time, so that a change of the value in
    # the aerodynamics module also applies here.
    step = max(1, min(len(targets), aerodynamics._PAIR_CHUNK // max(1, len(images))))
    for start in range(0, len(targets), step):
        stop = min(len(targets), start + step)
        r = targets[start:stop, None, :] - images[None, :, :]
        d2 = np.einsum("cnk,cnk->cn", r, r)
        factor = 1 / (4 * np.pi * d2 * np.sqrt(d2))
        projection = np.einsum("nk,cnk->cn", doublets, r) / d2
        radial = sources[None, :] - 3 * projection
        field = (radial[:, :, None] * r + doublets[None, :, :]) * factor[:, :, None]
        velocity[start:stop] = field.sum(axis=1)
        # Product rule for (s - 3 m.r / D^2) r / D^3 + m / D^3.
        # Keep the per-target dot products: the BLAS order of a dot is
        # part of the bit-identical result and no batched reduction
        # reproduces it.
        for i in range(stop - start):
            p = directions[start + i]
            r_i, d2_i, factor_i, projection_i = r[i], d2[i], factor[i], projection[i]
            field_i = field[i]
            shift = r_i @ p
            change = -3 * (doublets @ p - 2 * projection_i * shift) / d2_i
            gradient[start + i] = np.sum(factor_i * radial[i]) * p
            gradient[start + i] += (factor_i * change) @ r_i - (3 * shift / d2_i) @ field_i
    return velocity, gradient


def image_loads(
    body: SlenderBody, condition: FlightCondition, ref_point: np.ndarray, ground: GroundPlane,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the image force [N] and moment [N m] about ref_point [m].

    Apply Lagally's theorem to the incident image field. In the sign
    convention of line_velocity the doublet is a source followed by
    a sink. Its moment is minus the moment in Fortson (1974, p. 35).
    The image also changes the body dipole in the uniform stream.
    Retain terms through the first reflection only.
    """
    check_body_clearance(body, ground)
    origin, axes = body._frame()
    local, sources, dipoles, response = _line_elements(body, condition, ref_point, ground=ground)
    points = origin + local @ axes.T
    dipoles = dipoles @ axes.T
    stop = None if body.separation_x is None else np.searchsorted(local[:, 0], body.separation_x)
    targets, p = points[:stop], dipoles[:stop]
    velocity, derivative = _image_field(targets, p, ground.reflect_points(points), sources,
                                        ground.reflect_directions(dipoles))
    force = condition.rho * (derivative - sources[:stop, None] * velocity)
    stream = condition.V_inf * freestream_direction(condition.alpha, condition.beta)
    change = (response[:stop] * (velocity @ axes)) @ axes.T
    moment = np.cross(targets - ref_point, force)
    moment += condition.rho * (np.cross(p, velocity) + np.cross(change, stream))
    return force.sum(axis=0), moment.sum(axis=0)
