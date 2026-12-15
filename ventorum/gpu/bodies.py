"""Free-air body terms for the GPU lattice solvers and their discrete adjoint.

Use M. M. Munk (NACA Report 184) and H. Multhopp (NACA TM 1036) for
the cross-flow momentum. Use J. Katz and A. Plotkin (2001) for the line
field and J. N. Newman (Marine Hydrodynamics, chapter 4) for the dipole
area. See the theory chapter on bodies. The host selects the intervals
and exposed points. The tensor operations retain the derivatives of the
flow and of each moving target.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ventorum.bodies.aerodynamics import lamb_factor
from ventorum.bodies.lattice import _quadrature
from ventorum.gpu.kernels_torch import BLOCK_BYTES, PAIR_BYTES, pair_budget


def _added_area(body, x):
    """Return the transverse added mass per unit density and length [m^2] at x [m]."""
    if body.profile == "spheroid":
        return body.area(x)[..., None]
    h = np.interp(x, body.x, body.height)
    w = np.interp(x, body.x, body.width)
    return (np.pi / 4) * np.stack((h * h, w * w), axis=-1)


def _exterior(body, local, centres):
    """Select targets outside the elliptic sections in local coordinates [m]."""
    x, y, z = local.T
    dz = z - np.interp(x, body.x, centres)
    outside = (x < body.x[0]) | (x > body.x[-1])
    if body.profile == "spheroid":
        return outside | (np.pi * (y*y + dz*dz) > body.area(np.clip(x, body.x[0], body.x[-1])))
    a = np.interp(x, body.x, body.width) / 2
    b = np.interp(x, body.x, body.height) / 2
    return outside | ((b*y)**2 + (a*dz)**2 > (a*b)**2) | (np.abs(y) > a) | (np.abs(dz) > b)


def _line_velocity(targets, points, sources, doublets):
    """Sum the line field [m/s] at exterior points [m] for each case.

    The weighted sources [m^3/s] and doublets [m^4/s] act in body
    coordinates. Limit the number of simultaneous target-source pairs.
    """
    count = len(sources) * len(points)
    budget = pair_budget(points.device) if points.is_cuda else BLOCK_BYTES // PAIR_BYTES
    rows = max(1, budget // count)
    parts = []
    for block in targets.split(rows):
        delta = block[:, None, :] - points
        r2 = delta.square().sum(-1)
        dipole = doublets[:, None, :, :]
        radial = sources[:, None, :] - 3 * (dipole * delta).sum(-1) / r2
        vel = (radial[..., None] * delta + dipole) / (r2 * torch.sqrt(r2))[..., None]
        parts.append(vel.sum(-2))
    return torch.cat(parts, dim=1) / (4 * math.pi)


class BodyFlow:
    """Evaluate a batch with fixed bodies and a fixed set of exposed strips.

    Parameters
    ----------
    model : _BodyModel
        The body snapshot of the production lattice.
    direction : torch.Tensor
        Unit stream directions in geometry axes, shape (cases, 3).
    speed : torch.Tensor
        Free-stream speeds [m/s], shape (cases,).
    omega : torch.Tensor
        Angular velocities in geometry axes [rad/s], shape (cases, 3).
    ref : torch.Tensor
        Moment reference point in geometry axes [m].
    """

    def __init__(self, model, direction, speed, omega, ref):
        self.model = model
        self.speed = speed
        self.omega = omega
        self.ref = ref
        self.frames = []
        for body in model.bodies:
            origin, axes = body._frame()
            frame = speed.new_tensor(axes)
            u = direction @ frame
            angles = torch.stack((torch.asin(u[:, 1].clamp(-1, 1)), torch.atan2(u[:, 2], u[:, 0])), dim=1)
            centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
            self.frames.append((body, origin, axes, frame, angles, centres))

    def _rotation(self, arms, frame):
        """Return the local transverse velocity [m/s] at the moment arms [m]."""
        return -torch.linalg.cross(self.omega[:, None, :], arms[None, :, :]) @ frame[:, 1:]

    def loads(self, rho):
        """Return force [N] and moment [N m] per case and body at density rho [kg/m^3]."""
        forces, moments = [], []
        tensor = self.speed.new_tensor
        for body, origin, axes, frame, angles, centres in self.frames:
            x = body.x
            if body.separation_x is not None:
                x = np.append(x[x < body.separation_x], body.separation_x)
            z = np.interp(x, body.x, centres)
            offsets = np.outer(x, axes[:, 0]) + np.outer(z, axes[:, 2])
            arms = (tensor(origin) - self.ref) + tensor(offsets)
            onset = angles[:, None, :] + self._rotation(arms, frame) / self.speed[:, None, None]
            flow = torch.stack((onset[:, :-1], (onset[:, :-1] + onset[:, 1:]) / 2, onset[:, 1:]), dim=2)
            slope = np.diff(z) / np.diff(x)
            flow = flow - tensor(np.stack((np.zeros_like(slope), slope), axis=-1))[:, None, :]
            stations = np.stack((x[:-1], (x[:-1] + x[1:]) / 2, x[1:]), axis=-1)
            scale = (rho * self.speed.square())[:, None, None, None]
            momentum = (scale * tensor(_added_area(body, stations)) * flow) @ frame[:, 1:].T
            # Integrate r cross dP by parts. The interval mean is exact
            # for cubic momentum, including a change in centre slope.
            nose, base = momentum[:, 0, 0], momentum[:, -1, -1]
            mean = (momentum[:, :, 0] + 4 * momentum[:, :, 1] + momentum[:, :, 2]) / 6
            dr = tensor(np.outer(np.diff(x), axes[:, 0]) + np.outer(np.diff(z), axes[:, 2]))
            moment = (torch.linalg.cross(arms[-1].expand_as(base), base)
                      - torch.linalg.cross(arms[0].expand_as(nose), nose)
                      - torch.linalg.cross(dr.expand_as(mean), mean).sum(1))
            factor = lamb_factor(body.fineness()) if body.profile == "spheroid" else 1.
            forces.append(factor * (base - nose))
            moments.append(factor * moment)
        return torch.stack(forces, dim=1), torch.stack(moments, dim=1)

    def wash(self, targets, strips=slice(None)):
        """Return the geometry-axis sidewash and upwash [m/s] at targets [m].

        Use the production quadrature. Only the discrete interval selection
        and exterior test use detached coordinates in the adjoint.
        """
        tensor = self.speed.new_tensor
        velocity = self.speed.new_zeros((len(self.speed), len(targets), 3))
        selected = np.flatnonzero(self.model.tail[strips])
        if not len(selected):
            return velocity
        moving = isinstance(targets, torch.Tensor)
        coords = targets.detach().cpu().numpy() if moving else targets
        for body, origin, axes, frame, angles, centres in self.frames:
            local = (coords[selected] - origin) @ axes
            exterior = _exterior(body, local, centres)
            if not exterior.any():
                continue
            indices = torch.as_tensor(selected[exterior], device=self.speed.device)
            local = local[exterior]
            x, weight, slope = _quadrature(body, local, centres)
            points = tensor(np.column_stack((x, np.zeros_like(x), np.interp(x, body.x, centres))))
            arms = (tensor(origin) - self.ref) + points @ frame.T
            cross = self.speed[:, None, None] * (angles[:, None, :] - tensor(
                np.column_stack((np.zeros_like(x), slope)))) + self._rotation(arms, frame)
            sources = self.speed[:, None] * tensor(body.area_slope(x) * weight)
            area = body.area(x)[:, None] + _added_area(body, x)
            yz = cross * tensor(area * weight[:, None])
            doublets = torch.cat((torch.zeros_like(yz[..., :1]), yz), dim=-1)
            points_local = (targets[indices] - tensor(origin)) @ frame if moving else tensor(local)
            induced = _line_velocity(points_local, points, sources, doublets)
            transverse = induced @ frame[1:].T
            wash = torch.cat((torch.zeros_like(transverse[..., :1]), transverse), dim=-1)
            velocity = velocity.index_copy(1, indices, velocity[:, indices] + wash)
        return velocity
