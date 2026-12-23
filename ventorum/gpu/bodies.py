"""Body terms for the GPU lattice solvers and their discrete adjoint.

Use M. M. Munk (NACA Report 184) and H. Multhopp (NACA TM 1036) for
the cross-flow momentum. Use J. Katz and A. Plotkin (2001) for the line
field and J. N. Newman (Marine Hydrodynamics, chapter 4) for the dipole
area. For the ground image use the steady Lagally force and moment
(W. E. Cummins, as given by R. M. Fortson, 1974) and the dipole response
of Newman (2018, equations 128 to 130). See the theory chapter on bodies.
The host selects the intervals and exposed points. The tensor operations
retain the derivatives of the flow and of each moving target.

The load of a body in the field of the lifting surfaces is a product of
the circulation and of coefficients from the host (see
:mod:`ventorum.bodies.induced`). Only the adjoint evaluates the image part
of these coefficients here, because the ground plane is then an input.
"""

from __future__ import annotations

import math
import threading

import numpy as np
import torch

from ventorum.aero.system import GroundPlane
from ventorum.bodies.aerodynamics import _couple_factors, _middle
from ventorum.bodies.induced import OuterVortices, pitch_plane, straight_closure
from ventorum.bodies.lattice import _quadrature
from ventorum.gpu.kernels_torch import BLOCK_BYTES, PAIR_BYTES, pair_budget

# Tenuon line-singularity calls since the last reset, per thread: a solve runs
# its body kernels in its own thread, so the marks of GPU solves in parallel
# threads do not mix.
_run_state = threading.local()


def _note_tenuon_line_run() -> None:
    """Record that one CUDA line-singularity call of this thread ran on the Tenuon operator."""
    _run_state.count = int(getattr(_run_state, "count", 0)) + 1


def consume_tenuon_line_run() -> bool:
    """Return True when a Tenuon line-singularity call ran in this thread since the reset, and reset the mark."""
    used = int(getattr(_run_state, "count", 0)) > 0
    _run_state.count = 0
    return used


def reset_tenuon_line_run() -> None:
    """Forget the Tenuon line-singularity marks of earlier GPU solves in this thread."""
    _run_state.count = 0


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


def _tenuon_line_ready(targets, points, sources, doublets) -> bool:
    """Return True when the CUDA Tenuon line-singularity operator serves these tensors.

    The path needs CUDA float64 tensors and a manual Tenuon selection of the
    GPU kernel backend. A tuned Tenuon choice does not switch the body path.
    """
    if points.shape[0] == 0 or targets.shape[-2] == 0 or len(sources) == 0:
        return False
    for tensor in (targets, points, sources, doublets):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            return False
        if tensor.dtype != torch.float64:
            return False
    from ventorum.gpu import tenuon_support

    return tenuon_support.tenuon_manual_selected()


def _line_velocity(targets, points, sources, doublets):
    """Sum the line field [m/s] at exterior points [m] for each case.

    The weighted sources [m^3/s] and doublets [m^4/s] act in body
    coordinates. *targets* is (m, 3), shared by the cases, or (cases, m, 3),
    one set per case (the ground image). Limit the number of simultaneous
    target-source pairs. With CUDA float64 tensors and a manual Tenuon
    selection of the GPU kernel backend, one Tenuon call per case runs the
    operator in float64.
    """
    if _tenuon_line_ready(targets, points, sources, doublets):
        from tenuon import ops

        batched = targets.dim() == 3
        stream = torch.cuda.current_stream(points.device)
        points_c = points.contiguous()
        parts = []
        for k in range(len(sources)):
            tg = targets[k] if batched else targets
            parts.append(ops.laplace_line_singularity_eval(
                tg.contiguous(), points_c, sources[k].contiguous(), doublets[k].contiguous(), stream=stream))
        _note_tenuon_line_run()
        return torch.stack(parts, dim=0)
    cases = len(sources)
    batched = targets.dim() == 3
    count = cases * len(points) * (targets.shape[1] if batched else 1)
    budget = pair_budget(points.device) if points.is_cuda else BLOCK_BYTES // PAIR_BYTES
    rows = max(1, budget // count)
    parts = []
    for block in targets.split(rows, dim=1 if batched else 0):
        if batched:
            delta = block[:, :, None, :] - points[None, None, :, :]
            r2 = delta.square().sum(-1)
            dipole = doublets[:, None, :, :]
            radial = sources[:, None, :] - 3 * (dipole * delta).sum(-1) / r2
            vel = (radial[..., None] * delta + dipole) / (r2 * torch.sqrt(r2))[..., None]
        else:
            delta = block[:, None, :] - points
            r2 = delta.square().sum(-1)
            dipole = doublets[:, None, :, :]
            radial = sources[:, None] - 3 * (dipole * delta).sum(-1) / r2
            vel = (radial[..., None] * delta + dipole) / (r2 * torch.sqrt(r2))[..., None]
        parts.append(vel.sum(-2))
    return torch.cat(parts, dim=1) / (4 * math.pi)


def _image_field(targets, directions, images, sources, doublets):
    """Return image velocity [m/s] and its derivative along each doublet [m^4/s].

    Differentiate the Katz and Plotkin (2001) line kernel with respect to
    the target [m]. *targets* and *directions* are (m, 3), the image points
    [m] are (n, 3), the image sources [m^3/s] are (n,) and the reflected
    doublets [m^4/s] are (n, 3). Limit the number of simultaneous
    target-image pairs, as :func:`_line_velocity` does; the results do not
    depend on the chunk size.
    """
    budget = pair_budget(targets.device) if targets.is_cuda else BLOCK_BYTES // PAIR_BYTES
    rows = max(1, budget // max(len(images), 1))
    velocities, gradients = [], []
    for block, dirs in zip(targets.split(rows, dim=0), directions.split(rows, dim=0), strict=True):
        r = block[:, None, :] - images[None, :, :]
        d2 = (r * r).sum(-1)
        factor = 1 / (4 * math.pi * d2 * torch.sqrt(d2))
        projection = (r * doublets[None]).sum(-1) / d2
        radial = sources[None] - 3 * projection
        field = (radial[..., None] * r + doublets[None]) * factor[..., None]
        velocities.append(field.sum(-2))
        shift = (r * dirs[:, None, :]).sum(-1)
        change = -3 * ((dirs[:, None, :] * doublets[None]).sum(-1) - 2 * projection * shift) / d2
        gradient = (factor * radial).sum(-1)[:, None] * dirs
        gradient = gradient + ((factor * change)[..., None] * r).sum(-2)
        gradients.append(gradient - ((3 * shift / d2)[..., None] * field).sum(-2))
    return torch.cat(velocities, dim=0), torch.cat(gradients, dim=0)


def _segment_sums(points, up, weights, start, end):
    """Return the weighted sums over the stations of the wash of unit segments, shape (n, 2).

    The Biot-Savart law of :func:`ventorum.bodies.induced._wash_sums`, with
    the derivatives of the stations [m] and of the direction *up* [-].
    """
    line = (end - start)[:, None]
    first = points[None] - start[:, None]
    second = first - line
    cross = torch.linalg.cross(line.expand_as(first), first)
    n1, n2 = torch.linalg.vector_norm(first, dim=-1), torch.linalg.vector_norm(second, dim=-1)
    both, dot = n1 * n2, (first * second).sum(-1)
    ahead = dot > 0
    top = (n1 + n2) * torch.where(ahead, torch.ones_like(dot), both - dot)
    low = both * torch.where(ahead, both + dot, cross.square().sum(-1))
    return ((cross @ up) * top / low) @ weights / (4 * math.pi)


def _ray_sums(points, up, weights, start, direction):
    """Return the weighted sums over the stations of the wash of unit rays along *direction*, shape (n, 2)."""
    arm = points[None] - start[:, None]
    cross = torch.linalg.cross(direction.expand_as(arm), arm)
    norm, along = torch.linalg.vector_norm(arm, dim=-1), arm @ direction
    ahead = along > 0
    top = torch.where(ahead, norm + along, torch.ones_like(along))
    low = norm * torch.where(ahead, cross.square().sum(-1), norm - along)
    return ((cross @ up) * top / low) @ weights / (4 * math.pi)


def _image_rows(outer: OuterVortices, normal, offset):
    """Return the image coefficients of the force [m] and of the moment [m^2], shape (n,) each.

    The equations of :func:`ventorum.bodies.induced.image_rows`, with the
    derivatives of the ground plane. *normal* [-] and *offset* [m] are
    tensors in geometry axes.
    """
    tensor = normal.new_tensor

    def fixed(values):
        # Copy the array: the arrays of a cached lattice are read-only.
        return torch.as_tensor(np.array(values), device=normal.device)

    origin, axes = outer.body._frame()
    offset = offset - tensor(origin) @ normal
    normal = normal @ tensor(axes)
    stations, weights, up = tensor(outer.points), tensor(outer.weights), tensor(outer.up)
    points = stations - 2 * (stations @ normal - offset)[:, None] * normal
    up = up - 2 * (up @ normal) * normal
    wake = tensor([1., 0., 0.]) - normal[0] * normal
    wake = wake / torch.linalg.vector_norm(wake)
    sums = _segment_sums(points, up, weights, tensor(outer.start), tensor(outer.end))
    rays = _ray_sums(points, up, weights, tensor(outer.wake), wake).reshape(2, -1, 2)
    n, parts = len(outer.whole), len(outer.gain)
    legs = sums[parts:parts + 2 * n].index_add(0, fixed(outer.bent), sums[parts + 2 * n:]).reshape(2, n, 2)
    if outer.chain is not None:
        from ventorum.sensitivity.reference import _chain_suffix

        legs = legs + _chain_suffix(legs, fixed(outer.chain))
    strip, on_left, on_right, whole = (fixed(value) for value in (outer.strip, outer.left, outer.right, outer.whole))
    left, right = legs[0] - rays[0, strip], legs[1] + rays[1, strip]
    kept = whole.index_fill(0, on_left, True)
    closure = _segment_sums(points, up, weights, *(tensor(end) for end in straight_closure(outer)))
    main = sums[:n] + kept[:, None] * left + whole[:, None] * right
    main = main.index_add(0, on_left, closure[:len(on_left)])
    total = torch.cat((main, sums[n:parts] + right[on_right] + closure[len(on_left):]))
    force, moment = -total[:, 0], total[:, 1]
    couple = tensor(outer.gain) * (moment + tensor(outer.station) * force)
    couple = couple[:n].index_add(0, on_right, couple[n:])
    force = tensor(outer.exposed * outer.gain) * force
    force = force[:n].index_add(0, on_right, force[n:])
    return torch.where(fixed(outer.pushes), force, 0.), torch.where(fixed(outer.clears), moment[:n], couple)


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
    normal : torch.Tensor or None, optional
        Ground normal in geometry axes, shape (cases, 3) or (1, 3).
        None uses ``model.ground`` (the CPU case plane), else free air.
    offset : torch.Tensor or None, optional
        Ground plane offset [m], shape (cases,) or (1,).
    planes : sequence of GroundPlane or None, optional
        The planes of the cases on the host. With them, the coefficients of
        :meth:`induced_loads` come from the host. Without them, they come
        from the tensors, with the derivatives of the plane.
    """

    def __init__(self, model, direction, speed, omega, ref, normal=None, offset=None, planes=None):
        self.model = model
        self.direction = direction
        self.speed = speed
        self.omega = omega
        self.ref = ref
        cases = len(speed)
        if normal is None and model.ground is not None:
            normal = speed.new_tensor(np.asarray(model.ground.normal, dtype=float))[None]
            offset = speed.new_tensor(float(model.ground.offset))[None]
        if normal is not None:
            if offset is None:
                raise ValueError("BodyFlow needs the ground plane offset [m] with the normal; pass offset.")
            normal = torch.as_tensor(normal).reshape(-1, 3).to(dtype=speed.dtype, device=speed.device)
            offset = torch.as_tensor(offset).reshape(-1).to(dtype=speed.dtype, device=speed.device)
            if normal.shape[0] == 1 and cases > 1:
                normal, offset = normal.expand(cases, 3), offset.expand(cases)
        self.normal = normal
        self.offset = offset
        self.planes = planes
        self.frames = []
        for body in model.bodies:
            origin, axes = body._frame()
            frame = speed.new_tensor(axes)
            u = direction @ frame
            angles = torch.stack((torch.asin(u[:, 1].clamp(-1, 1)), torch.atan2(u[:, 2], u[:, 0])), dim=1)
            centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
            self.frames.append((body, origin, axes, frame, angles, centres))

    def _host_plane(self, body) -> GroundPlane | None:
        """Return the plane of the case nearest the body, for the host quadrature."""
        if self.normal is None:
            return None
        normal = self.normal.detach().cpu().numpy()
        offset = self.offset.detach().cpu().numpy()
        heights = normal @ body.centers().T - offset[:, None]
        k = int(np.argmin(heights.min(axis=1)))
        return GroundPlane(normal=normal[k], offset=float(offset[k]))

    def _rotation(self, arms, frame):
        """Return the local transverse velocity [m/s] at the moment arms [m]."""
        return -torch.linalg.cross(self.omega[:, None, :], arms[None, :, :]) @ frame[:, 1:]

    def _mirror(self, points):
        """Return the ground images [m] of geometry points [m], shape (cases, m, 3)."""
        weight = (points @ self.normal.T).T - self.offset[:, None]
        return points[None] - 2 * weight[..., None] * self.normal[:, None, :]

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
            centre = axes @ _middle(body)
            onset = angles[:, None, :] + self._rotation(arms, frame) / self.speed[:, None, None]
            flow = torch.stack((onset[:, :-1], (onset[:, :-1] + onset[:, 1:]) / 2, onset[:, 1:]), dim=2)
            slope = np.diff(z) / np.diff(x)
            flow = flow - tensor(np.stack((np.zeros_like(slope), slope), axis=-1))[:, None, :]
            stations = np.stack((x[:-1], (x[:-1] + x[1:]) / 2, x[1:]), axis=-1)
            scale = (rho * self.speed.square())[:, None, None, None]
            momentum = (scale * tensor(_added_area(body, stations)) * flow) @ frame[:, 1:].T
            # Integrate r cross dP by parts. The interval mean is exact
            # for cubic momentum, including a change in centre slope. There
            # is no momentum ahead of the nose, as in isolated_loads.
            force = momentum[:, -1, -1]
            mean = (momentum[:, :, 0] + 4 * momentum[:, :, 1] + momentum[:, :, 2]) / 6
            dr = tensor(np.outer(np.diff(x), axes[:, 0]) + np.outer(np.diff(z), axes[:, 2]))
            # The finite length changes the couple about the middle of the
            # body and not the force, as in isolated_loads.
            couple = (torch.linalg.cross(tensor(offsets[-1] - centre).expand_as(force), force)
                      - torch.linalg.cross(dr.expand_as(mean), mean).sum(1))
            lateral, vertical = _couple_factors(body)
            couple = lateral * couple + (vertical - lateral) * (couple @ frame[:, 1])[:, None] * frame[:, 1]
            middle = tensor(origin + centre) - self.ref
            moment = couple + torch.linalg.cross(middle.expand_as(force), force)
            if self.normal is not None:
                image_force, image_moment = self._image_loads(body, origin, axes, frame, angles, centres, rho)
                force, moment = force + image_force, moment + image_moment
            forces.append(force)
            moments.append(moment)
        return torch.stack(forces, dim=1), torch.stack(moments, dim=1)

    @property
    def has_force(self) -> bool:
        """True if a body gets a force from the field of a surface: see ``OuterVortices.exposed``."""
        return any(outer.pushes.any() for outer in self.model.field.outer)

    def _rows(self) -> list:
        """Return per body the coefficients of the force [m] and of the moment [m^2], shape (cases or 1, n) each."""
        tensor, field = self.speed.new_tensor, self.model.field
        planes = [None] if self.normal is None else self.planes
        if planes is not None:
            cases = [field.rows(plane) for plane in planes]
            return [tuple(tensor(np.stack([getattr(rows[k], name) for rows in cases])) for name in ("force", "moment"))
                    for k in range(len(self.model.bodies))]
        rows = []
        for outer, direct in zip(field.outer, field.rows(None), strict=True):
            force, moment = zip(*(_image_rows(outer, n, d) for n, d in zip(self.normal, self.offset, strict=True)))
            rows.append((tensor(direct.force) + torch.stack(force), tensor(direct.moment) + torch.stack(moment)))
        return rows

    def induced_loads(self, gamma, rho, lift):
        """Return the lift [N] and the pitching moment [N m] of each body in the field of the surfaces.

        Parameters
        ----------
        gamma : torch.Tensor
            Circulation of the panels [m^2/s], shape (cases, n).
        rho : torch.Tensor
            Density [kg/m^3], shape (cases,).
        lift : torch.Tensor
            Lift direction in geometry axes [-], shape (cases, 3).

        Returns
        -------
        force, moment : torch.Tensor
            Force along the lift direction [N] and moment about the
            geometry y axis [N m] at the reference point, shape (cases, bodies).
        """
        momentum = rho * self.speed
        forces, moments = [], []
        for body, (force_row, moment_row) in zip(self.model.bodies, self._rows(), strict=True):
            up, turn, _ = pitch_plane(body, np.zeros(3))
            origin, axes = body._frame()
            arm = (self.ref - self.speed.new_tensor(origin)) @ self.speed.new_tensor(axes[:, 0])
            normal = momentum * (force_row * gamma).sum(-1)
            forces.append(normal * (lift @ self.speed.new_tensor(up)))
            moments.append(turn * (momentum * (moment_row * gamma).sum(-1) + arm * normal))
        return torch.stack(forces, dim=1), torch.stack(moments, dim=1)

    def _image_loads(self, body, origin, axes, frame, angles, centres, rho):
        """Return the image force [N] and moment [N m] per case, shape (cases, 3).

        Apply Lagally's theorem to the incident image field, as the CPU
        :func:`ventorum.bodies.ground.image_loads`. The image also changes
        the body dipole in the uniform stream. Retain the first reflection.
        """
        from ventorum.bodies.geometry import check_body_clearance

        plane = self._host_plane(body)
        check_body_clearance(body, plane)
        x, weight, slope = _quadrature(body, None, centres, plane)
        points = np.column_stack((x, np.zeros_like(x), np.interp(x, body.x, centres)))
        points_t = frame.new_tensor(points)
        arm_t = (frame.new_tensor(origin) - self.ref) + points_t @ frame.T
        area = body.area(x)
        added = np.broadcast_to(_added_area(body, x), (len(x), 2))
        response = frame.new_tensor(weight[:, None] * np.column_stack((area, area[:, None] + added)))
        slope_t = frame.new_tensor(np.stack((np.zeros_like(slope), slope), axis=-1))
        stop = None if body.separation_x is None else int(np.searchsorted(x, body.separation_x))
        rotation = self._rotation(arm_t, frame)
        images_base = frame.new_tensor(origin) + points_t @ frame.T
        source_base = frame.new_tensor(body.area_slope(x) * weight)
        forces, moments = [], []
        for k in range(len(self.speed)):
            onset = angles[k] + rotation[k] / self.speed[k]
            cross = self.speed[k] * (onset - slope_t)
            doublets = frame.new_zeros((len(x), 3))
            doublets[:, 1:] = cross * frame.new_tensor(area[:, None] + added) * frame.new_tensor(weight)[:, None]
            dipoles = doublets @ frame.T
            targets = images_base[:stop]
            p = dipoles[:stop]
            src = self.speed[k] * source_base
            images = images_base - 2 * ((images_base @ self.normal[k]) - self.offset[k])[..., None] * self.normal[k]
            reflected = dipoles - 2 * (dipoles @ self.normal[k])[..., None] * self.normal[k]
            velocity, derivative = _image_field(targets, p, images, src, reflected)
            force = rho[k] * (derivative - src[:stop, None] * velocity)
            stream = self.speed[k] * self.direction[k]
            change = (response[:stop] * (velocity @ frame)) @ frame.T
            moment = torch.linalg.cross(targets - self.ref, force)
            moment = moment + rho[k] * (torch.linalg.cross(p, velocity)
                                        + torch.linalg.cross(change, stream.expand_as(change)))
            forces.append(force.sum(0))
            moments.append(moment.sum(0))
        return torch.stack(forces), torch.stack(moments)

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
            if self.normal is not None:
                mirror = self._mirror(targets[indices] if moving else tensor(coords[selected][exterior]))
                mirror_local = (mirror - tensor(origin)) @ frame
                image = _line_velocity(mirror_local, points, sources, doublets) @ frame.T
                image = image - 2 * (image * self.normal[:, None]).sum(-1, keepdim=True) * self.normal[:, None]
                image_transverse = image[..., 1:]
                wash = wash + torch.cat((torch.zeros_like(image_transverse[..., :1]), image_transverse), dim=-1)
            velocity = velocity.index_copy(1, indices, velocity[:, indices] + wash)
        return velocity
