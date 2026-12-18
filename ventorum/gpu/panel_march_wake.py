"""CUDA doublet potentials of the prescribed panel wake.

Use the solid angle of A. van Oosterom and J. Strackee (1983) and the
far expansion of :mod:`ventorum.panel3d.kernels`. For the images of
J. Katz and A. Plotkin (2001, Low-Speed Aerodynamics, chapters 9 and 13),
reflect the target instead of the four corners. This gives the same
potential as reflection and reversal of the panel. There is no image
sheet to store. All coordinates [m] are in body axes.
"""

import threading
from functools import cache
from inspect import getclosurevars
from sys import float_info

from ventorum.panel3d.kernels import _CORNER_ULP_FACTOR, _DEGENERATE_EDGE, _PLANE_TOL_FACTOR
from ventorum.panel3d.kernels_warp import RHS_CHUNK, _kernels

_CHUNKS_PER_BLOCK = 128
_BUILD_LOCK = threading.Lock()
_CORNER_ROUNDOFF = _CORNER_ULP_FACTOR * float_info.epsilon
_PLANE_ROUNDOFF = _PLANE_TOL_FACTOR * float_info.epsilon

# Arguments that the potentials kernel passes to pair_c, in call order:
# name, scalar type and array dimension (0 for a scalar).
_PAIR_C_ARGUMENTS = (
    ("px", "float64", 0), ("py", "float64", 0), ("pz", "float64", 0), ("j", "int", 0),
    ("cen", "float64", 2), ("fc", "float64", 2), ("qm", "float64", 2), ("nor", "float64", 2),
    ("lax", "float64", 2), ("maxis", "float64", 2), ("xloc", "float64", 2), ("yloc", "float64", 2),
    ("elen", "float64", 2), ("act", "int32", 2), ("area", "float64", 1), ("diam", "float64", 1),
    ("ptol", "float64", 2), ("far_ratio", "float64", 0), ("use_far", "int", 0),
)


def _signature(func):
    """Return the name, scalar type and array dimension of each Warp argument."""
    found = []
    for name, kind in func.input_types.items():
        dtype = getattr(kind, "dtype", kind)
        found.append((name, getattr(dtype, "__name__", str(dtype)), getattr(kind, "ndim", 0)))
    return tuple(found)


def _check_signature(func, name, expected):
    """Raise TypeError when a shared device function does not take the march arguments.

    Warp does not always refuse an array of the wrong dimension at launch.
    It can read out of range and give wrong loads with no error.
    """
    found = _signature(func)
    if found == expected:
        return
    changes = [f"argument {k}: march passes {e}, function takes {f}"
               for k, (e, f) in enumerate(zip(expected, found)) if e != f]
    if len(found) != len(expected):
        changes.append(f"march passes {len(expected)} arguments, function takes {len(found)}")
    raise TypeError(
        f"The shared Warp device function {name} does not take the arguments of the panel march wake "
        f"kernel ({'; '.join(changes)}). Update the march call and its expected signature together."
    )


@cache
def _build():
    """Share the steady doublet function and build the two float64 kernels."""
    import warp as wp

    # The steady factory defines pair_c inside its precision closure.
    # Take that same device function from the Ventorum kernel that uses it.
    # Check its arguments now: a mismatch must not reach a launch.
    pair_kernel = _kernels("float64")["doublet_pair"]
    pair_c = getclosurevars(pair_kernel.func).nonlocals["pair_c"]
    _check_signature(pair_c, "pair_c", _PAIR_C_ARGUMENTS)
    module = "ventorum_panel_march_wake"
    wp.set_module_options({"enable_backward": False}, wp.get_module(module))
    T = wp.float64
    V = wp.vec3d

    @wp.func(module=module)
    def magnitude(p: V):
        return wp.max(wp.abs(p[0]), wp.max(wp.abs(p[1]), wp.abs(p[2])))

    @wp.func(module=module)
    def project(p: V, centre: V, normal: V):
        return p - wp.dot(p - centre, normal) * normal

    @wp.func(module=module)
    def reflect(p: V, normal: V, offset: T):
        return p - T(2.0) * (wp.dot(p, normal) - offset) * normal

    @wp.kernel(module=module)
    def geometry(
        panels: wp.array2d(dtype=V),
        ground: V,
        offset: T,
        frame: wp.array2d(dtype=V),
        edges: wp.array3d(dtype=T),
        active: wp.array2d(dtype=int),
        scales: wp.array2d(dtype=T),
        tolerance: wp.array2d(dtype=T),
        image_tolerance: wp.array2d(dtype=T),
    ):
        # One thread per panel. Match _precompute_geometry, including
        # the planar projection when the convected corners twist.
        j = wp.tid()
        a = panels[j, 0]
        b = panels[j, 1]
        c = panels[j, 2]
        d = panels[j, 3]
        if wp.length(d - a) == T(0.0):
            d = c
        diameter = wp.max(wp.max(wp.length(b - a), wp.length(d - c)),
                          wp.max(wp.max(wp.length(c - a), wp.length(d - b)),
                                 wp.max(wp.length(d - a), wp.length(c - b))))
        size = wp.max(wp.max(magnitude(a), magnitude(b)), wp.max(magnitude(c), magnitude(d)))
        tiny = wp.max(T(_DEGENERATE_EDGE) * diameter, T(_CORNER_ROUNDOFF) * size)
        tri = wp.length(d - c) <= tiny
        raw = wp.cross(c - a, d - b)
        normal = raw / wp.max(wp.length(raw), T(1.0e-300))
        mean = T(0.25) * (a + b + c + d)
        a = project(a, mean, normal)
        b = project(b, mean, normal)
        c = project(c, mean, normal)
        d = project(d, mean, normal)
        centre = T(0.25) * (a + b + c + d)
        if tri:
            centre = (a + b + c) / T(3.0)
        side = b - a
        if wp.length(side) <= tiny:
            side = c - a
        l_axis = side / wp.max(wp.length(side), T(1.0e-300))
        m_axis = wp.cross(normal, l_axis)
        x = wp.vec4d(wp.dot(a - centre, l_axis), wp.dot(b - centre, l_axis),
                     wp.dot(c - centre, l_axis), wp.dot(d - centre, l_axis))
        y = wp.vec4d(wp.dot(a - centre, m_axis), wp.dot(b - centre, m_axis),
                     wp.dot(c - centre, m_axis), wp.dot(d - centre, m_axis))

        # Green's theorem gives the area centroid [m] and second
        # moments [m^4] of the projection. See kernels._area_moments.
        area = T(0.0)
        cx = T(0.0)
        cy = T(0.0)
        xx = T(0.0)
        xy = T(0.0)
        yy = T(0.0)
        for k in range(4):
            kn = (k + 1) % 4
            dx = x[kn] - x[k]
            dy = y[kn] - y[k]
            length = wp.sqrt(dx * dx + dy * dy)
            edges[0, j, k] = x[k]
            edges[1, j, k] = y[k]
            edges[2, j, k] = length
            active[j, k] = int(length > tiny)
            cross = x[k] * y[kn] - x[kn] * y[k]
            area = area + cross
            cx = cx + (x[k] + x[kn]) * cross
            cy = cy + (y[k] + y[kn]) * cross
            xx = xx + (x[k] * x[k] + x[k] * x[kn] + x[kn] * x[kn]) * cross
            yy = yy + (y[k] * y[k] + y[k] * y[kn] + y[kn] * y[kn]) * cross
            xy = xy + (x[k] * y[kn] + T(2.0) * x[k] * y[k] + T(2.0) * x[kn] * y[kn] + x[kn] * y[k]) * cross
        area = T(0.5) * area
        inv = T(1.0)
        if area != T(0.0):
            inv = T(1.0) / area
        cx = cx * inv / T(6.0)
        cy = cy * inv / T(6.0)
        frame[0, j] = centre
        frame[1, j] = centre + cx * l_axis + cy * m_axis
        frame[2, j] = wp.sign(area) * V(xx / T(12.0) - area * cx * cx, xy / T(24.0) - area * cx * cy,
                                      yy / T(12.0) - area * cy * cy)
        frame[3, j] = normal
        frame[4, j] = l_axis
        frame[5, j] = m_axis
        scales[0, j] = T(0.5) * wp.length(raw)
        scales[1, j] = diameter
        # The fixed-band pair kernel reads two tolerance columns.
        tol = T(_PLANE_ROUNDOFF) * (wp.length(centre) + diameter)
        image_tol = T(_PLANE_ROUNDOFF) * (wp.length(reflect(centre, ground, offset)) + diameter)
        tolerance[j, 0] = tol
        tolerance[j, 1] = tol
        image_tolerance[j, 0] = image_tol
        image_tolerance[j, 1] = image_tol

    @wp.kernel(module=module)
    def potentials(
        points: wp.array(dtype=V),
        centre: wp.array2d(dtype=T),
        far: wp.array2d(dtype=T),
        moments: wp.array2d(dtype=T),
        normal: wp.array2d(dtype=T),
        l_axis: wp.array2d(dtype=T),
        m_axis: wp.array2d(dtype=T),
        x: wp.array2d(dtype=T),
        y: wp.array2d(dtype=T),
        length: wp.array2d(dtype=T),
        active: wp.array2d(dtype=int),
        area: wp.array(dtype=T),
        diameter: wp.array(dtype=T),
        tolerance: wp.array2d(dtype=T),
        image_tolerance: wp.array2d(dtype=T),
        ground: V,
        offset: T,
        sides: int,
        images: int,
        ratio: T,
        strengths: wp.array(dtype=T),
        shed: int,
        chunks: int,
        partial: wp.array2d(dtype=T),
    ):
        # The attached row needs individual columns. The older rows
        # need only one sum per target and chunk, with no atomic adds.
        q, i = wp.tid()
        start = q * RHS_CHUNK
        stop = wp.min(start + RHS_CHUNK, shed)
        if q >= chunks:
            start = shed + q - chunks
            stop = start + 1
        total = T(0.0)
        for image in range(images):
            p = points[i]
            if image % sides != 0:
                p = V(p[0], -p[1], p[2])
            band = tolerance
            if image >= sides:
                p = reflect(p, ground, offset)
                band = image_tolerance
            for j in range(start, stop):
                # Keep these arguments in step with _PAIR_C_ARGUMENTS.
                c = pair_c(p[0], p[1], p[2], j, centre, far, moments, normal, l_axis, m_axis, x, y,
                           length, active, area, diameter, band, ratio, 1)
                if q < chunks:
                    c = c * strengths[j]
                total = total + c
        partial[q, i] = total

    return geometry, potentials


def _wake_workspace(points, shed, attached):
    """Allocate the geometry [m] and output buffers for one CUDA wake block."""
    import torch

    m = min(shed, RHS_CHUNK * _CHUNKS_PER_BLOCK) + attached
    chunks = min(_CHUNKS_PER_BLOCK, -(-shed // RHS_CHUNK))
    return (
        points.new_empty((6, m, 3)),
        points.new_empty((3, m, 4)),
        points.new_empty((m, 4), dtype=torch.int32),
        points.new_empty((2, m)),
        points.new_empty((m, 2)),
        points.new_empty((m, 2)),
        points.new_empty((chunks + attached, len(points))),
    )


def _wake_workspace_bytes(n_points, shed, attached):
    """Return the size [B] of the workspace that _wake_workspace allocates.

    Allocate the same float64 buffers on the meta device, which has no
    storage, and add their sizes. The estimate follows the allocation.
    """
    import torch

    points = torch.empty((n_points, 3), dtype=torch.float64, device="meta")
    return sum(a.nelement() * a.element_size() for a in _wake_workspace(points, shed, attached))


def _block(points, panels, strengths, half, plane, far_ratio, work=None):
    """Evaluate shed sums [m^2/s] then attached columns [-] in the same launch."""
    import torch
    import warp as wp

    with _BUILD_LOCK:
        geometry, potentials = _build()
    normal, level = ((0.0, 0.0, 0.0), 0.0) if plane is None else plane
    ground = wp.vec3d(*normal)
    sides = 2 if half else 1
    images = 2 * sides if plane is not None else sides
    launch = dict(device=str(points.device), stream=wp.stream_from_torch(torch.cuda.current_stream(points.device)))
    m = len(panels)
    shed = 0 if strengths is None else len(strengths)
    chunks = -(-shed // RHS_CHUNK)
    if work is None:
        work = _wake_workspace(points, shed, m - shed)
    frame, edges, active, scales, tolerance, image_tolerance, output = work
    wp.launch(geometry, dim=m, inputs=[
        wp.from_torch(panels, dtype=wp.vec3d), ground, float(level), wp.from_torch(frame, dtype=wp.vec3d),
        wp.from_torch(edges), wp.from_torch(active), wp.from_torch(scales),
        wp.from_torch(tolerance), wp.from_torch(image_tolerance),
    ], **launch)
    partial = output[:chunks + m - shed]
    # The single-column mode does not read the strength argument.
    weights = scales[0] if strengths is None else strengths
    fields = [wp.from_torch(a) for a in (*frame, *edges, active, *scales, tolerance, image_tolerance)]
    wp.launch(potentials, dim=tuple(partial.shape), inputs=[
        wp.from_torch(points, dtype=wp.vec3d), *fields, ground, float(level), sides, images, float(far_ratio),
        wp.from_torch(weights), shed, chunks, wp.from_torch(partial),
    ], **launch)
    return partial


def _march_wake(points, panels, strengths, work, *, half, plane, far_ratio):
    """Return attached columns [-] and shed potential [m^2/s] in the original sum order.

    The attached row follows the shed panels. Only the last block includes
    this row. Consume the returned columns before the next use of *work*.
    """
    if strengths is None:
        return _block(points, panels, None, half, plane, far_ratio, work).T, None
    size = RHS_CHUNK * _CHUNKS_PER_BLOCK
    result = None
    start = 0
    while True:
        stop = start + size
        weights = strengths[start:stop]
        last = stop >= len(strengths)
        block = panels[start:] if last else panels[start:stop]
        partial = _block(points, block, weights, half, plane, far_ratio, work)
        chunks = -(-len(weights) // RHS_CHUNK)
        value = partial[:chunks].sum(dim=0)
        if result is None:
            result = value
        else:
            result.add_(value)
        if last:
            return partial[chunks:].T, result
        start = stop


def doublet_matrix_warp(points, panels, *, half=False, plane=None, far_ratio=5.0):
    """Return the influence columns of the attached wake row.

    Parameters
    ----------
    points, panels : torch.Tensor
        Float64 CUDA targets (N, 3) and panel corners (M, 4, 3) in m.
    half : bool
        Include the image across y = 0.
    plane : tuple, optional
        Ground unit normal and offset [m] in body axes.
    far_ratio : float
        Far expansion threshold in panel diameters.

    Returns
    -------
    torch.Tensor
        Dimensionless CUDA doublet matrix (N, M).
    """
    if not len(panels) or not len(points):
        return points.new_empty((len(points), len(panels)))
    return _block(points, panels, None, half, plane, far_ratio).T


def doublet_rhs_warp(points, panels, strengths, *, half=False, plane=None, far_ratio=5.0):
    """Compute the potential of the shed wake without its influence matrix.

    Parameters
    ----------
    points, panels : torch.Tensor
        Float64 CUDA targets (N, 3) and panel corners (M, 4, 3) in m.
    strengths : torch.Tensor
        Float64 CUDA doublet jumps (M,) in m^2/s.
    half : bool
        Include the image across y = 0.
    plane : tuple, optional
        Ground unit normal and offset [m] in body axes.
    far_ratio : float
        Far expansion threshold in panel diameters.

    Returns
    -------
    torch.Tensor
        Wake potential (N,) in m^2/s. Subtract this from the source RHS.
    """
    result = points.new_zeros(len(points))
    size = RHS_CHUNK * _CHUNKS_PER_BLOCK
    for start in range(0, len(panels), size):
        block = slice(start, start + size)
        result.add_(_block(points, panels[block], strengths[block], half, plane, far_ratio).sum(dim=0))
    return result
