"""Combine the surface influence of the ground with the body onset at a clear tail."""

from __future__ import annotations

import warnings
from copy import copy
from dataclasses import replace

import numpy as np

from ventorum.bodies.geometry import check_body_clearance
from ventorum.solvers import core


def surface_lattice(lattice):
    """Return a shallow copy for the influence of the lifting surfaces alone."""
    cache = {key: value for key, value in lattice.geom_cache.items() if key != "body_model"}
    return replace(lattice, geom_cache=cache)


def case_lattice(lattice, ground):
    """Keep the image plane local to a case, including in mixed batches."""
    model = lattice.geom_cache["body_model"]
    # Use a shallow copy and not dataclasses.replace. The lattice
    # initializer removes the cached wake cores and device data and
    # restores the joined legs. The copy keeps the cache type and entries.
    case = copy(lattice)
    case.geom_cache = copy(lattice.geom_cache)
    case.geom_cache["body_model"] = model.for_ground(ground)
    return case


def _llt_tensor(lattice, condition, settings, ground, wd):
    """Assemble the lifting-line tensor with the real and image vortices."""
    symmetric = settings.use_symmetry and lattice.geom_cache["body_model"].symmetric
    umap = core._unknown_map(surface_lattice(lattice), condition, ground, symmetric)
    tensor = core.llt_velocity_tensors(lattice, umap, wd[None, :], [ground])[0]
    return tensor, umap


def ground_system(lattice, condition, settings, ground, wd, ref_point):
    """Return the ground matrix, right-hand side and map with the local body onset.

    The ground plane sets the surface influence and symmetry. The body
    changes the onset only. Use the same equations as the core solvers.
    """
    model = lattice.geom_cache["body_model"]
    if lattice.collocation == "vlm":
        matrix, rhs, umap = core.assemble_vlm(surface_lattice(lattice), condition, ground,
                                               settings.use_symmetry and model.symmetric, wd, ref_point)
        if model.tail.any():
            rhs = core._vlm_rhs(lattice, umap, condition, ref_point)
        return matrix, rhs, umap
    tensor, umap = _llt_tensor(lattice, condition, settings, ground, wd)
    matrix, rhs = core.linear_llt_system(lattice, condition, umap, tensor, ref_point, ground)
    return matrix, rhs, umap


def ground_matrix(lattice, condition, settings, ground, wd, ref_point):
    """Return the ground matrix for the condition estimate after the body strike check."""
    for body in lattice.geom_cache["body_model"].bodies:
        check_body_clearance(body, ground)
    if lattice.collocation == "llt":
        from ventorum.solvers.linear import _section_lattice

        lattice = _section_lattice(lattice, settings)
    return ground_system(case_lattice(lattice, ground), condition, settings, ground, wd, ref_point)[0]


def ground_circulation(solver, lattice, condition, settings, ground, wd, gamma0, ref_point):
    """Solve the ground equations with the body wash at each exposed tail.

    Use the surface solver unchanged if no tail receives wash. Otherwise
    assemble the surface influence separately from the onset. The core
    assembly accepts a body onset only without an explicit image system.
    """
    if not lattice.geom_cache["body_model"].tail.any():
        return solver.solve_circulation(surface_lattice(lattice), condition, settings, ground, wd,
                                        gamma0=gamma0, ref_point=ref_point)
    if solver.name == "nonlinear":
        # The supplied tensor already includes the image. The body model
        # holds the plane for the onset. Keep the ground symmetry decision
        # for every Newton start. Recompute the forces with the real plane.
        tensor, umap = _llt_tensor(lattice, condition, settings, ground, wd)
        core.remove_polar_images([tensor], lattice, umap, [ground])
        local = settings.clone()
        local.use_symmetry = umap.symmetric
        gamma, alpha, info = solver.solve_circulation(
            lattice, replace(condition, h=None), local, None, wd, gamma0=gamma0, Vt=tensor, ref_point=ref_point)
        info.v_control = None
        return gamma, alpha, info
    if solver.name == "vlm" and lattice.has_tabulated:
        warnings.warn("The VLM uses the linear part of the tabulated polars. Stall is not modelled.",
                      RuntimeWarning, stacklevel=4)
    line = lattice.collocation == "llt"
    if line:
        # The system of ground_system, with the velocity of the tensor kept for the speed of the profile drag.
        tensor, umap = _llt_tensor(lattice, condition, settings, ground, wd)
        onset = core._llt_onset_rows(lattice, condition, umap, ref_point)
        direction, diagonal, rhs = core._linear_llt_terms(lattice, condition, umap, ref_point, ground, onset)
        matrix = core._linear_system_in_place(tensor, direction, diagonal,
                                              core._llt_strip_data(lattice, umap)["dl"])
    else:
        matrix, rhs, umap = ground_system(lattice, condition, settings, ground, wd, ref_point)
    estimate = None
    if settings.report_condition:
        g, estimate = core.lu_solve_with_condition(matrix, rhs)
    else:
        g = np.linalg.solve(matrix, rhs)
    info = core.direct_solve_info(g, symmetric=umap.symmetric, condition_number=estimate)
    if line:
        del matrix   # a view of the tensor
        info.section_speed = core._projected_section_speed(
            lattice, umap, ground, g, onset, direction, diagonal, tensor[:, :, 1], tensor[:, :, 2])
    return g[umap.panel_column], None, info
