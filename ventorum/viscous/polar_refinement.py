"""Optional section mesh refinement for incomplete strip polars."""

from __future__ import annotations

import operator

import numpy as np

from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
from ventorum.aero.polar_table import _SourcePolar
from ventorum.airfoil import airfoil
from ventorum.airfoil.naca import is_naca_designation
from ventorum.core.datatypes import TabulatedAirfoil
from ventorum.utils.validation import _validate_polar_data


def _shortfall(polar):
    """Return the missing lift range [-] on the low and high sides of zero."""
    lift = np.array([polar.Cl_data, polar.Cl_circulation_data])
    return np.maximum(0., [lift.min(axis=1), -lift.max(axis=1)])


def _finer_section(shape, n_panels):
    """Return the section input for the retry.

    The source stores the generated points of a NACA designation. If the
    stored points are the generator output for the original panel count,
    return the designation. The source then generates the analytic shape
    at the finer count. Otherwise return the stored coordinates. The
    source then repanels them.
    """
    name = shape.name
    if isinstance(name, str) and is_naca_designation(name):
        coarse = airfoil(name, n_points=n_panels + 1 + n_panels % 2)
        if np.array_equal(coarse.coords, shape.coords):
            return name
    return shape


def refine_polar_coverage(polar: TabulatedAirfoil, *, n_panels: int) -> TabulatedAirfoil:
    """Retry an incomplete Ventorum-2D polar on a finer section mesh.

    Parameters
    ----------
    polar : TabulatedAirfoil
        Live result of `Ventorum2DPolarSource.polar`. The source supplies
        the original section, angles [deg], Reynolds number [-], height
        in chords [-], flap and transition settings. For a NACA
        designation, the retry generates the analytic shape at the finer
        count. For coordinates, the retry repanels the same points.
    n_panels : int
        Panel count for the new section. It must exceed the original count.

    Returns
    -------
    TabulatedAirfoil
        The finer polar if it keeps all solved angles and improves coverage.
        If lift misses zero, the new data must extend toward zero lift.
        If both lift ranges include zero, the retry must recover an
        interior angle. Otherwise return the original object.

    Notes
    -----
    A free tip can require lower lift than the last usable section value.
    See J. C. Sivells and R. H. Neely (1947), NACA Report 865, for the
    section loads. The retry uses the same viscous section method of
    M. Drela and M. B. Giles (1987). The coverage test is a numerical
    check. It does not establish mesh convergence or drag accuracy.
    """
    if not isinstance(polar, _SourcePolar) or type(polar.provider) is not Ventorum2DPolarSource:
        raise ValueError("Supply a live polar from Ventorum2DPolarSource.")
    try:
        count = operator.index(n_panels)
    except TypeError:
        raise ValueError("n_panels must be an integer.") from None
    if count <= polar.provider._n_panels:
        raise ValueError("n_panels must exceed the original section panel count.")
    if len(polar.alpha) < 2:
        raise ValueError("The original polar needs at least two solved angles.")
    _validate_polar_data(polar, "Original section", min_points=2)
    before = _shortfall(polar)
    if not before.any() and not polar.has_gaps:
        return polar

    provider = polar.provider
    source = Ventorum2DPolarSource(cache=provider._cache, n_panels=count, ncrit=provider._ncrit,
                                   xtr=provider._xtr, backend=provider._backend)
    inputs = dict(polar.inputs, section=_finer_section(polar.inputs["section"], provider._n_panels))
    fine = source.polar(alphas_deg=polar.requested_deg, **inputs)
    if len(fine.alpha) <= len(polar.alpha) or not np.isin(polar.alpha, fine.alpha).all():
        return polar
    _validate_polar_data(fine, "Refined section", min_points=2)
    after = _shortfall(fine)
    if np.any(after > before):
        return polar
    if before.any():
        # An extra point beyond the opposite end does not supply tip data.
        extended = np.array([fine.alpha[0] < polar.alpha[0], fine.alpha[-1] > polar.alpha[-1]])
        improved = np.any(after < before, axis=1)
        return fine if np.any(extended & improved) else polar
    # Both solves requested the same angles. A new knot inside a gap
    # restores a failed request. New end points alone do not repair it.
    return fine if np.any(polar.in_gap(fine.alpha)) else polar
