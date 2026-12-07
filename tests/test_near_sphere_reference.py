# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The spheroid reference coefficients are stable near a sphere.

The closed forms lost the small difference of two nearly equal terms:
6 % error at a = 1 + 1e-10 and negative transverse coefficients at
a = 1 + 1e-12 (Lamb 1932, article 114: each coefficient tends to 2/3).
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.reference.analytic3d import ellipsoid_coefficients, prolate_spheroid_coefficients


@pytest.mark.parametrize("a", [1.0 + 1e-12, 1.0 + 1e-10, 1.0 - 1e-10, 1.0 + 1e-6, 1.0 - 1e-6])
def test_near_sphere_coefficients_tend_to_two_thirds(a):
    np.testing.assert_allclose(prolate_spheroid_coefficients(a, 1.0), [2.0 / 3.0] * 3, atol=1e-5)
    np.testing.assert_allclose(prolate_spheroid_coefficients(a, 1.0), ellipsoid_coefficients(a, 1.0, 1.0),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("a", [1.001, 1.5, 6.0, 0.5])
def test_closed_form_agrees_with_the_general_form(a):
    np.testing.assert_allclose(prolate_spheroid_coefficients(a, 1.0), ellipsoid_coefficients(a, 1.0, 1.0),
                               rtol=1e-8)
