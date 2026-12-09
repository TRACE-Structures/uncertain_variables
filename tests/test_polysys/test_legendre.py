"""Tests for Legendre polynomials."""

import numpy as np
from uncertain_variables.distributions import UniformDistribution
from uncertain_variables.polysys import LegendrePolynomials


def test_known_values_and_sqnorm():
    system = LegendrePolynomials()
    np.testing.assert_allclose(
        system.evaluate(3, [0.0, 1.0]),
        [[1.0, 0.0, -0.5, 0.0], [1.0, 1.0, 1.0, 1.0]],
    )
    np.testing.assert_allclose(system.sqnorm(4), [1.0, 1 / 3, 1 / 5, 1 / 7, 1 / 9])


def test_gpc_distribution_and_orthonormalize():
    system = LegendrePolynomials()
    assert system.gpc_distribution() == UniformDistribution(-1, 1)
    assert system.orthonormalize().orthonormal
