"""Tests for Laguerre polynomials."""

import numpy as np
from uncertain_variables.distributions import ExponentialDistribution
from uncertain_variables.polysys import LaguerrePolynomials


def test_known_values_and_sqnorm():
    system = LaguerrePolynomials()
    np.testing.assert_allclose(
        system.evaluate(3, [0.0, 1.0]),
        [[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, -0.5, -2 / 3]],
    )
    np.testing.assert_allclose(system.sqnorm(4), np.ones(5))


def test_gpc_distribution():
    assert LaguerrePolynomials().gpc_distribution() == ExponentialDistribution(1, 0)
