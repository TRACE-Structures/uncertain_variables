"""Tests for Chebyshev polynomials of the second kind."""

import numpy as np
from uncertain_variables.distributions import SemiCircleDistribution
from uncertain_variables.polysys import ChebyshevUPolynomials


def test_known_values_and_sqnorm():
    system = ChebyshevUPolynomials()
    np.testing.assert_allclose(
        system.evaluate(3, [0.0, 1.0]),
        [[1.0, 0.0, -1.0, 0.0], [1.0, 2.0, 3.0, 4.0]],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(system.sqnorm(4), np.ones(5))


def test_gpc_distribution_and_orthonormalize():
    system = ChebyshevUPolynomials()
    assert system.gpc_distribution() == SemiCircleDistribution(radius=1, loc=0)
    assert system.orthonormalize().orthonormal
