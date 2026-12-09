"""Tests for Chebyshev polynomials of the first kind."""

import numpy as np
from uncertain_variables.distributions import ArcsineDistribution
from uncertain_variables.polysys import ChebyshevTPolynomials


def test_known_values_and_sqnorm():
    system = ChebyshevTPolynomials()
    np.testing.assert_allclose(
        system.evaluate(3, [0.0, 1.0]),
        [[1.0, 0.0, -1.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
    )
    np.testing.assert_allclose(system.sqnorm(4), [1.0, 0.5, 0.5, 0.5, 0.5])


def test_gpc_distribution_and_orthonormalize():
    system = ChebyshevTPolynomials()
    assert system.gpc_distribution() == ArcsineDistribution(scale=2, loc=-1)
    assert system.orthonormalize().orthonormal
