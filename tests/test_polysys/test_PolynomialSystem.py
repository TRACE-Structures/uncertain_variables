"""Shared behavior tests for polynomial systems."""

import numpy as np
import pytest

from uncertain_variables.distributions import NormalDistribution
from uncertain_variables.polysys import HermitePolynomials
from uncertain_variables.polysys.PolynomialSystem import PolynomialSystem


def test_polynomial_system_is_abstract():
    with pytest.raises(TypeError):
        PolynomialSystem()


def test_evaluate_accepts_scalar_like_and_one_dimensional_input():
    system = HermitePolynomials()
    scalar = system.evaluate(2, 0.0)
    vector = system.evaluate(2, [0.0, 1.0])

    assert scalar.shape == (1, 3)
    assert vector.shape == (2, 3)


@pytest.mark.parametrize("deg", [-1, 1.5, "2", None])
def test_evaluate_rejects_invalid_degree(deg):
    with pytest.raises((TypeError, ValueError)):
        HermitePolynomials().evaluate(deg, [0.0])


@pytest.mark.parametrize("x", [["not-a-point"], np.array([[0.0, 1.0]])])
def test_evaluate_rejects_invalid_points(x):
    with pytest.raises((TypeError, ValueError)):
        HermitePolynomials().evaluate(2, x)


def test_evaluate_derivative_matches_known_hermite_values():
    system = HermitePolynomials()
    derivative = system.evaluate_derivative(3, 1, [0.0, 1.0])

    np.testing.assert_allclose(
        derivative,
        [[0.0, 1.0, 0.0, -3.0], [0.0, 1.0, 2.0, 0.0]],
        rtol=1e-12,
        atol=1e-12,
    )


def test_orthonormalize_and_sqnorm():
    orthonormal = HermitePolynomials().orthonormalize()
    assert orthonormal.orthonormal
    np.testing.assert_allclose(orthonormal.sqnorm(4), np.ones(5))


def test_gpc_distribution_is_standard_normal():
    assert HermitePolynomials().gpc_distribution() == NormalDistribution(0, 1)
