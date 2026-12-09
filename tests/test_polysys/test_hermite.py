"""Tests for Hermite polynomials."""

import numpy as np
import pytest
from uncertain_variables.distributions import NormalDistribution
from uncertain_variables.polysys import HermitePolynomials


def test_evaluate_known_values():
    system = HermitePolynomials()
    np.testing.assert_allclose(
        system.evaluate(3, [0.0, 1.0]),
        [[1.0, 0.0, -1.0, 0.0], [1.0, 1.0, 0.0, -2.0]],
    )


def test_sqnorm_and_orthonormalize():
    system = HermitePolynomials()
    np.testing.assert_allclose(system.sqnorm(4), [1.0, 1.0, 2.0, 6.0, 24.0])
    assert system.orthonormalize().orthonormal


def test_gpc_distribution():
    assert HermitePolynomials().gpc_distribution() == NormalDistribution(0, 1)


@pytest.mark.parametrize("orthonormal", [None, 0, 1, "yes"])
def test_constructor_rejects_non_boolean(orthonormal):
    with pytest.raises(TypeError):
        HermitePolynomials(orthonormal=orthonormal)
