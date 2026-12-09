"""Tests for Jacobi polynomials."""

import pytest
from uncertain_variables.distributions import BetaDistribution
from uncertain_variables.polysys import JacobiPolynomials


def test_gpc_distribution():
    system = JacobiPolynomials(0.5, 1.5)
    assert system.gpc_distribution() == BetaDistribution(1.5, 2.5, scale=2, loc=-1)


@pytest.mark.parametrize(("alpha", "beta"), [(-1, 1), (1, -1), (-2, -2)])
def test_invalid_parameters(alpha, beta):
    with pytest.raises(ValueError):
        JacobiPolynomials(alpha, beta)
