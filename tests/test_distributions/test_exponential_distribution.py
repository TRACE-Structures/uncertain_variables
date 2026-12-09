"""Tests for the exponential distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import ExponentialDistribution
from uncertain_variables.polysys import LaguerrePolynomials

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestExponentialDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return ExponentialDistribution(2, 1)

    @pytest.fixture
    def support(self):
        return 1, np.inf

    def test_init_repr_and_parameters(self):
        dist = ExponentialDistribution(2, 1)
        assert repr(dist) == "Exp(2.00), loc=1.00"
        assert dist.get_dist_params() == {"lambda_": 2, "loc": 1}

    @pytest.mark.parametrize("lambda_", [0, -1, "a", None])
    def test_invalid_parameters(self, lambda_):
        with pytest.raises((TypeError, ValueError)):
            ExponentialDistribution(lambda_)

    def test_moments(self, dist):
        assert dist.mean() == pytest.approx(1.5)
        assert dist.var() == pytest.approx(0.25)
        assert dist.skew() == pytest.approx(2)
        assert dist.kurt() == pytest.approx(6)

    def test_fix_moments_and_gpc(self, dist):
        fixed = dist.fix_moments(mean=10, var=81, loc=1)
        assert fixed.mean() == pytest.approx(10)
        assert fixed.var() == pytest.approx(81)
        assert isinstance(ExponentialDistribution(1, 0).gpc_polysys(), LaguerrePolynomials)
