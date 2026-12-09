"""Tests for the log-normal distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import LogNormalDistribution

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestLogNormalDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return LogNormalDistribution(mu=0.1, sigma=0.35, loc=0)

    @pytest.fixture
    def support(self):
        return 0, np.inf

    def test_init_repr_and_parameters(self):
        dist = LogNormalDistribution(0.1, 0.35, 1)
        assert repr(dist) == "LogN(0.10, 0.12), loc=1.00"
        assert dist.get_dist_params() == {"mu": 0.1, "sigma": 0.35, "loc": 1}

    @pytest.mark.parametrize(
        ("mu", "sigma", "loc"),
        [(np.inf, 1, 0), (0, 0, 0), (0, -1, 0), (0, 1, np.inf), ("a", 1, 0)],
    )
    def test_invalid_parameters(self, mu, sigma, loc):
        with pytest.raises((TypeError, ValueError)):
            LogNormalDistribution(mu, sigma, loc)

    def test_median_is_exp_mu_for_zero_location(self):
        dist = LogNormalDistribution(0.4, 0.8)
        assert dist.ppf(0.5)[0] == pytest.approx(np.exp(0.4))

    def test_transform_and_fix_moments(self):
        dist = LogNormalDistribution(0.4, 0.8, 2)
        transformed = dist.transform(shift=3, scale=2)
        assert transformed.mean() == pytest.approx(2 * dist.mean() + 3)

        fixed = dist.fix_moments(mean=5, var=4, loc=1)
        assert fixed.mean() == pytest.approx(5)
        assert fixed.var() == pytest.approx(4)
