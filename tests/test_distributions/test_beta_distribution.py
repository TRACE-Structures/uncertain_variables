"""Tests for the beta distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import BetaDistribution
from uncertain_variables.polysys import JacobiPolynomials

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestBetaDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return BetaDistribution(2, 3, scale=4, loc=1)

    @pytest.fixture
    def support(self):
        return 1, 5

    def test_init_repr_and_parameters(self):
        dist = BetaDistribution(2, 3, scale=4, loc=1)
        assert repr(dist) == "Beta(2.00, 3.00), scale=4.00, loc=1.00"
        assert dist.get_dist_params() == {"alpha": 2, "beta": 3, "scale": 4, "loc": 1}

    @pytest.mark.parametrize(
        ("alpha", "beta", "scale", "loc"),
        [(0, 1, 1, 0), (1, 0, 1, 0), (1, 1, 0, 0), (1, 1, 1, np.inf)],
    )
    def test_invalid_parameters(self, alpha, beta, scale, loc):
        with pytest.raises((TypeError, ValueError)):
            BetaDistribution(alpha, beta, scale=scale, loc=loc)

    def test_moments_use_expected_beta_values(self):
        dist = BetaDistribution(2, 3)
        assert dist.mean() == pytest.approx(0.4)
        assert dist.var() == pytest.approx(0.04)

    def test_transform_and_fix_moments(self):
        dist = BetaDistribution(2, 3, scale=4, loc=1)
        transformed = dist.transform(shift=2, scale=2)
        assert transformed.mean() == pytest.approx(2 * dist.mean() + 2)
        assert transformed.var() == pytest.approx(4 * dist.var())

        fixed = dist.fix_moments(mean=3, var=0.5, loc=1, scale=4)
        assert fixed.mean() == pytest.approx(3)
        assert fixed.var() == pytest.approx(0.5)

    def test_fix_bounds_and_gpc(self, dist):
        fixed = dist.fix_bounds([-2, 4])
        np.testing.assert_allclose(
            np.asarray(fixed.get_bounds(delta=0)).reshape(-1),
            [-2, 4],
        )

        germ = BetaDistribution(2, 3, scale=2, loc=-1)
        assert isinstance(germ.gpc_polysys(), JacobiPolynomials)
