"""Tests for the normal distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import NormalDistribution, UniformDistribution
from uncertain_variables.polysys import HermitePolynomials

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestNormalDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return NormalDistribution(2, 5)

    @pytest.fixture
    def support(self):
        return -np.inf, np.inf

    def test_init_repr_and_parameters(self):
        dist = NormalDistribution(2, 5)
        assert repr(dist) == "N(2.00, 5.00)"
        assert dist.get_dist_params() == {"mu": 2, "sigma": 5}
        assert NormalDistribution() == NormalDistribution(0, 1)

    def test_inequality_for_nonmatching_values(self):
        assert NormalDistribution(2, 5) != NormalDistribution(2, 6)
        assert NormalDistribution(2, 5) != UniformDistribution(0, 1)
        assert NormalDistribution(2, 5) != object()

    @pytest.mark.parametrize(
        ("mu", "sigma"),
        [(0, 0), (0, -1), (np.inf, 1), (0, np.inf), (np.nan, 1), ("a", 1)],
    )
    def test_invalid_parameters(self, mu, sigma):
        with pytest.raises((TypeError, ValueError)):
            NormalDistribution(mu, sigma)

    def test_moments_and_bounds(self, dist):
        assert dist.mean() == pytest.approx(2)
        assert dist.var() == pytest.approx(25)
        assert dist.skew() == pytest.approx(0)
        assert dist.kurt() == pytest.approx(0)
        np.testing.assert_allclose(
            np.asarray(dist.get_bounds(delta=0.1)).reshape(-1),
            [-4.407758, 8.407758],
            rtol=1e-6,
        )

    def test_transform_is_affine(self, dist):
        transformed = dist.transform(shift=3, scale=2)
        assert transformed == NormalDistribution(7, 10)
        assert dist == NormalDistribution(2, 5)

    def test_fix_moments_and_sampling(self, dist):
        fixed = dist.fix_moments(mean=5, var=9)
        assert fixed == NormalDistribution(5, 3)

        samples = dist.sample(32, method="MC", seed=123)
        assert np.asarray(samples).shape == (32,)
        assert np.array_equal(samples, dist.sample(32, method="MC", seed=123))

    def test_gpc_helpers(self, dist):
        assert dist.gpc_dist() == NormalDistribution(0, 1)
        with pytest.raises(ValueError):
            dist.gpc_polysys()
        assert isinstance(NormalDistribution().gpc_polysys(), HermitePolynomials)
