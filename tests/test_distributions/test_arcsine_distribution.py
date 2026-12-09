"""Tests for the arcsine distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import ArcsineDistribution
from uncertain_variables.polysys import ChebyshevTPolynomials

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestArcsineDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return ArcsineDistribution(scale=4, loc=1)

    @pytest.fixture
    def support(self):
        return 1, 5

    def test_init_repr_and_parameters(self):
        dist = ArcsineDistribution(scale=4, loc=1)
        assert repr(dist) == "Arcsine(scale=4.00, loc=1.00)"
        assert dist.get_dist_params() == {"scale": 4, "loc": 1}

    @pytest.mark.parametrize(("scale", "loc"), [(0, 0), (-1, 0), (1, np.inf), ("a", 0)])
    def test_invalid_parameters(self, scale, loc):
        with pytest.raises((TypeError, ValueError)):
            ArcsineDistribution(scale, loc)

    def test_moments_and_support(self, dist):
        assert dist.mean() == pytest.approx(3)
        assert dist.var() == pytest.approx(2)
        assert dist.skew() == pytest.approx(0)
        assert dist.kurt() == pytest.approx(-1.5)
        np.testing.assert_allclose(
            np.asarray(dist.get_bounds(delta=0)).reshape(-1),
            [1, 5],
        )

    def test_fix_bounds_and_gpc(self, dist):
        fixed = dist.fix_bounds([-2, 4])
        np.testing.assert_allclose(
            np.asarray(fixed.get_bounds(delta=0)).reshape(-1),
            [-2, 4],
        )
        assert dist.gpc_dist() == ArcsineDistribution(scale=2, loc=-1)
        assert isinstance(ArcsineDistribution(2, -1).gpc_polysys(), ChebyshevTPolynomials)
