"""Tests for the semicircle distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import SemiCircleDistribution
from uncertain_variables.polysys import ChebyshevUPolynomials

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestSemiCircleDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return SemiCircleDistribution(radius=2, loc=1)

    @pytest.fixture
    def support(self):
        return -1, 3

    def test_init_repr_and_parameters(self):
        dist = SemiCircleDistribution(radius=2, loc=1)
        assert repr(dist) == "W(2.00), loc(1.00)"
        assert dist.get_dist_params() == {"radius": 2, "loc": 1}

    @pytest.mark.parametrize(("radius", "loc"), [(0, 0), (-1, 0), (np.inf, 0), ("a", 0)])
    def test_invalid_parameters(self, radius, loc):
        with pytest.raises((TypeError, ValueError)):
            SemiCircleDistribution(radius, loc)

    def test_moments_and_support(self, dist):
        assert dist.mean() == pytest.approx(1)
        assert dist.var() == pytest.approx(1)
        assert dist.skew() == pytest.approx(0)
        assert dist.kurt() == pytest.approx(-1)
        np.testing.assert_allclose(
            np.asarray(dist.get_bounds(delta=0)).reshape(-1),
            [-1, 3],
        )

    def test_fix_bounds_and_gpc(self, dist):
        fixed = dist.fix_bounds([-3, 5])
        np.testing.assert_allclose(
            np.asarray(fixed.get_bounds(delta=0)).reshape(-1),
            [-3, 5],
        )
        assert isinstance(SemiCircleDistribution(1, 0).gpc_polysys(), ChebyshevUPolynomials)
