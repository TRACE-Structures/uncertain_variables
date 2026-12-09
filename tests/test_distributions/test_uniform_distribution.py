"""Tests for the uniform distribution."""

import numpy as np
import pytest
from uncertain_variables.distributions import NormalDistribution, UniformDistribution
from uncertain_variables.polysys import LegendrePolynomials

from .distribution_test_base import TestDistribution as DistributionTestClass


class TestUniformDistribution(DistributionTestClass):
    @pytest.fixture
    def dist(self):
        return UniformDistribution(0, 1)

    @pytest.fixture
    def support(self):
        return 0, 1

    def test_init_repr_and_parameters(self):
        dist = UniformDistribution(2, 5)
        assert repr(dist) == "U(2.00, 5.00)"
        assert dist.get_dist_params() == {"a": 2, "b": 5}
        assert UniformDistribution() == UniformDistribution(0, 1)

    @pytest.mark.parametrize(
        ("a", "b"),
        [(1, 1), (2, 1), (np.inf, 2), (1, np.nan), ("a", 2), (1, "b")],
    )
    def test_invalid_parameters(self, a, b):
        with pytest.raises((TypeError, ValueError)):
            UniformDistribution(a, b)

    def test_reference_moments(self):
        dist = UniformDistribution(2, 5)
        assert dist.mean() == pytest.approx(3.5)
        assert dist.var() == pytest.approx(0.75)
        assert dist.skew() == pytest.approx(0)
        assert dist.kurt() == pytest.approx(-1.2)

    def test_transform_and_fix_moments(self):
        dist = UniformDistribution(2, 5)
        fixed = dist.fix_moments(mean=10, var=4)
        assert fixed.mean() == pytest.approx(10)
        assert fixed.var() == pytest.approx(4)

    def test_fix_bounds(self):
        fixed = UniformDistribution(0, 1).fix_bounds([-2, 3])
        assert fixed == UniformDistribution(-2, 3)

    def test_gpc_helpers(self):
        dist = UniformDistribution(-1, 1)
        assert dist.gpc_dist() == UniformDistribution(-1, 1)
        assert isinstance(dist.gpc_polysys(), LegendrePolynomials)

    def test_inequality(self):
        assert UniformDistribution(0, 1) != UniformDistribution(0, 2)
        assert UniformDistribution(0, 1) != NormalDistribution(0, 1)
