"""Tests for the Variable class."""

import numpy as np
import pytest

from uncertain_variables.distributions import (
    NormalDistribution,
    UniformDistribution,
)
from uncertain_variables.variable import Variable


@pytest.fixture
def variable():
    return Variable("temperature", NormalDistribution(10, 2), unit="K")


def test_init_and_repr(variable):
    assert variable.name == "temperature"
    assert variable.unit == "K"
    assert repr(variable) == "Variable(temperature, N(10.00, 2.00), K)"


@pytest.mark.parametrize("name", [None, 1, object()])
def test_init_rejects_non_string_name(name):
    with pytest.raises(TypeError, match="name"):
        Variable(name, NormalDistribution())


@pytest.mark.parametrize("unit", [1, object()])
def test_init_rejects_non_string_unit(unit):
    with pytest.raises(TypeError, match="unit"):
        Variable("x", NormalDistribution(), unit=unit)


@pytest.mark.parametrize("dist", [None, 1, object(), UniformDistribution()])
def test_init_rejects_wrong_distribution(dist):
    if isinstance(dist, UniformDistribution):
        assert Variable("x", dist).dist is dist
    else:
        with pytest.raises(TypeError, match="dist"):
            Variable("x", dist)


def test_equality_and_copy(variable):
    assert variable == Variable("temperature", NormalDistribution(10, 2), unit="K")
    assert variable != Variable("temperature", NormalDistribution(11, 2), unit="K")
    assert variable != object()

    copied = variable.copy()
    copied.rename("copy")
    assert copied is not variable
    assert copied.name == "copy"
    assert variable.name == "temperature"


def test_distribution_metadata_and_moments(variable):
    assert variable.get_dist_type() == "norm"
    assert variable.get_dist_params() == {"mu": 10, "sigma": 2}
    assert variable.mean() == pytest.approx(10)
    assert variable.var() == pytest.approx(4)
    assert variable.skew() == pytest.approx(0)
    assert variable.kurt() == pytest.approx(0)
    assert variable.moments() == {
        "mean": 10,
        "variance": 4,
        "skewness": 0,
        "kurtosis": 0,
    }


def test_probability_methods_delegate_to_distribution(variable):
    points = np.array([6.0, 10.0, 14.0])
    probabilities = np.array([0.1, 0.5, 0.9])

    np.testing.assert_allclose(variable.pdf(points), variable.dist.pdf(points))
    np.testing.assert_allclose(variable.logpdf(points), variable.dist.logpdf(points))
    np.testing.assert_allclose(variable.cdf(points), variable.dist.cdf(points))
    np.testing.assert_allclose(variable.ppf(probabilities), variable.dist.ppf(probabilities))


@pytest.mark.parametrize("method", ["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"])
def test_sample_shape_reproducibility_and_methods(variable, method):
    samples = variable.sample(20, method=method, seed=42)
    repeated = variable.sample(20, method=method, seed=42)

    assert np.asarray(samples).shape == (20,)
    np.testing.assert_array_equal(samples, repeated)


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_sample_rejects_invalid_count(variable, n):
    with pytest.raises((TypeError, ValueError)):
        variable.sample(n)


def test_transform_fix_moments_and_bounds(variable):
    transformed = variable.transform(shift=3, scale=2)
    assert isinstance(transformed, NormalDistribution)
    assert transformed.mean() == pytest.approx(23)
    assert transformed.var() == pytest.approx(16)
    assert variable.mean() == pytest.approx(10)

    fixed = variable.fix_moments(mean=5, var=9)
    assert fixed.mean() == pytest.approx(5)
    assert fixed.var() == pytest.approx(9)


def test_germ_and_bounds_helpers(variable):
    np.testing.assert_allclose(
        variable.germ_to_stdnor(variable.stdnor_to_germ([-1.0, 0.0, 1.0])),
        [-1.0, 0.0, 1.0],
    )

    bounds = variable.get_bounds(delta=0)
    assert bounds[0] == pytest.approx(-np.inf)
    assert bounds[1] == pytest.approx(np.inf)
