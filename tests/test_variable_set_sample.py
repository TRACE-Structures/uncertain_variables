"""Sampling tests for VariableSet."""

import numpy as np
import pytest

from uncertain_variables.distributions import UniformDistribution
from uncertain_variables.variable import Variable
from uncertain_variables.variable_set import VariableSet


@pytest.fixture
def variable_set():
    return VariableSet(
        [
            Variable("x", UniformDistribution(0, 1)),
            Variable("y", UniformDistribution(2, 4)),
        ]
    )


@pytest.mark.parametrize("method", ["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"])
def test_sample_shape_reproducibility_and_bounds(variable_set, method):
    first = variable_set.sample(16, method=method, seed=123)
    second = variable_set.sample(16, method=method, seed=123)

    assert first.shape == (2, 16)
    np.testing.assert_array_equal(first, second)
    assert np.all((first[0] >= 0) & (first[0] <= 1))
    assert np.all((first[1] >= 2) & (first[1] <= 4))


@pytest.mark.parametrize("calc_second_order", [False, True])
def test_saltelli_shape(variable_set, calc_second_order):
    samples = variable_set.sample_saltelli(
        8,
        calc_second_order=calc_second_order,
        seed=123,
    )

    assert samples.shape[1] == 2
    assert samples.shape[0] > 8
    assert np.all((samples[:, 0] >= 0) & (samples[:, 0] <= 1))
    assert np.all((samples[:, 1] >= 2) & (samples[:, 1] <= 4))
