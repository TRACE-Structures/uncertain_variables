"""Tests for VariableSet construction and collection operations."""

import numpy as np
import pytest

from uncertain_variables.distributions import (
    NormalDistribution,
    UniformDistribution,
)
from uncertain_variables.variable import Variable
from uncertain_variables.variable_set import VariableSet


@pytest.fixture
def variable_set():
    return VariableSet(
        [
            Variable("x", UniformDistribution(0, 10)),
            Variable("y", UniformDistribution(0, 2)),
        ]
    )


def test_init_repr_iteration_and_contains(variable_set):
    assert len(variable_set) == 2
    assert variable_set.get_variable_names() == ["x", "y"]
    assert repr(variable_set) == "VariableSet(variables=['x', 'y'])"
    assert list(variable_set) == list(variable_set.get_variables().values())
    assert Variable("x", UniformDistribution(0, 10)) in variable_set


def test_init_validates_items_and_duplicate_names():
    with pytest.raises(TypeError, match="Variable"):
        VariableSet([object()])

    with pytest.raises(KeyError, match="already exists"):
        VariableSet(
            [
                Variable("x", UniformDistribution()),
                Variable("x", NormalDistribution()),
            ]
        )


def test_add_remove_update_and_rename(variable_set):
    variable_set.add(Variable("z", NormalDistribution()))
    assert variable_set.get_variable_names() == ["x", "y", "z"]

    variable_set.update([Variable("x", NormalDistribution())])
    assert variable_set.variables["x"].dist == NormalDistribution()

    variable_set.rename({"y": "second"})
    assert variable_set.get_variable_names() == ["x", "z", "second"]

    variable_set.remove("z")
    assert variable_set.get_variable_names() == ["x", "second"]


def test_collection_mutation_validates_inputs(variable_set):
    with pytest.raises(TypeError, match="Variable"):
        variable_set.add(object())
    with pytest.raises(KeyError, match="already exists"):
        variable_set.add(Variable("x", UniformDistribution()))
    with pytest.raises(KeyError, match="not found"):
        variable_set.remove("missing")
    with pytest.raises(KeyError, match="not found"):
        variable_set.rename({"missing": "new"})


def test_distribution_metadata_and_moment_methods(variable_set):
    assert variable_set.get_dist_types() == {"x": "unif", "y": "unif"}
    assert variable_set.get_dist_params() == {
        "x": {"a": 0, "b": 10},
        "y": {"a": 0, "b": 2},
    }
    assert variable_set.mean() == {"x": pytest.approx(5), "y": pytest.approx(1)}
    assert variable_set.var() == {"x": pytest.approx(100 / 12), "y": pytest.approx(1 / 3)}
    assert variable_set.moments()["x"]["mean"] == pytest.approx(5)


def test_pdf_logpdf_cdf_and_ppf_shape(variable_set):
    points = np.array([[5.0, 1.0], [1.0, 1.0]])

    assert variable_set.pdf(points).shape == (1, 2)
    assert variable_set.pdf(points, marginal=True).shape == (2, 2)
    assert variable_set.logpdf(points).shape == (1, 2)
    assert variable_set.cdf(points).shape == (1, 2)

    probabilities = np.array([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]])
    quantiles = variable_set.ppf(probabilities)
    np.testing.assert_allclose(quantiles, [[0, 5, 10], [0, 1, 2]])


@pytest.mark.parametrize("method_name", ["pdf", "logpdf", "cdf", "ppf"])
def test_matrix_methods_validate_shape(variable_set, method_name):
    method = getattr(variable_set, method_name)
    with pytest.raises(ValueError, match="shape"):
        method(np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="shape"):
        method(np.ones((1, 2)))


def test_select_without_filter_and_copy(variable_set):
    selected = variable_set.select(["y", "x"])
    assert selected.get_variable_names() == ["y", "x"]

    remaining = variable_set.without(["x"])
    assert remaining.get_variable_names() == ["y"]

    remaining_by_index = variable_set.without([1], by="index")
    assert remaining_by_index.get_variable_names() == ["x"]

    filtered = variable_set.filter(lambda variable: variable.name == "x")
    assert filtered.get_variable_names() == ["x"]

    copied = variable_set.copy()
    copied.variables["x"].dist = UniformDistribution(-1, 1)
    assert variable_set.variables["x"].dist == UniformDistribution(0, 10)


def test_select_and_without_validate_names_and_indices(variable_set):
    with pytest.raises(KeyError, match="not found"):
        variable_set.select(["missing"])
    with pytest.raises(IndexError, match="range"):
        variable_set.select([2], by="index")
    with pytest.raises(ValueError, match="name"):
        variable_set.select(["x"], by="unknown")
