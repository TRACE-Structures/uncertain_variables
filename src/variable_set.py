from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from SALib.sample import sobol

from .distributions.distribution import Distribution
from .polysys.polynomial_system import PolynomialSystem
from .variable import Variable


class VariableSet:
    """ 
    Set of random variables for uncertainty quantification.
        
    Attributes
    ----------
    variables : Iterable[Variable] or None, default is None
        Iterable of Variable objects to initialize the VariableSet with.
    """
        
    def __init__(self, variables: Iterable[Variable] | None = None) -> None:
        """
        Initialize a VariableSet object.
        """
        if variables is not None and not isinstance(variables, Iterable):
            raise TypeError("Parameter 'variables' must be an iterable of Variable objects.")
        
        if variables is not None:
            variables = list(variables)
            for variable in variables:
                if not isinstance(variable, Variable):
                    raise TypeError("All elements in 'variables' must be instances of Variable.")

        self.variables = {}
        if variables is not None:
            for variable in variables:
                self.add(variable)

    def __repr__(self) -> str:
        """
        Returns the string representation of the VariableSet object.
        
        Returns
        -------
        repr_string : str
            String representation of the VariableSet object.
        """
        return f"VariableSet(variables={list(self.get_variable_names())})"

    def __eq__(self, other: VariableSet) -> bool:
        """
        Check if two VariableSet objects are equal.

        Parameters
        ----------
        other : VariableSet
            Another VariableSet object to compare with.

        Returns
        -------
        is_equal : bool
            True if the two VariableSet objects are equal, False otherwise.
        """
        if not isinstance(other, VariableSet):
            return False
        
        return self.variables == other.variables

    def __len__(self) -> int:
        """
        Returns the number of variables in the VariableSet.

        Returns
        -------
        num_variables : int
            The number of variables in the VariableSet.
        """
        return len(self.variables)

    def __contains__(self, variable: Variable) -> bool:
        """
        Check if a variable with the given name exists in the VariableSet.

        Parameters
        ----------
        variable : Variable
            The Variable object to check for existence.

        Returns
        -------
        exists : bool
            True if the variable exists in the VariableSet, False otherwise.
        """
        if not isinstance(variable, Variable):
            raise TypeError("Parameter 'variable' must be an instance of Variable.")

        return self.variables.get(variable.name) == variable

    def __iter__(self) -> Iterator[Variable]:
        """
        Returns an iterator over the variables in the VariableSet.

        Returns
        -------
        iterator : iterator
            An iterator over the variables in the VariableSet.
        """
        return iter(self.variables.values())

    def add(self, variable: Variable) -> None:
        """ 
        Add a new Variable to the VariableSet.

        Parameters
        ----------
        variable : Variable 
            The Variable object to be added to the VariableSet.
        """
        if not isinstance(variable, Variable):
            raise TypeError("Parameter 'variable' must be an instance of Variable.")
        
        if variable.name in self.variables:
            raise KeyError(f"Variable name {variable.name} already exists in VariableSet. Try to rename the variable before adding it.")

        self.variables[variable.name] = variable

    def remove(self, variable_name: str) -> None:
        """
        Remove a variable by name.

        Parameters
        ----------
        variable_name : str
            The name of the variable to be removed from the VariableSet.
        """
        if variable_name not in self.variables:
            raise KeyError(f"Variable name {variable_name} not found in VariableSet")

        del self.variables[variable_name]

    def update(self, variables: Variable | VariableSet | Iterable[Variable]) -> None:
        """ 
        Add or replace variables from another VariableSet or dictionary.

        Parameters
        ----------
        variables : Variable, VariableSet or Iterable[Variable]
            The source of variables to add or replace in the current VariableSet by name.
        """
        if isinstance(variables, Variable):
            self.variables[variables.name] = variables
        elif isinstance(variables, VariableSet):
            for variable in variables:
                self.variables[variable.name] = variable
        elif isinstance(variables, Iterable):
            for variable in variables:
                if not isinstance(variable, Variable):
                    raise TypeError("All elements in the parameter 'variables' sequence must be instances of Variable.")
                self.variables[variable.name] = variable
        else:
            raise TypeError("Parameter 'variables' must be an instance of Variable, VariableSet or Iterable[Variable].")
    
    def filter(self, condition: Callable) -> VariableSet:
        """ 
        Create a new VariableSet containing only the variables that satisfy the given condition.

        Parameters
        ----------
        condition: Callable
            A function that takes a variable as input and returns True if the variable should be included.
            
        Returns
        -------
        new_varset: VariableSet
            New VariableSet containing only the variables that satisfy the condition.
        """
        new_variables = {}
        for name, variable in self.variables.items():
            if condition(variable):
                new_variables[name] = variable.copy()
                
        return VariableSet(variables=new_variables.values())

    def select(self, variables: Iterable[str | int], by: str = "name") -> VariableSet:
        """
        Create a new VariableSet containing only the specified variables.

        Parameters
        ----------
        variables: Iterable[str | int]
            List of variable names or indices to include in the new VariableSet.
        by: str, Literal["name", "index"], default is "name"
            Specify whether to select by "name" or "index". Default is "name".
            
        Returns
        -------
        new_variable_set: VariableSet
            New VariableSet containing only the specified variables.
        """
        if not isinstance(variables, Iterable):
            raise TypeError("Parameter 'variables' must be an iterable.")
        variables = list(variables)
        
        if by not in ("name", "index"):
            raise ValueError("Parameter 'by' must be either 'name' or 'index'.")

        if by == "name":
            if not all(isinstance(v, str) for v in variables):
                raise TypeError("All elements of the parameter 'variables' must be strings when selecting by name.")
            if not all(v in self.variables for v in variables):
                missing = [v for v in variables if v not in self.variables]
                raise KeyError(f"Variables not found in VariableSet: {missing}.")
            names = variables

        elif by == "index":
            if not all(isinstance(v, (int, np.integer)) for v in variables):
                raise TypeError("All elements of the parameter 'variables' must be integers when selecting by index.")
            if not all(0 <= v < len(self.variables) for v in variables):
                out_of_range = [v for v in variables if v < 0 or v >= len(self.variables)]
                raise IndexError(f"Indices out of range: {out_of_range}.")
            names = [list(self.variables.keys())[v] for v in variables]
            
        new_variables = {}
        for name in names:
            new_variables[name] = self.variables[name].copy()

        return VariableSet(variables=new_variables.values())

    def without(self, variables: Iterable[str | int], by: str = "name") -> VariableSet:
        """
        Create a new VariableSet excluding the specified variables.

        Parameters
        ----------
        variables: Iterable[str | int]
            List of variable names or indices to exclude from the new VariableSet.
        by: str, Literal["name", "index"], default is "name"
            Specify whether to exclude by "name" or "index". Default is "name".
            
        Returns
        -------
        new_variable_set: VariableSet
            New VariableSet excluding the specified variables.
        """
        if not isinstance(variables, Iterable):
            raise TypeError("Parameter 'variables' must be an iterable.")
        variables = list(variables)

        if by not in ("name", "index"):
            raise ValueError("Parameter 'by' must be either 'name' or 'index'.")

        if by == "name":
            if not all(isinstance(v, str) for v in variables):
                raise TypeError("All elements of the parameter 'variables' must be strings when selecting by name.")
            if not all(v in self.variables for v in variables):
                missing = [v for v in variables if v not in self.variables]
                raise KeyError(f"Variables not found in VariableSet: {missing}.")
            names = [name for name in self.variables if name not in variables]

        if by == "index":
            if not all(isinstance(v, (int, np.integer)) for v in variables):
                raise TypeError("All elements of the parameter 'variables' must be integers when selecting by index.")
            if not all(0 <= v < len(self.variables) for v in variables):
                out_of_range = [v for v in variables if v < 0 or v >= len(self.variables)]
                raise IndexError(f"Indices out of range: {out_of_range}.")
            names = [name for i, name in enumerate(self.variables) if i not in variables]

        new_variables = {}
        for name in names:
            new_variables[name] = self.variables[name].copy()

        return VariableSet(variables=new_variables.values())

    def rename(self, name_dict: dict[str, str]) -> None:
        """ 
        Rename a variable or variables in the VariableSet.
    
        Parameters
        ----------
        name_dict : dict[str, str]
            A dictionary mapping current variable names (keys) to new variable names (values).

        Raises
        ------
        KeyError
            If the variable with old_name is not found in the VariableSet.
        ValueError
            If a variable with new_name already exists in the VariableSet.
        """
        for old_name, new_name in name_dict.items():
            if old_name not in self.variables:
                raise KeyError(f"Variable name {old_name} not found in VariableSet.")
            if new_name in self.variables:
                raise ValueError(f"Variable name {new_name} already exists in VariableSet.")

        for old_name, new_name in name_dict.items():
            var = self.variables.pop(old_name)
            var.rename(new_name)
            self.variables[new_name] = var

    def get_variable_names(self) -> list[str]:
        """
        Get the names of Variables in the VariableSet.
        
        Returns
        -------
        variable_names: list[str]
            An array of variable names in the VariableSet.
        """
        return list(self.variables.keys())

    def get_variables(self) -> dict[str, Variable]:
        """
        Get the Variables in the VariableSet.
        
        Returns
        -------
        variables: dict[str, Variable]
            Dictionary of variable names and their corresponding Variable objects.
        """
        return self.variables.copy()

    def get_dist_types(self) -> dict[str, str]:
        """ 
        Get the distribution types for all variables in the VariableSet.

        Returns
        -------
        dist_types: dict[str, str]
            A dictionary of distribution types for each variable in the VariableSet,
            where keys are variable names and values are distribution types.
        """
        return {name: var.get_dist_type() for name, var in self.variables.items()}

    def get_dist_params(self) -> dict[str, dict]:
        """
        Get the distribution parameters for the variables in the VariableSet.

        Returns
        -------
        dist_params: dict[str, dict]
            A dictionary of distribution parameters for each variable in the VariableSet,
            where keys are variable names and values are dictionaries of distribution parameters.
        """
        return {name: var.get_dist_params() for name, var in self.variables.items()}

    def pdf(self, x: ArrayLike, marginal: bool = False) -> NDArray[np.float64]:
        """
        Return the probability density function of all variables in the VariableSet, evaluated at x,
        assuming that the variables are independent.

        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the PDFs of the variables, with shape (num_variables, num_points).
        marginal : bool, default is False
            If True, return the marginal PDFs for each variable, otherwise return the joint PDF.

        Returns
        -------
        y : NDArray[np.float64]
            Array of PDF values at the given points.
            Shape is (1, num_points) if marginal is False, otherwise (num_variables, num_points).
        """
        if not isinstance(marginal, (bool, np.bool_)):
            raise TypeError("Parameter 'marginal' must be a boolean.")

        if np.isscalar(x):
            x = [[x]]
        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")
        if x.dtype.kind not in "iuf":
            raise ValueError("Input points 'x' must contain real numbers.")

        x = x.astype(np.float64, copy=False)

        m, n = x.shape
        if m != len(self.variables):
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")

        variables = self.variables
        if marginal:
            y = np.ones([m, n])
            for i, dist in enumerate(variables.values()):
                y[i, :] = dist.pdf(x[i])
        else:
            y = np.ones([1, n])
            for i, dist in enumerate(variables.values()):
                y = y * dist.pdf(x[i])
        return y

    def logpdf(self, x: ArrayLike, marginal: bool = False) -> NDArray[np.float64]:
        """
        Return the log probability density function of all variables in the VariableSet, evaluated at x,
        assuming that the variables are independent.

        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the PDFs of the variables, with shape (num_variables, num_points).
        marginal : bool, default is False
            If True, return the marginal logpdf for each variable, otherwise return the joint log PDF.

        Returns
        -------
        y : NDArray[np.float64]
            Array of log PDF values at the given points.
            Shape is (1, num_points) if marginal is False, otherwise (num_variables, num_points).
        """
        if not isinstance(marginal, (bool, np.bool_)):
            raise TypeError("Parameter 'marginal' must be a boolean.")

        if np.isscalar(x):
            x = [[x]]
        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")
        if x.dtype.kind not in "iuf":
            raise ValueError("Input points 'x' must contain real numbers.")

        x = x.astype(np.float64, copy=False)

        m, n = x.shape
        if m != len(self.variables):
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")

        variables = self.variables
        if marginal:
            y = np.empty((m, n))
            for i, variable in enumerate(variables.values()):
                y[i, :] = variable.logpdf(x[i])
        else:
            y = np.zeros((1, n))
            for i, variable in enumerate(variables.values()):
                y[0, :] += variable.logpdf(x[i])
        return y

    def cdf(self, x: ArrayLike, marginal: bool = False) -> NDArray[np.float64]:
        """
        Return the cumulative distribution function of all variables in the VariableSet, evaluated at x,
        assuming that the variables are independent.

        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the CDFs of the variables, with shape (num_variables, num_points).
        marginal : bool, default is False
            If True, return the marginal CDF for each variable, otherwise return the joint CDF.

        Returns
        -------
        y : NDArray[np.float64]
            Array of CDF values at the given points.
            Shape is (1, num_points) if marginal is False, otherwise (num_variables, num_points).
        """
        if not isinstance(marginal, (bool, np.bool_)):
            raise TypeError("Parameter 'marginal' must be a boolean.")

        if np.isscalar(x):
            x = [[x]]
        x = np.asarray(x)

        if x.ndim != 2:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")
        if x.dtype.kind not in "iuf":
            raise ValueError("Input points 'x' must contain real numbers.")

        x = x.astype(np.float64, copy=False)

        m, n = x.shape
        if m != len(self.variables):
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")

        variables = self.variables
        if marginal:
            y = np.empty((m, n))
            for i, variable in enumerate(variables.values()):
                y[i, :] = variable.cdf(x[i])
        
        else:
            y = np.ones([1, n])
            for i, dist in enumerate(variables.values()):
                y = y * dist.cdf(x[i])
        return y

    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """
        Return the percentage point function (inverse of CDF) of all variables in the VariableSet at given probabilities

        Parameters
        ----------
        y : ArrayLike
            Array of probabilities at which to evaluate the PPF. Shape should be (num_variables, num_points).

        Returns
        -------
        x : NDArray[np.float64]
            Array of PPF values at the given probabilities. Shape is (num_variables, num_points).
        """
        if np.isscalar(y):
            y = [[y]]
        y = np.asarray(y)

        if y.ndim != 2:
            raise ValueError("Input probabilities 'y' must have shape (num_variables, num_points).")
        if y.dtype.kind not in "iuf":
            raise ValueError("Input probabilities 'y' must contain real numbers.")

        y = y.astype(np.float64, copy=False)

        m, n = y.shape
        if m != len(self.variables):
            raise ValueError("Input probabilities 'y' must have shape (num_variables, num_points).")

        x = np.empty((m, n))
        for i, variable in enumerate(self.variables.values()):
            x[i, :] = variable.ppf(y[i])
        return x

    def mean(self) -> dict[str, np.float64]:
        """
        Return the mean values of all variables in the VariableSet.

        Returns
        -------
        means : dict[str, np.float64]
            Dictionary of mean values for each variable, where the keys are variable names and the values are the mean values.
        """
        return {name: var.mean() for name, var in self.variables.items()}

    def var(self) -> dict[str, np.float64]:
        """
        Return the variance values of all variables in the VariableSet.

        Returns
        -------
        variances : dict[str, np.float64]
            Dictionary of variance values for each variable, where the keys are variable names and the values are the variance values.
        """
        return {name: var.var() for name, var in self.variables.items()}

    def skew(self) -> dict[str, np.float64]:
        """
        Return the skewness values of all variables in the VariableSet.

        Returns
        -------
        skews : dict[str, np.float64]
            Dictionary of skewness values for each variable, where the keys are variable names and the values are the skewness values.
        """
        return {name: var.skew() for name, var in self.variables.items()}

    def kurt(self) -> dict[str, np.float64]:
        """
        Return the kurtosis values of all variables in the VariableSet.

        Returns
        -------
        kurts : dict[str, np.float64]
            Dictionary of kurtosis values for each variable, where the keys are variable names and the values are the kurtosis values.
        """
        return {name: var.kurt() for name, var in self.variables.items()}

    def moments(self) -> dict[str, dict[str, np.float64]]:
        """
        Return the moments of the all variables' distributions.

        Returns
        -------
        moments : dict[str, dict[str, np.float64]]
            Dictionary of moments for each variable, where the keys are variable names and the values are dictionaries containing the first four central moments (mean, variance, skewness, kurtosis).
        """
        return {name: var.moments() for name, var in self.variables.items()}

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Return n samples from all variables' distributions.
        
        Parameters
        ----------
        n : int
            Number of samples to generate.
        method : Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"], default is "MC"
            Sampling methods are "MC" (Monte Carlo), "QMC_Halton" (Halton sequence),
            "QMC_LHS" (Latin hypercube sampling), and "QMC_Sobol" (Sobol sequence).
        seed : int or None, default is None
            Seed for the random number generator.

        Returns
        -------
        samples : NDArray[np.float64]
            Generated samples from all variables' distributions
            Shape of the returned array is (number of variables, n).
        """
        if not isinstance(n, (int, np.integer)):
            raise TypeError("Parameter 'n' (number of samples) must be an integer.")
        if n <= 0 or not np.isfinite(n):
            raise ValueError("Parameter 'n' (number of samples) must be a positive finite integer.")

        if method not in ["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"]:
            raise ValueError("Invalid sampling method. Method must be one of 'MC', 'QMC_Halton', 'QMC_LHS', 'QMC_Sobol'.")

        if seed is not None and not isinstance(seed, (int, np.integer)):
            raise TypeError("Parameter 'seed' must be an integer or None.")

        m = len(self.variables)

        samples = np.zeros([m, n])
        seeds = (
            np.random.SeedSequence(seed).generate_state(m)
            if seed is not None
            else [None] * m
        )
        for i, var in enumerate(self.variables.values()):
            samples[i, :] = var.sample(n, method=method, seed=seeds[i])
        return samples

    def sample_saltelli(
        self,
        n: int,
        calc_second_order: bool = True,
        scramble: bool = True,
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Generate random samples using the Saltelli sampling method.

        Parameters
        ----------
        n : int
            Number of samples to generate.
        calc_second_order : bool, default is True
            Whether to calculate second-order effects.
        scramble : bool, default is True
            Whether to scramble the Sobol sequence.
        seed : int or None, default is None
            Seed for the random number generator.

        Returns
        -------
        samples : NDArray[np.float64]
            Generated random samples from the variable set using the Saltelli method.
            Shape is (n * (2 * num_variables + 2), len(self.variables)) if calc_second_order is True, (n * num_variables + 2, num_variables) otherwise.
        """
        if not isinstance(n, (int, np.integer)):
            raise TypeError("Parameter 'n' (number of samples) must be an integer.")
        if n <= 0 or not np.isfinite(n):
            raise ValueError("Parameter 'n' (number of samples) must be a positive finite integer.")

        if not isinstance(calc_second_order, (bool, np.bool_)):
            raise TypeError("Parameter 'calc_second_order' must be a boolean.")
        
        if not isinstance(scramble, (bool, np.bool_)):
            raise TypeError("Parameter 'scramble' must be a boolean.")

        if seed is not None and not isinstance(seed, (int, np.integer)):
            raise TypeError("Parameter 'seed' must be an integer or None.")

        problem = {
            "num_vars": len(self.variables),
            "names": self.get_variable_names(),
            "bounds": [[0, 1]] * len(self.variables)
        }

        unit_samples = sobol.sample(
                            problem,
                            n,
                            calc_second_order=calc_second_order,
                            scramble=scramble,
                            seed=seed
                        )
        
        return  self.ppf(unit_samples.T).T

    def get_shifts(self) -> dict[str, np.float64]:
        """
        Return the shifts of all variables in the VariableSet.

        Returns
        -------
        shifts : dict[str, np.float64]
            Dictionary where keys are variable names and values are the shifts for each variable.
        """
        return {name: dist.get_shift() for name, dist in self.variables.items()}

    def get_scales(self) -> dict[str, np.float64]:
        """
        Return the scales of all variables in the VariableSet.

        Returns
        -------
        scales : dict[str, np.float64]
            Dictionary where keys are variable names and values are the scales for each variable.
        """
        return {name: dist.get_scale() for name, dist in self.variables.items()}

    def get_bounds(
        self,
        delta: float = 0,
        tail: Literal["lower", "upper", "both"] | None = None
    ) -> dict[str, tuple[np.float64, np.float64]]:
        """
        Return the bounds of all variables in the VariableSet.

        Parameters
        ----------
        delta : float, default is 0
            Small probability to define the bounds.
        tail : Literal["lower", "upper", "both"] or None, default is None
            Tail(s) from which to exclude probability mass. If "both",
            delta is excluded from each tail.

        Returns
        -------
        bounds : dict[str, tuple[np.float64, np.float64]]
            Dictionary where keys are variable names and values are tuples
            containing the lower and upper bounds for each variable in the VariableSet.
        """
        return {name: dist.get_bounds(delta=delta, tail=tail) for name, dist in self.variables.items()}

    def get_gpc_dists(self) -> dict[str, Distribution]:
        """
        Return the GPC germ distributions of all variables in the VariableSet.

        Returns
        -------
        gpc_dists : dict[str, Distribution]
            Dictionary where keys are variable names and values are the GPC distributions for each variable.
        """
        return {name: dist.get_gpc_dist() for name, dist in self.variables.items()}

    def get_gpc_polysys(self, orthonormal: bool | Iterable[bool] = True) -> dict[str, PolynomialSystem]:
        """
        Return the GPC polynomial system for all variables in the VariableSet.

        Parameters
        ----------
        orthonormal : bool or Iterable[bool], default is True
            Flag indicating whether to return the orthonormal polynomial system. If an Iterable, 
            it should have the same length as the number of variables, specifying the flag 
            for each variable individually.
        Returns
        -------
        polysys : dict[str, "PolynomialSystem"]
            Dictionary where keys are variable names and values are the GPC polynomial systems for each variable.
        """
        if isinstance(orthonormal, (bool, np.bool_)):
            orthonormal = [orthonormal] * len(self.variables)
        elif not isinstance(orthonormal, Iterable):
            raise TypeError("Parameter 'orthonormal' must be a bool or an Iterable of bool.")
        orthonormal = list(orthonormal)
        if len(orthonormal) != len(self.variables):
            raise ValueError("Length of 'orthonormal' Iterable must match the number of variables.")
        if not all(isinstance(flag, (bool, np.bool_)) for flag in orthonormal):
            raise TypeError("All elements of 'orthonormal' Iterable must be bool.")

        return {
            name: dist.get_gpc_polysys(orthonormal=orth) 
            for (name, dist), orth in zip(self.variables.items(), orthonormal)
        }

    def stdnor_to_germ(self, x: ArrayLike) -> NDArray[np.float64]:
        """
        Convert from standard normal space to germ space for all variables in the VariableSet.

        Parameters
        ----------
        x : ArrayLike
            Points in standard normal space to be converted. Shape should be (num_variables, num_points).

        Returns
        -------
        y : NDArray[np.float64]
            Points in germ space corresponding to the input points. Shape is (num_variables, num_points).
        """
        if np.isscalar(x):
            x = np.array([[x]])
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")
        if x.dtype.kind not in "iuf":
            raise TypeError("Input points 'x' must be real numbers.")

        m = len(self.variables)
        n = x.shape[1]
        if not x.shape[0] == m:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")

        y = np.empty((m, n))
        for i, variable in enumerate(self.variables.values()):
            y[i, :] = variable.stdnor_to_germ(x[i])
        return y

    def germ_to_stdnor(self, y: ArrayLike) -> NDArray[np.float64]:
        """
        Convert from germ space to standard normal space for all variables in the VariableSet.

        Parameters
        ----------
        y : ArrayLike
            Points in germ space to be converted. Shape should be (num_variables, num_points).
            
        Returns
        -------
        x : NDArray[np.float64]
            Points in standard normal space. Shape should be (num_variables, num_points).
        """
        if np.isscalar(y):
            y = np.array([[y]])
        y = np.asarray(y)
        if y.ndim != 2:
            raise ValueError("Input points 'y' must have shape (num_variables, num_points).")
        if y.dtype.kind not in "iuf":
            raise TypeError("Input points 'y' must be real numbers.")

        m = len(self.variables)
        n = y.shape[1]
        if not y.shape[0] == m:
            raise ValueError("Input points 'y' must have shape (num_variables, num_points).")

        x = np.empty((m, n))
        for i, variable in enumerate(self.variables.values()):
            x[i, :] = variable.germ_to_stdnor(y[i])
        return x
    
    def germ_to_dist(self, y: ArrayLike) -> NDArray[np.float64]:
        """
        Convert from germ space to distribution space for all variables in the VariableSet.

        Parameters
        ----------
        y : ArrayLike
            Points in germ space to be converted. Shape should be (num_variables, num_points).
            
        Returns
        -------
        x : NDArray[np.float64]
            Points in distribution space. Shape should be (num_variables, num_points).
        """
        if np.isscalar(y):
            y = np.array([[y]])
        y = np.asarray(y)
        if y.ndim != 2:
            raise ValueError("Input points 'y' must have shape (num_variables, num_points).")
        if y.dtype.kind not in "iuf":
            raise TypeError("Input points 'y' must be real numbers.")

        m = len(self.variables)
        n = y.shape[1]
        if not y.shape[0] == m:
            raise ValueError("Input points 'y' must have shape (num_variables, num_points).")
        
        x = np.empty((m, n))
        for i, variable in enumerate(self.variables.values()):
            x[i, :] = variable.germ_to_dist(y[i])
        return x

    def dist_to_germ(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Convert from distribution space to germ space for all variables in the VariableSet.

        Parameters
        ----------
        x : ArrayLike
            Points in distribution space to be converted. Shape should be (num_variables, num_points).
            
        Returns
        -------
        y : NDArray[np.float64]
            Points in germ space. Shape should be (num_variables, num_points).
        """
        if np.isscalar(x):
            x = np.array([[x]])
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")
        if x.dtype.kind not in "iuf":
            raise TypeError("Input points 'x' must be real numbers.")

        m = len(self.variables)
        n = x.shape[1]
        if not x.shape[0] == m:
            raise ValueError("Input points 'x' must have shape (num_variables, num_points).")
        
        y = np.empty((m, n))
        for i, variable in enumerate(self.variables.values()):
            y[i, :] = variable.dist_to_germ(x[i])
        return y

    def copy(self) -> VariableSet:
        """
        Create a deep copy of the VariableSet.

        Returns
        -------
        copy_varset : VariableSet
            A new VariableSet instance with copies of all Variables in the current VariableSet."""

        new_vs = VariableSet(variables={})
        for var in self.variables.values():
            new_vs.add(variable=var.copy())
        return new_vs
