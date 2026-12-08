from __future__ import annotations

import pint 
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .distributions.Distribution import Distribution


class Variable:
    """
    Random variable for uncertainty quantification.

    Attributes
    ----------
    name : str
        Name of the variable.
    dist : Distribution object or None
        Distribution of the variable.
    unit : str or None, default is None
        Unit of the variable, or None if no unit is specified.
    """
        
    def __init__(
        self,
        name: str,
        dist: Distribution,
        unit: str | None = None,
    ) -> None:
        """
        Initialize a Variable object with 'name', 'dist', and optional 'unit' parameter.
        """
        if not isinstance(name, str):
            raise TypeError("Parameter 'name' must be a string")
        
        if not isinstance(dist, Distribution):
            raise TypeError("Parameter 'dist' must be an instance of Distribution")
        
        if unit is not None and not isinstance(unit, str):
            raise TypeError("Parameter 'unit' must be a string or None")
        
        self.name = name
        self.dist = dist
        self.unit = unit

    def __repr__(self) -> str:
        """ 
        Returns the string representation of the Variable object.
        
        Returns
        -------
        repr_string : str
            String representation of the Variable object.
        """
        return  "Variable({}, {}, {})".format(self.name, self.dist, self.unit)

    def __eq__(self, other) -> bool:
        """ 
        Check if two Variable objects are equal.

        Parameters
        ----------
        other : Variable
            Another Variable object to compare with.

        Returns
        -------
        is_equal : bool
            True if the two Variable objects are equal, False otherwise.
        """
        if not isinstance(other, Variable):
            return False
        
        return (
            self.name == other.name and
            self.unit == other.unit and
            self.dist == other.dist
        )

    def get_dist_type(self) -> str:
        """ 
        Return the type of the variable's distribution.

        Returns
        -------
        var_type : str
            The name identifying the variable's distribution.
        """
        return self.dist.get_dist_type()

    def get_dist_params(self) -> dict[str, np.float64]:
        """
        Return the parameters of the variable's distribution.

        Returns
        -------
        var_params : dict[str, np.float64]
            Parameters of the variable's distribution.
        """
        return self.dist.get_dist_params()
    
    def pdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the probability density function of the variable's distribution, evaluated at x.

        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the PDF.

        Returns
        -------
        y : NDArray[np.float64]
            Probability density function values evaluated at x.
        """
        return self.dist.pdf(x)

    def logpdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """
        Return the log of the probability density function of the variable's distribution, evaluated at x.

        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the log PDF.

        Returns
        -------
        y : NDArray[np.float64]
            Log probability density function values evaluated at x.
        """
        return self.dist.logpdf(x)

    def cdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """
        Return the cumulative distribution function of the variable's distribution, evaluated at x.

        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the CDF.

        Returns
        -------
        y : NDArray[np.float64]
            Cumulative distribution function values evaluated at x.
        """
        return self.dist.cdf(x)
    
    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the percentage point function (inverse of CDF) of the variable's distribution, evaluated at y.

        Parameters
        ----------
        y : ArrayLike
            Points at which to evaluate the PPF.

        Returns
        -------
        x : NDArray[np.float64]
            Percent point function values evaluated at y.
        """
        return self.dist.ppf(y)
        
    def mean(self) -> np.float64:
        """
        Return mean value of the variable's distribution.

        Returns
        -------
        mean : np.float64
            Mean of the variable's distribution.
        """
        return self.dist.mean()
    
    def var(self) -> np.float64:
        """
        Return variance of the variable's distribution.

        Returns
        -------
        var : np.float64
            Variance of the variable's distribution.
        """
        return self.dist.var()
    
    def skew(self) -> np.float64:
        """
        Return skewness of the variable's distribution.

        Returns
        -------
        skew : np.float64
            Skewness of the variable's distribution.
        """
        return self.dist.skew()
    
    def kurt(self) -> np.float64:
        """
        Return kurtosis of the variable's distribution.

        Returns
        -------
        kurt : np.float64
            Kurtosis of the variable's distribution.
        """
        return self.dist.kurt()
    
    def moments(self) -> dict[str, np.float64]:
        """ 
        Return the moments of the variable's distribution.

        Returns
        -------
        moments : dict[str, np.float64]
            Dictionary containing the mean, variance, skewness, and kurtosis of the distribution.
        """
        return self.dist.moments()

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Return n samples from the variable's distribution.
        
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
            Generated samples from the variable's distribution.
        """
        return self.dist.sample(n, method=method, seed=seed)

    def transform(
        self,
        shift: float = 0,
        scale: float = 1,
    ) -> Distribution:
        """ 
        Return a translated and scaled version of the variable's distribution.

        The transformation is defined as

        Y = scale * X + shift,

        where X is the original random variable.
    
        Parameters
        ----------
        shift : float, default is 0
            Shift to apply to the distribution.
        scale : float, default is 1
            Positive scale factor to apply to the distribution.
        
        Returns
        -------
        new_dist : Distribution
            Translated and scaled version of the variable's distribution.
        """
        return self.dist.transform(shift=shift, scale=scale)

    def get_shift(self) -> np.float64:
        """
        Return the shift of the variable's distribution.

        Returns
        -------
        shift : np.float64
            Shift of the variable's distribution.
        """
        return self.dist.get_shift()

    def get_scale(self) -> np.float64:
        """
        Return the scale of the variable's distribution.

        Returns
        -------
        scale : np.float64
            Scale of the variable's distribution.
        """
        return self.dist.get_scale()

    def fix_moments(
        self,
        mean: float,
        var: float,
        loc: float | None = None,
        scale: float | None = None,
    ) -> Distribution:
        """ 
        Fix the variable's distribution to have the specified mean, variance, location, and scale.

        Parameters
        ----------
        mean : float
            Desired mean of the variable's distribution.  
        var : float
            Desired positive variance of the variable's distribution.
        loc : float or None, default is None
            Desired location parameter of the variable's distribution, distribution specific. 
        scale : float or None, default is None
            Desired scale parameter of the variable's distribution, distribution specific.

        Returns
        -------
        new_dist : Distribution
            Variable's distribution with the specified mean and variance.
        """
        if loc is None and scale is None:
            new_dist = self.dist.fix_moments(mean=mean, var=var)
        elif loc is not None and scale is None:
            new_dist = self.dist.fix_moments(mean=mean, var=var, loc=loc)
        elif scale is not None and loc is None:
            new_dist = self.dist.fix_moments(mean=mean, var=var, scale=scale)
        else:
            new_dist = self.dist.fix_moments(mean=mean, var=var, loc=loc, scale=scale)

        return new_dist

    def get_bounds(self, delta: float = 0, tail: Literal["lower", "upper", "both"] | None = None) -> tuple[np.float64, np.float64]:
        """
        Return the bounds of the variable's distribution.
            
        Parameters
        ----------
        delta : float, default is 0
            Small probability to define the bounds.
        tail : Literal["lower", "upper", "both"] or None, default is None
            Tail(s) from which to exclude probability mass. If "both",
            delta is excluded from each tail.
        
        Returns
        -------
        bounds : tuple[np.float64, np.float64]
            Bounds of the distribution as [lower_bound, upper_bound].
        """
        return self.dist.get_bounds(delta=delta, tail=tail)

    def fix_bounds(
        self,
        new_min: float | None,
        new_max: float | None,
        q0: float | None = 0,
        q1: float | None = 1,
    ) -> Distribution:
        """
        Fix the variable's distribution to have specified bounds.
        
        Parameters
        ----------
        new_min : float or None
            Desired minimum of the variable's distribution.
        new_max : float or None
            Desired maximum of the variable's distribution.
        q0 : float or None, default is 0
            Quantile corresponding to the minimum (default is 0).
        q1 : float or None, default is 1
            Quantile corresponding to the maximum (default is 1).
            
        Returns
        -------
        new_dist : Distribution
            Distribution object with the specified bounds.
        """
        return (
            self.dist.fix_bounds(
                new_min=new_min,
                new_max=new_max,
                q0=q0,
                q1=q1
            )
        )
    
    def get_gpc_dist(self) -> Distribution:
        """
        Return the GPC germ distribution for the variable's distribution.

        Returns
        -------
        dist : Distribution 
            GPC germ distribution of the variable's distribution.
        """
        return self.dist.gpc_dist()

    def get_gpc_polysys(self, orthonormal: bool =True) -> "PolynomialSystem":
        """ 
        Return the GPC polynomial system for the variable's distribution.

        Parameters
        ----------
        orthonormal : bool
            Flag indicating whether to return the orthonormal polynomial system.

        Returns
        -------
        polysys : "PolynomialSystem"
            GPC polynomial system of the variable's distribution.
        
        Raises
        ------
        ValueError
            If no polynomial system exists for the variable's distribution.
        """
        return self.dist.gpc_polysys(orthonormal=orthonormal)

    def stdnor_to_germ(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Convert from standard normal space to germ space of the variable's distribution.
        
        Parameters
        ----------
        x : ArrayLike
            Points in standard normal space.
            
        Returns
        -------
        y : NDArray[np.float64]
            Points in germ space.
        """ 
        return self.dist.stdnor_to_germ(x)

    def germ_to_stdnor(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Convert from germ space of the variable's distribution to standard normal space.
        
        Parameters
        ----------
        y : ArrayLike
            Points in germ space.
            
        Returns
        -------
        x : NDArray[np.float64]
            Points in standard normal space.
        """
        return self.dist.germ_to_stdnor(y)

    def germ_to_dist(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Convert from germ space of the variable's distribution to distribution space.
            
        Parameters
        ----------
        y : ArrayLike
            Points in germ space.
                
        Returns
        -------
        x : NDArray[np.float64]
            Points in distribution space.
        """
        return self.dist.germ_to_dist(y)

    def dist_to_germ(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Convert from distribution space of the variable's distribution to germ space.

        Parameters
        ----------
        x : ArrayLike
            Points in distribution space.
            
        Returns
        -------
        y : NDArray[np.float64]
            Points in germ space.
        """
        return self.dist.dist_to_germ(x)

    def rename(self, new_name: str) -> None:
        """
        Rename the variable.

        Parameters
        ----------
        new_name : str
            New name for the variable.
        """
        self.name = new_name

    def add_unit(self, unit: str) -> None:
        """ 
        Add a unit to the variable if it doesn't have one.

        Parameters
        ----------
        unit : str
            Unit to be added.

        Raises
        ------
        ValueError
            If the variable already has a unit.
        """
        ...
    
    def convert_to(
        self,
        from_unit: str,
        to_unit: str,
    ) -> None:
        """ 
        Convert the distribution parameters from one unit to another in place.

        Parameters
        ----------
        from_unit : str
            Current unit of the distribution parameters. (e.g., 'm', 'cm', 'inch')
        to_unit : str
            Target unit of the distribution parameters.

        Raises
        ------
        pint.DimensionalityError
            If the source and target units are incompatible.
        """
        ...

    def copy(self):
        """ 
        Create a deep copy of the Variable object.

        Returns
        -------
        copy_var : Variable
            A new Variable instance with the same attributes as the current Variable.
        """
        new_var = Variable(name=self.name, dist=self.dist.copy(), unit=self.unit)
        return new_var
