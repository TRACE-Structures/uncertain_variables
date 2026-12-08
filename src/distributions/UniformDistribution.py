from __future__ import annotations

import pint
from typing import Literal
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import uniform
from scipy.stats.qmc import Halton
from scipy.stats.qmc import LatinHypercube as LHS
from scipy.stats.qmc import Sobol    

from .Distribution import Distribution


class UniformDistribution(Distribution):
    """
    Uniform distribution on a finite interval.
    
    Attributes
    ----------
    a : float, default is 0
        Starting point of the interval.
        
    b : float, default is 1
        Endpoint of the interval.
    """
    
    def __init__(
        self,
        a: float = 0,
        b: float = 1,
    ) -> None:
        """ 
        Initialize a uniform distribution on the interval '[a, b]'.
        """
        if not (isinstance(a, (int, float, np.integer, np.floating))):
            raise TypeError("Parameter 'a' must be a numeric value.")
        a = np.float64(a)
        if not np.isfinite(a):
            raise ValueError("Parameter 'a' must be a finite numeric value.")

        if not (isinstance(b, (int, float, np.integer, np.floating))):
            raise TypeError("Parameter 'b' must be a numeric value.")
        b = np.float64(b)
        if not np.isfinite(b):
            raise ValueError("Parameter 'b' must be a finite numeric value.")
        
        if b <= a:
            raise ValueError("Parameter 'b' must be greater than 'a'.")

        self.a = a
        self.b = b
        
        self.scale = b - a

    def __repr__(self) -> str:
        """
        Returns the string representation of the UniformDistribution object.
        
        Returns
        -------
        repr_string : str
            String representation of the UniformDistribution object.
        """
        return "U({:.2f}, {:.2f})".format(self.a, self.b)
    
    def __eq__(self, other: "UniformDistribution") -> bool:        
        """
        Check if two UniformDistribution objects are equal.
        
        Parameters
        ----------
        other : UniformDistribution
            Another UniformDistribution object to compare with.
            
        Returns
        -------
        is_equal : bool
            True if the two UniformDistribution objects are equal, False otherwise.
        """
        if not isinstance(other, UniformDistribution):
            return False
        
        return (
            self.a == other.a and
            self.b == other.b
        )
    
    def get_dist_type(self) -> str:
        """
        Return the type of the distribution.
        
        Returns
        -------
        dist_type : str
            Type of the distribution.
        """
        return "unif"
    
    def get_dist_params(self) -> dict[str, np.float64]:
        """ 
        Return the parameters of the uniform distribution.
        
        Returns
        -------
        params : dict[str, np.float64]
            Distribution parameters {'a': a, 'b': b}, where 'a' is
            the lower bound and 'b' is the upper bound of the distribution.
        """
        return {
            "a": self.a,
            "b": self.b
        }

    def pdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """
        Return the probability density function of the uniform distribution, evaluated at x.
        
        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the PDF.
            
        Returns
        -------
        y : NDArray[np.float64]
            Probability density function values at x.
        """
        if np.isscalar(x):
            x = [x]
        x = np.asarray(x)

        if x.ndim != 1:
            raise ValueError("Input points 'x' must be one-dimensional.")
        if x.dtype.kind not in "iuf":
            raise TypeError("Input points 'x' must be real numbers.")
        x = x.astype(np.float64, copy=False)

        return uniform.pdf(x, loc=self.a, scale=self.scale)

    def cdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """
        Return the cumulative distribution function of the uniform distribution, evaluated at x.
        
        Parameters
        ----------
        x : ArrayLike
            Points at which to evaluate the CDF.

        Returns
        -------
        y : NDArray[np.float64]
            Cumulative distribution function values at x.
        """        
        if np.isscalar(x):
            x = [x]
        x = np.asarray(x)

        if x.ndim != 1:
            raise ValueError("Input points 'x' must be one-dimensional.")
        if x.dtype.kind not in "iuf":
            raise TypeError("Input points 'x' must be real numbers.")
        x = x.astype(np.float64, copy=False)

        return uniform.cdf(x, loc=self.a, scale=self.scale)

    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the percentage point function (inverse of CDF) of the uniform distribution, evaluated at y.
            
        Parameters
        ----------
        y : ArrayLike
            Points at which to evaluate the PPF.
            
        Returns
        -------
        x : NDArray[np.float64]
            Percentage point function values evaluated at y.
        """
        if np.isscalar(y):
            y = [y]
        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("Input points 'y' must be one-dimensional.")
        if y.dtype.kind not in "iuf":
            raise TypeError("Input points 'y' must be real numbers.")
        y = y.astype(np.float64, copy=False)

        return uniform.ppf(y, loc=self.a, scale=self.scale)

    def mean(self) -> np.float64:
        """
        Return the mean of the uniform distribution.
        
        Returns
        -------
        mean : np.float64
            Mean of the uniform distribution.
        """    
        return uniform.mean(loc=self.a, scale=self.scale)

    def var(self) -> np.float64:
        """
        Return the variance of the uniform distribution.

        Returns
        -------
        var : np.float64
            Variance of the uniform distribution.
        """    
        return uniform.var(loc=self.a, scale=self.scale)

    def skew(self) -> np.float64:
        """ 
        Return the skewness of the uniform distribution.

        Returns
        -------
        skew : np.float64
            Skewness of the uniform distribution.
        """    
        return uniform.stats(loc=self.a, scale=self.scale, moments='s')

    def kurt(self) -> np.float64:
        """ 
        Return the excess kurtosis of the uniform distribution.

        Returns
        -------
        kurt : np.float64
            Excess kurtosis of the uniform distribution.
        """    
        return uniform.stats(loc=self.a, scale=self.scale, moments='k')

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Return n samples from the uniform distribution.
        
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
            Generated samples from the uniform distribution.
        """
        if not isinstance(n, (int, np.integer)):
            raise TypeError("Parameter 'n' (number of samples) must be an integer.")
        if n <= 0 or not np.isfinite(n):
            raise ValueError("Parameter 'n' (number of samples) must be a positive finite integer.")

        if method not in ["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"]:
            raise ValueError("Invalid sampling method. Method must be one of 'MC', 'QMC_Halton', 'QMC_LHS', 'QMC_Sobol'.")

        if seed is not None and not isinstance(seed, (int, np.integer)):
            raise TypeError("Parameter 'seed' must be an integer or None.")

        if method == "MC":
            rng = np.random.default_rng(seed)
            y = rng.random(n)
        elif method == "QMC_Halton":
            sampler = Halton(d=1, seed=seed)
            y = sampler.random(n).ravel()
        elif method == "QMC_LHS":
            sampler = LHS(d=1, seed=seed)
            y = sampler.random(n).ravel()
        elif method == "QMC_Sobol":
            sampler = Sobol(d=1, seed=seed)
            y = sampler.random(n).ravel()

        return self.ppf(y)

    def transform(
        self,
        shift: float = 0,
        scale: float = 1,
    ) -> "UniformDistribution":
        """
        Return a translated and scaled uniform distribution.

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
        new_dist : UniformDistribution
            Translated and scaled uniform distribution.
        """
        if not isinstance(shift, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'shift' must be a numeric value.")
        shift = np.float64(shift)
        if not np.isfinite(shift):
            raise ValueError("Parameter 'shift' must be a finite value.")

        if not isinstance(scale, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'scale' must be a numeric value.")
        scale = np.float64(scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Parameter 'scale' must be a finite positive value.")

        new_a = scale * self.a + shift
        new_b = scale * self.b + shift

        return UniformDistribution(a=new_a, b=new_b)

    def get_shift(self) -> np.float64:
        """ 
        Return the starting point of the interval.

        Returns
        -------
        shift : np.float64
            Starting point of the interval.
        """
        return self.a

    def get_scale(self) -> np.float64:
        """ 
        Return the length of the interval.

        Returns
        -------
        scale : np.float64
            Length of the interval.
        """
        return self.scale

    def fix_moments(
        self,
        mean: float = 0.5,
        var: float = 1/12,
    ) -> "UniformDistribution":
        """
        Fix the uniform distribution to have specified mean and variance.
        
        Parameters
        ----------
        mean : float, default is 0.5
            Desired mean of the distribution.
        var : float, default is 1/12
            Desired positive variance of the distribution.
            
        Returns
        -------
        new_dist : UniformDistribution
            Uniform distribution with specified mean and variance.
        """
        if not isinstance(mean, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'mean' must be a numeric value.")
        mean = np.float64(mean)
        if not np.isfinite(mean):
            raise ValueError("Parameter 'mean' must be a finite value.")
        
        if not isinstance(var, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'var' must be a numeric value.")
        var = np.float64(var)
        if not np.isfinite(var) or var <= 0:
            raise ValueError("Parameter 'var' must be a finite positive value.")

        new_a = mean - np.sqrt(3 * var)
        new_b = mean + np.sqrt(3 * var)
        return UniformDistribution(a=new_a, b=new_b)

    def get_bounds(
        self,
        delta: float = 0,
        tail: Literal["lower", "upper", "both"] | None = None,
    ) -> tuple[np.float64, np.float64]:
        """
        Return the bounds of the uniform distribution.

        Parameters
        ----------
        delta : float, default is 0
            Probability mass to exclude from the selected tail(s).
            Must be in [0, 0.5).
        tail : Literal["lower", "upper", "both"] or None, default is None
            Tail(s) from which to exclude probability mass. If "both",
            delta is excluded from each tail.

        Returns
        -------
        tuple[np.float64, np.float64]
            Lower and upper bounds of the distribution.
        """
        if not isinstance(delta, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'delta' must be a numeric value.")
        delta = np.float64(delta)
        if not 0 <= delta < 0.5:
            raise ValueError("Parameter 'delta' must be in [0, 0.5).")

        if tail is not None and tail not in ("lower", "upper", "both"):
            raise ValueError("Parameter 'tail' must be one of 'lower', 'upper', 'both', or None.")

        if tail is None:
            tail = "both"

        if tail == "lower":
            return (self.ppf(delta), self.ppf(1))
        elif tail == "upper":
            return (self.ppf(0), self.ppf(1 - delta))
        else:
            return (self.ppf(delta), self.ppf(1 - delta))
    
    def fix_bounds(self, bounds: Sequence[float]) -> "UniformDistribution":
        """
        Fix the uniform distribution to have specified bounds.

        Parameters
        ----------
        bounds : Sequence[float]
            Lower and upper bounds for the distribution.

        Returns
        -------
        new_dist : UniformDistribution
            UniformDistribution with specified bounds.
        """
        if not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError("Parameter 'bounds' must be a sequence of two numeric values.")
        if not all(isinstance(b, (int, float, np.integer, np.floating)) for b in bounds):
            raise TypeError("All elements of 'bounds' must be numeric values.")
        bounds = np.asarray(bounds, dtype=np.float64)

        if not np.all(np.isfinite(bounds)):
            raise ValueError("All bounds must be finite.")
        
        if bounds[0] >= bounds[1]:
            raise ValueError("Lower bound must be less than upper bound.")

        return UniformDistribution(a=bounds[0], b=bounds[1])

    def gpc_dist(self) -> "UniformDistribution":
        """ 
        Return the GPC germ distribution for the uniform distribution.

        Returns
        -------
        germ_dist : UniformDistribution
            GPC germ distribution.
        """
        return UniformDistribution(a=-1, b=1)

    def gpc_polysys(self, orthonormal: bool = False) -> "LegendrePolynomials":
        """ 
        Return the GPC polynomial system for the uniform distribution.

        Parameters
        ----------
        orthonormal : bool, default is False
            Whether to return an orthonormal polynomial system.

        Returns
        -------
        polysys : LegendrePolynomials
            GPC polynomial system for the uniform distribution.

        Raises
        ------
        ValueError
            If no polynomial system exists for the current distribution.
        """
        if not isinstance(orthonormal, (bool, np.bool_)):
            raise TypeError("Parameter 'orthonormal' must be a boolean value.")
        
        if self.a == -1 and self.b == 1:
            from ..polysys import LegendrePolynomials

            return LegendrePolynomials(orthonormal=orthonormal)
        else: 
            raise ValueError(f"No polynomial system for this distribution ({self})") 

    def convert_to(
        self,
        from_unit: str,
        to_unit: str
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
        ureg = pint.UnitRegistry()
        self.a = ureg.Quantity(self.a, from_unit).to(to_unit).magnitude
        self.b = ureg.Quantity(self.b, from_unit).to(to_unit).magnitude

        self.scale = self.b - self.a

    def copy(self) -> "UniformDistribution":
        """ 
        Create a deep copy of the UniformDistribution.

        Returns
        -------
        copy_dist : UniformDistribution
            A new UniformDistribution instance with the same attributes as the current UniformDistribution.
        """
        return UniformDistribution(a=self.a, b=self.b)
