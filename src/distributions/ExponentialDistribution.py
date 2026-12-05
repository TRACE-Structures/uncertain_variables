import pint
from typing import Literal
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import expon

from .Distribution import Distribution
from .UniformDistribution import UniformDistribution


class ExponentialDistribution(Distribution):
    """
    Exponential probability distribution.

    Attributes
    ----------
    lambda_ : float, default is 1
        Positive rate parameter of the exponential distribution.
    loc : float, default is 0
        Location parameter, starting point of the support.
    """
    
    def __init__(
        self,
        lambda_: float = 1,
        loc: float = 0,
    ) -> None:
        """
        Initialize an exponential distribution with rate parameter 'lambda_' 
        and location parameter 'loc' on the interval '[loc, inf)'.
        """
        if not isinstance(lambda_, (int, float, np.integer, np.floating)):
            raise TypeError("lambda_ must be a number.")
        lambda_ = np.float64(lambda_)
        if lambda_ <= 0:
            raise ValueError("lambda_ must be a positive number.")
        
        if not isinstance(loc, (int, float, np.integer, np.floating)):
            raise TypeError("loc must be a number.")
        loc = np.float64(loc)
        
        self.lambda_ = lambda_
        self.scale = 1 / lambda_
        self.loc = loc

    def __repr__(self) -> str:
        """ 
        Returns the string representation of the ExponentialDistribution object.

        Returns
        -------
        repr_string : str
            String representation of the ExponentialDistribution object.
        """
        return "Exp({:.2f}), loc={:.2f}".format(self.lambda_, self.loc)
    
    def __eq__(self, other: "ExponentialDistribution") -> bool:
        """
        Check if two ExponentialDistribution objects are equal.

        Parameters
        ----------
        other : ExponentialDistribution
            Another ExponentialDistribution object to compare with.

        Returns
        -------
        is_equal : bool
            True if the two ExponentialDistribution objects are equal, False otherwise.
        """
        if not isinstance(other, ExponentialDistribution):
            return False
        
        return (
            self.lambda_ == other.lambda_ and
            self.loc == other.loc
        )
    
    def get_dist_type(self) -> str:
        """
        Return the type of the distribution.

        Returns
        -------
        type_string : str
            Type of the distribution.
        """
        return "exp"
    
    def get_dist_params(self) -> dict[str, np.float64]:
        """
        Return the parameters of the exponential distribution.

        Returns
        -------
        params : dict[str, np.float64]
            Distribution parameters {'lambda_': lambda_, 'loc': loc}, where 'lambda_' is 
            the rate parameter, and 'loc' is the start of the interval.
        """
        return {"lambda_": self.lambda_, "loc": self.loc}

    def pdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the probability density function of the exponential distribution, evaluated at x.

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
    
        return expon.pdf(x, scale=self.scale, loc=self.loc)

    def cdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the cumulative distribution function (CDF) of the exponential distribution, evaluated at x.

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
        
        return expon.cdf(x, scale=self.scale, loc=self.loc)

    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the percentage point function (inverse of CDF) of the exponential distribution, evaluated at y.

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

        return expon.ppf(y, scale=self.scale, loc=self.loc)

    def mean(self) -> np.float64:
        """ 
        Return the mean of the exponential distribution.

        Returns
        -------
        mean : np.float64
            Mean of the exponential distribution.
        """
        return expon.mean(scale=self.scale, loc=self.loc)

    def var(self) -> np.float64:
        """ 
        Return the variance of the exponential distribution.

        Returns
        -------
        var : np.float64
            Variance of the exponential distribution.
        """
        return expon.var(scale=self.scale, loc=self.loc)

    def skew(self) -> np.float64:
        """ 
        Return the skewness of the exponential distribution.

        Returns
        -------
        skew : np.float64
            Skewness of the exponential distribution.
        """
        return expon.stats(scale=self.scale, loc=self.loc, moments='s')

    def kurt(self) -> np.float64:
        """ 
        Return the kurtosis of the exponential distribution.

        Returns
        -------
        kurt : np.float64
            Kurtosis of the exponential distribution.
        """
        return expon.stats(scale=self.scale, loc=self.loc, moments='k')

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> np.NDArray[np.float64]:
        """
        Return n samples from the exponential distribution.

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
            Generated samples from the exponential distribution.
        """
        if not isinstance(n, (int, np.integer)):
            raise TypeError("Parameter 'n' (number of samples) must be an integer.")
        if n <= 0 or not np.isfinite(n):
            raise ValueError("Parameter 'n' (number of samples) must be a positive finite integer.")

        if method not in ["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"]:
            raise ValueError("Invalid sampling method. Method must be one of 'MC', 'QMC_Halton', 'QMC_LHS', 'QMC_Sobol'.")

        if seed is not None and not isinstance(seed, (int, np.integer)):
            raise TypeError("Parameter 'seed' must be an integer or None.")

        y = UniformDistribution(0, 1).sample(n, method, seed=seed)
        return self.ppf(y)

    def transform(
        self,
        shift: float = 0,
        scale: float = 1,
    ) -> "ExponentialDistribution":
        """ 
        Return a translated and scaled exponential distribution.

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
        new_dist : ExponentialDistribution
            Translated and scaled exponential distribution.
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

        new_loc = scale * self.loc + shift
        new_lambda = self.lambda_ / scale
        return ExponentialDistribution(lambda_=new_lambda, loc=new_loc)

    def get_shift(self) -> np.float64:
        """ 
        Return the shift of the exponential distribution, i.e., the location parameter.

        Returns
        -------
        shift : np.float64
            Location parameter, starting point of the support.
        """
        return self.loc

    def get_scale(self) -> np.float64:
        """ 
        Return the scale of the exponential distribution.

        Returns
        -------
        scale : np.float64
            Scale parameter of the exponential distribution (1/lambda_).
        """
        return self.scale

    def fix_moments(
        self,
        mean: float = 1,
        var: float | None = None,
        loc: float = 0,
    ) -> "ExponentialDistribution":
        """ 
        Fix the exponential distribution to have specified mean, variance, and location.

        Parameters
        ----------
        mean : float, default is 1
            Desired mean of the distribution.
        var : float or None, default is None
            Desired variance of the distribution. If None, it will be inferred from mean and loc.
        loc : float, default is 0
            Location parameter, starting point of the support.

        Returns
        -------
        new_dist : ExponentialDistribution
            Exponential distribution with the specified mean, variance, and location.
        """
        if not isinstance(mean, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'mean' must be a numeric value.")
        mean = np.float64(mean)
        if not np.isfinite(mean):
            raise ValueError("Parameter 'mean' must be a finite value.")

        if not isinstance(var, (int, float, np.integer, np.floating)) and var is not None:
            raise TypeError("Parameter 'var' must be a numeric value or None.")
        if var is not None:
            var = np.float64(var)
            if not np.isfinite(var):
                raise ValueError("Parameter 'var' must be a finite value or None.")
            if var <= 0:
                raise ValueError("Parameter 'var' must be a positive value or None.")

        if not isinstance(loc, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'loc' must be a numeric value.")
        loc = np.float64(loc)
        if not np.isfinite(loc):
            raise ValueError("Parameter 'loc' must be a finite value.")

        if mean <= loc:
            raise ValueError("Mean must be greater than loc.")
        
        if var is None:
            var = (mean - loc)**2
        elif not np.isclose(var, (mean - loc)**2):
            raise ValueError("Mean and variance are incompatible with the specified location.")

        new_lambda = 1 / (mean - loc)
        return ExponentialDistribution(new_lambda, loc)

    def get_bounds(
        self,
        delta: float = 0,
        tail: Literal["lower", "upper", "both"] = "upper",
    ) -> tuple[np.float64, np.float64]:
        """
        Return the bounds of the exponential distribution.

        Parameters
        ----------
        delta : float, default is 0
            Probability mass to exclude from the selected tail(s).
            Must be in [0, 0.5).
        tail : Literal["lower", "upper", "both"], default is "upper"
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

        if tail not in ("lower", "upper", "both"):
            raise ValueError("Parameter 'tail' must be one of 'lower', 'upper', or 'both'.")

        if tail == "lower":
            return (self.ppf(delta), self.ppf(1))
        elif tail == "upper":
            return (self.ppf(0), self.ppf(1 - delta))
        else:
            return (self.ppf(delta), self.ppf(1 - delta))

    def fix_bounds(
        self,
        bounds: Sequence[float],
        delta: float = 0.05,
    ) -> "ExponentialDistribution":
        """
        Fix the exponential distribution to have specified bounds.

        Parameters
        ----------
        bounds : Sequence[float]
            Desired lower and upper bounds of the distribution.
        delta : float, default is 0.05
            Tail probability to exclude if the distribution's support is infinite.
            Must be in (0, 0.5).

        Returns
        -------
        new_dist : ExponentialDistribution
            ExponentialDistribution with specified bounds.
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

        if not isinstance(delta, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'delta' must be a numeric value.")
        delta = np.float64(delta)
        if not 0 <= delta < 0.5:
            raise ValueError("Parameter 'delta' must be in [0, 0.5).")
    
        lambda_ = -np.log(delta) / (bounds[1] - bounds[0])
        return ExponentialDistribution(lambda_=lambda_, loc=bounds[0])

    def gpc_dist(self) -> "ExponentialDistribution":
        """ 
        Return the GPC germ distribution for the exponential distribution.

        Returns
        -------
        germ_dist : Distribution object
            GPC germ distribution.
        """
        return ExponentialDistribution(lambda_=1, loc=0)

    def gpc_polysys(self, orthonormal: bool = True) -> "LaguerrePolynomials":
        """ 
        Return the GPC polynomial system for the exponential distribution.

        Returns
        -------
        polysys : LaguerrePolynomials
            GPC polynomial system for the exponential distribution.

        Raises
        ------
        ValueError
            If no polynomial system exists for the current distribution.
        """
        if not isinstance(orthonormal, (bool, np.bool_)):
            raise TypeError("Parameter 'orthonormal' must be a boolean value.")
        
        if self.lambda_ == 1 and self.loc == 0:
            from ..polysys import LaguerrePolynomials

            return LaguerrePolynomials(orthonormal=orthonormal)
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

        self.lambda_ = ureg.Quantity(self.lambda_, from_unit).to(to_unit).magnitude
        self.scale = 1 / self.lambda_

        self.loc = ureg.Quantity(self.loc, from_unit).to(to_unit).magnitude

    def copy(self) -> "ExponentialDistribution":
        """ 
        Create a deep copy of the ExponentialDistribution.

        Returns
        -------
        copy_dist : ExponentialDistribution
            A new ExponentialDistribution instance with the same attributes as the current ExponentialDistribution.
        """
        return ExponentialDistribution(lambda_=self.lambda_, loc=self.loc)
