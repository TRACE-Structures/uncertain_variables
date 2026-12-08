from __future__ import annotations

import pint
from typing import Literal, NoReturn
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import lognorm

from .Distribution import Distribution


class LogNormalDistribution(Distribution):
    """ 
    Log-normal probability distribution.
    
    Attributes
    ----------
    mu : float, default is 0
        Mean of the underlying normal distribution.
    sigma : float, default is 1
        Standard deviation of the underlying normal distribution.
    loc : float, default is 0
        Location parameter, starting point of the support.
    """
    
    def __init__(
        self,
        mu: float = 0,
        sigma: float = 1,
        loc: float = 0
    ) -> None:
        """ 
        Initialize a log-normal distribution with parameters with underlying normal distribution mean 'mu', 
        standard deviation 'sigma', and location 'loc' on the interval '[loc, inf)'.
        """
        if not isinstance(mu, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'mu' must be a number.")
        mu = np.float64(mu)
        if not np.isfinite(mu):
            raise ValueError("Parameter 'mu' must be a finite number.")
        
        if not isinstance(sigma, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'sigma' must be a number.")
        sigma = np.float64(sigma)
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Parameter 'sigma' must be a finite positive number.")

        if not isinstance(loc, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'loc' must be a number.")
        loc = np.float64(loc)
        if not np.isfinite(loc):
            raise ValueError("Parameter 'loc' must be a finite number.")
        
        self.mu = mu
        self.sigma = sigma
        self.loc = loc
        self.scale = np.exp(mu)

    def __repr__(self) -> str:
        """ 
        Returns the string representation of the LogNormalDistribution object.
        
        Returns
        -------
        repr_string : str
            String representation of the LogNormalDistribution object.
        """   
        return "LogN({:.2f}, {:.2f}), loc={:.2f}".format(self.mu, self.sigma**2, self.loc)
    
    def __eq__(self, other: "LogNormalDistribution") -> bool:
        """ 
        Check if two LogNormalDistribution objects are equal.
        
        Parameters
        ----------
        other : LogNormalDistribution
            Another LogNormalDistribution object to compare with.
            
        Returns
        -------
        is_equal : bool
            True if the two LogNormalDistribution objects are equal, False otherwise.
        """
        if not isinstance(other, LogNormalDistribution):
            return False
        
        return (
            self.mu == other.mu and
            self.sigma == other.sigma and
            self.loc == other.loc
        )
    
    def get_dist_type(self) -> str:
        """ 
        Return the type of the distribution.

        Returns
        -------
        dist_type : str
            Type of the distribution.
        """
        return "lognorm"
    
    def get_dist_params(self) -> dict[str, np.float64]:
        """ 
        Return the parameters of the log-normal distribution.

        Returns
        -------
        params : dict[str, np.float64]
            Distribution parameters {'mu': mu, 'sigma': sigma, 'loc': loc}, where mu is 
            the mean of the underlying normal distribution, 
            'sigma' is the standard deviation of the underlying 
            normal distribution, and 'loc' is the starting point of the support.
        """
        return {
            "mu": self.mu,
            "sigma": self.sigma,
            "loc": self.loc
        }

    def pdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """
        Return the probability density function of the log-normal distribution, evaluated at x.
        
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

        return lognorm.pdf(x, s=self.sigma, scale=self.scale, loc=self.loc)

    def cdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the cumulative distribution function of the log-normal distribution, evaluated at x.
        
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

        return lognorm.cdf(x, s=self.sigma, scale=self.scale, loc=self.loc)

    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the percentage point function (inverse of CDF) of the log-normal distribution, evaluated at y.
        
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

        return lognorm.ppf(y, s=self.sigma, scale=self.scale, loc=self.loc)

    def mean(self) -> np.float64:
        """ 
        Return the mean of the log-normal distribution.
        
        Returns
        -------
        mean : np.float64
            Mean of the log-normal distribution.
        """
        return lognorm.mean(s=self.sigma, scale=self.scale, loc=self.loc)

    def var(self) -> np.float64:
        """ 
        Return the variance of the log-normal distribution.
        
        Returns
        -------
        var : np.float64
            Variance of the log-normal distribution.
        """
        return lognorm.var(s=self.sigma, scale=self.scale, loc=self.loc)

    def skew(self) -> np.float64:
        """ 
        Return the skewness of the log-normal distribution.
        
        Returns
        -------
        skew : np.float64
            Skewness of the log-normal distribution.
        """
        return lognorm.stats(s=self.sigma, scale=self.scale, loc=self.loc, moments='s')

    def kurt(self) -> np.float64:
        """ 
        Return the kurtosis of the log-normal distribution.
        
        Returns
        -------
        kurt : np.float64
            Kurtosis of the log-normal distribution.
        """
        return lognorm.stats(s=self.sigma, scale=self.scale, loc=self.loc, moments='k')

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Return n samples from the log-normal distribution.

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
            Generated samples from the log-normal distribution.
        """
        from .UniformDistribution import UniformDistribution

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
    ) -> "LogNormalDistribution":
        """ 
        Return a translated and scaled log-normal distribution.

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
        new_dist : LogNormalDistribution
            Translated and scaled log-normal distribution.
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

        new_mu = self.mu + np.log(scale)
        new_sigma = self.sigma
        new_loc = self.loc * scale + shift
        return LogNormalDistribution(new_mu, new_sigma, new_loc)

    def get_shift(self) -> np.float64:
        """ 
        Return the shift of the log-normal distribution, i.e., the location parameter.

        Returns
        -------
        shift : np.float64
            Location parameter, starting point of the support.
        """
        return self.loc

    def get_scale(self) -> np.float64:
        """ 
        Return the scale, i.e., the standard deviation of the underlying normal distribution.

        Returns
        -------
        scale : np.float64
            Standard deviation of the underlying normal distribution.
        """
        return self.sigma

    def fix_moments(
        self,
        mean: float = 1,
        var: float = (np.exp(1) * (np.exp(1) - 1)),
        loc: float = 0,
    ) -> "LogNormalDistribution":
        """ 
        Fix the log-normal distribution to have specified mean, variance, and location.

        Parameters
        ----------
        mean : float, default is 1
            Desired mean of the distribution.
        var : float, default is exp(1) * (exp(1) - 1)
            Desired positive variance of the distribution.
        loc : float, default is 0
            Location parameter, starting point of the support.

        Returns
        -------
        new_dist : LogNormalDistribution
            Log-normal distribution with the specified mean, variance, and location.
        """
        if not isinstance(mean, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'mean' must be a numeric value.")
        mean = np.float64(mean)
        if not np.isfinite(mean):
            raise ValueError("Parameter 'mean' must be a finite numeric value.")

        if not isinstance(var, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'var' must be a numeric value.")
        var = np.float64(var)
        if not np.isfinite(var) or var <= 0:
            raise ValueError("Parameter 'var' must be a positive finite numeric value.")

        if not isinstance(loc, (int, float, np.integer, np.floating)):
            raise TypeError("Parameter 'loc' must be a numeric value.")
        loc = np.float64(loc)
        if not np.isfinite(loc):
            raise ValueError("Parameter 'loc' must be a finite numeric value.")

        if mean <= loc:
            raise ValueError("Parameter 'mean' must be greater than 'loc'.")

        m = mean - loc
        new_sigma = np.sqrt(np.log1p(var / m**2))
        new_mu = np.log(m) - new_sigma**2 / 2

        return LogNormalDistribution(new_mu, new_sigma, loc)

    def get_bounds(
        self,
        delta: float = 0,
        tail: Literal["lower", "upper", "both"] | None = None,
    ) -> tuple[np.float64, np.float64]:
        """
        Return the bounds of the log-normal distribution.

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
            tail = "upper"

        if tail == "lower":
            return (self.ppf(delta), self.ppf(1))
        elif tail == "upper":
            return (self.ppf(0), self.ppf(1 - delta))
        else:
            return (self.ppf(delta), self.ppf(1 - delta))

    def fix_bounds(self, bounds: Sequence[float] = [0, np.inf]) -> "LogNormalDistribution":
        """
        Fix the log-normal distribution to have specified bounds.

        Parameters
        ----------
        bounds : Sequence[float], default is [0, np.inf]
            Desired lower and upper bounds of the distribution.

        Raises
        ------
        NotImplementedError
            The log-normal distribution has infinite support, so fixing bounds is not implemented.
        """
        raise NotImplementedError("fix_bounds method for distributions with infinite support is not implemented.")

    def gpc_dist(self) -> NoReturn:
        """
        Raises
        ------
        ValueError
            The log-normal distribution has no associated polynomial system
            and therefore cannot be used as a GPC germ distribution.
        """
        raise ValueError(
            f"No polynomial system exists for the log-normal distribution ({self})."
        )

    def gpc_polysys(self, orthonormal: bool =True) -> NoReturn:
        """
        Raises
        ------
        ValueError
            The log-normal distribution has no associated polynomial system
            and therefore cannot be used as a GPC germ distribution.
        """
        raise ValueError(
            f"No polynomial system exists for the log-normal distribution ({self})."
        )
        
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

        factor = ureg.Quantity(1, from_unit).to(to_unit).magnitude

        self.mu += np.log(factor)
        self.loc *= factor

        self.s = self.sigma
        self.scale = np.exp(self.mu)

    def copy(self) -> "LogNormalDistribution":
        """ 
        Create a deep copy of the LogNormalDistribution.

        Returns
        -------
        copy_dist : LogNormalDistribution
            A new LogNormalDistribution instance with the same attributes as the current LogNormalDistribution.
        """
        return LogNormalDistribution(mu=self.mu, sigma=self.sigma, loc=self.loc)
    