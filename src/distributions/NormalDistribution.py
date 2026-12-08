from __future__ import annotations

import pint
from typing import Literal
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from .Distribution import Distribution


class NormalDistribution(Distribution):
    """ 
    Normal (Gaussian) probability distribution.
    
    Attributes
    ----------
    mu : float, default is 0
        Mean of the normal distribution.
    sigma : float, default is 1
        Positive standard deviation of the normal distribution.
    """
    
    def __init__(
        self,
        mu: float = 0,
        sigma: float = 1
    ) -> None:
        """
        Initialize a normal distribution with parameters 'mu' and 'sigma'.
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

        self.mu = mu
        self.sigma = sigma

    def __repr__(self) -> str:
        """ 
        Returns the string representation of the NormalDistribution object.
    
        Returns
        -------
        repr_string : str
            String representation of the NormalDistribution object.
        """
        return "N({:.2f}, {:.2f})".format(self.mu, self.sigma)
    
    def __eq__(self, other: "NormalDistribution") -> bool:
        """ 
        Check if two NormalDistribution objects are equal.
        
        Parameters
        ----------
        other : NormalDistribution
            Another NormalDistribution object to compare with.
            
        Returns
        -------
        is_equal : bool
            True if the two NormalDistribution objects are equal, False otherwise.
        """
        if not isinstance(other, NormalDistribution):
            return False
        
        return (
            self.mu == other.mu and
            self.sigma == other.sigma
        )
    
    def get_dist_type(self) -> str:
        """ 
        Return the type of the distribution.
        
        Returns
        -------
        dist_type : str
            Type of the distribution.
        """
        return "norm"
    
    def get_dist_params(self) -> dict[str, np.float64]:
        """ 
        Return the parameters of the normal distribution.

        Returns
        -------
        params : dict[str, np.float64]
            Distribution parameters {'mu': mu, 'sigma': sigma}, where 'mu' is
            the mean and 'sigma' is the standard deviation of the distribution.
        """
        return {
            "mu": self.mu,
            "sigma": self.sigma
        }

    def pdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the probability density function of the normal distribution, evaluated at x.
        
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

        return norm.pdf(x, loc=self.mu, scale=self.sigma)
    
    def cdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the cumulative distribution function of the normal distribution, evaluated at x.
        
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

        return norm.cdf(x, loc=self.mu, scale=self.sigma)

    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the percentage point function (inverse of CDF) of the normal distribution, evaluated at y.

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

        return norm.ppf(y, loc=self.mu, scale=self.sigma)

    def mean(self) -> np.float64:
        """
        Return the mean of the normal distribution.

        Returns
        -------
        mean : np.float64
            Mean of the normal distribution.
        """
        return norm.mean(loc=self.mu, scale=self.sigma)

    def var(self) -> np.float64:
        """
        Return the variance of the normal distribution.

        Returns
        -------
        var : np.float64
            Variance of the normal distribution.
        """
        return norm.var(loc=self.mu, scale=self.sigma)

    def skew(self) -> np.float64:
        """
        Return the skewness of the normal distribution.

        Returns
        -------
        skew : np.float64
            Skewness of the normal distribution.
        """
        return norm.stats(loc=self.mu, scale=self.sigma, moments='s')

    def kurt(self) -> np.float64:
        """
        Return the excess kurtosis of the normal distribution.

        Returns
        -------
        kurt : np.float64
            Excess kurtosis of the normal distribution.
        """
        return norm.stats(loc=self.mu, scale=self.sigma, moments='k')

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Return n samples from the normal distribution.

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
            Generated samples from the normal distribution.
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
        ) -> "NormalDistribution":
        """ 
        Return a translated and scaled normal distribution.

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
        new_dist : NormalDistribution
            Translated and scaled normal distribution.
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
    
        new_mu = scale * self.mu + shift
        new_sigma = self.sigma * scale
        return NormalDistribution(new_mu, new_sigma)

    def get_shift(self) -> np.float64:
        """ 
        Return the mean of the normal distribution.

        Returns
        -------
        shift : np.float64
            Mean of the normal distribution.
        """
        return self.mu

    def get_scale(self) -> np.float64:
        """ 
        Return the standard deviation of the normal distribution.

        Returns
        -------
        scale : np.float64
            Standard deviation of the normal distribution.
        """
        return self.sigma

    def fix_moments(
        self,
        mean: float = 0,
        var: float = 1,
    ) -> "NormalDistribution":
        """ 
        Fix the normal distribution to have specified mean and variance.
                
        Parameters
        ----------
        mean : float, default is 0
            Desired mean of the distribution.
        var : float, default is 1
            Desired positive variance of the distribution.
            
        Returns
        -------
        new_dist : NormalDistribution
            Normal distribution with specified mean and variance.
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
            raise ValueError("Parameter 'var' must be a finite positive value.")

        new_sigma = np.sqrt(var)
        return NormalDistribution(mean, new_sigma)

    def get_bounds(
        self,
        delta: float = 0,
        tail: Literal["lower", "upper", "both"] | None = None,
    ) -> tuple[np.float64, np.float64]:
        """
        Return the bounds of the normal distribution.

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

    def fix_bounds(self, bounds: Sequence[float] = [-np.inf, np.inf]) -> "NormalDistribution":
        """ 
        Fix the normal distribution to have specified bounds.

        Parameters
        ----------
        bounds : Sequence[float], default is [-np.inf, np.inf]
            Lower and upper bounds for the distribution.

        Raises
        ------
        NotImplementedError
            The normal distribution has infinite support, so fixing bounds is not implemented.
        """
        raise NotImplementedError("The normal distribution has infinite support, so fixing bounds is not implemented.")
    
    def gpc_dist(self) -> "NormalDistribution":
        """ 
        Return the GPC germ distribution for the normal distribution.

        Returns
        -------
        germ_dist : NormalDistribution
            GPC germ distribution.
        """
        return NormalDistribution(0, 1)
    
    def gpc_polysys(self, orthonormal: bool = True) -> "HermitePolynomials":
        """ 
        Return the GPC polynomial system for the normal distribution.
        
        Returns
        -------
        polysys : HermitePolynomials
            GPC polynomial system for the normal distribution.

        Raises
        ------
        ValueError
            If no polynomial system exists for the current distribution.
        """
        if not isinstance(orthonormal, (bool, np.bool_)):
            raise TypeError("Parameter 'orthonormal' must be a boolean value.")
    
        if self.mu == 0 and self.sigma == 1:
            from ..polysys import HermitePolynomials

            return HermitePolynomials(orthonormal=orthonormal)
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
        self.mu = ureg.Quantity(self.mu, from_unit).to(to_unit).magnitude
        self.sigma = ureg.Quantity(self.sigma, from_unit).to(to_unit).magnitude
        self.loc = ureg.Quantity(self.loc, from_unit).to(to_unit).magnitude

        self.s = self.sigma
        self.scale = self.sigma

    def copy(self) -> "NormalDistribution":
        """ 
        Create a deep copy of the NormalDistribution.

        Returns
        -------
        copy_dist : NormalDistribution
            A new NormalDistribution instance with the same attributes as the current NormalDistribution.
        """
        return NormalDistribution(mu=self.mu, sigma=self.sigma)
