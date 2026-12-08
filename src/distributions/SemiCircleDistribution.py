from __future__ import annotations

import pint
from typing import Literal
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import semicircular

from .Distribution import Distribution


class SemiCircleDistribution(Distribution):
    """ 
    Wigner semicircle probability distribution.

    Attributes
    ----------
    radius : float, default is 1
        Radius of the semicircle.
    loc : float, default is 0
        Center of the semicircle.
    """

    def __init__(
        self,
        radius: float = 1,
        loc: float = 0,
    ) -> None:
        """
        Initialize a Wigner semicircle distribution with 'radius' and 'loc' parameters
        on the interval '[loc - radius, loc + radius]'.
        """
        if not (isinstance(radius, (int, float, np.integer, np.floating))):
            raise TypeError("Parameter 'radius' must be a numeric value.")
        radius = np.float64(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Parameter 'radius' must be a positive finite number.")

        if not (isinstance(loc, (int, float, np.integer, np.floating))):
            raise TypeError("Parameter 'loc' must be a numeric value.")
        loc = np.float64(loc)
        if not np.isfinite(loc):
            raise ValueError("Parameter 'loc' must be a finite number.")

        self.radius = radius
        self.loc = loc
        
    def __repr__(self) -> str:
        """ 
        Returns the string representation of the SemiCircleDistribution object.

        Returns
        -------
        repr_string : str
            String representation of the SemiCircleDistribution object.
        """
        return "W({:.2f}), loc({:.2f})".format(self.radius, self.loc)
    
    def __eq__(self, other) -> bool:
        """
        Check if two SemiCircleDistribution distributions are equal.

        Parameters
        ----------
        other : SemiCircleDistribution
            Another SemiCircleDistribution distribution to compare with.

        Returns
        -------
        is_equal : bool
            True if the two SemiCircleDistribution objects are equal, False otherwise.
        """
        if not isinstance(other, SemiCircleDistribution):
            return False
        
        return (
            self.radius == other.radius and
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
        return "semicircle"
    
    def get_dist_params(self) -> dict[str, np.float64]:
        """ 
        Return the parameters of the Wigner semicircle distribution.

        Returns
        -------
        params : dict[str, np.float64]
            Distribution parameters {'radius': radius, 'loc': loc}, where 'radius' is 
            the radius of the semicircle distribution and 'loc' is the location parameter.
        """
        return {
            "radius": self.radius,
            "loc": self.loc
        }
    
    def pdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the probability density function of the Wigner semicircle distribution, evaluated at x.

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
        
        return semicircular.pdf(x, scale=self.radius, loc=self.loc)

    def cdf(self, x: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the cumulative distribution function of the Wigner semicircle distribution, evaluated at x.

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

        return semicircular.cdf(x, scale=self.radius, loc=self.loc)

    def ppf(self, y: ArrayLike) -> NDArray[np.float64]:
        """ 
        Return the percentage point function (inverse of CDF) of the Wigner semicircle distribution, evaluated at y.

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

        return semicircular.ppf(y, scale=self.radius, loc=self.loc)
    
    def mean(self) -> np.float64:
        """ 
        Return the mean of the Wigner semicircle distribution.

        Returns
        -------
        mean : np.float64
            Mean of the Wigner semicircle distribution.
        """
        return semicircular.mean(scale=self.radius, loc=self.loc)
    
    def var(self) -> np.float64:
        """ 
        Return the variance of the Wigner semicircle distribution.

        Returns
        -------
        var : np.float64
            Variance of the Wigner semicircle distribution.
        """
        return semicircular.var(scale=self.radius, loc=self.loc)
    
    def skew(self) -> np.float64:
        """ 
        Return the skewness of the Wigner semicircle distribution.

        Returns
        -------
        skew : np.float64
            Skewness of the Wigner semicircle distribution.
        """
        return semicircular.stats(scale=self.radius, loc=self.loc, moments='s')
    
    def kurt(self) -> np.float64:
        """ 
        Return the kurtosis of the Wigner semicircle distribution.

        Returns
        -------
        kurt : np.float64
            Kurtosis of the Wigner semicircle distribution.
        """
        return semicircular.stats(scale=self.radius, loc=self.loc, moments='k')

    def sample(
        self,
        n: int,
        method: Literal["MC", "QMC_Halton", "QMC_LHS", "QMC_Sobol"] = "MC", 
        seed: int | None = None,
    ) -> NDArray[np.float64]:
        """
        Return n samples from the Wigner semicircle distribution.
        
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
            Generated samples from the Wigner semicircle distribution.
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
    ) -> "SemiCircleDistribution":
        """
        Return a translated and scaled Wigner semicircle distribution.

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
        new_dist : SemiCircleDistribution
            Translated and scaled Wigner semicircle distribution.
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
    
        new_radius = self.radius * scale
        new_loc = self.loc * scale + shift

        return SemiCircleDistribution(radius=new_radius, loc=new_loc)

    def get_shift(self) -> np.float64:
        """
        Return the center ('loc' parameter) of the Wigner semicircle distribution.

        Returns
        -------
        shift : np.float64
            Center ('loc' parameter) of the Wigner semicircle distribution.
        """
        return self.loc

    def get_scale(self) -> np.float64:
        """ 
        Return the 'radius' parameter of the Wigner semicircle distribution.

        Returns
        -------
        scale : np.float64
            'radius' parameter of the Wigner semicircle distribution.
        """
        return self.radius

    def fix_moments(
        self,
        mean: float = 0,
        var: float = 0.25,
    ) -> "SemiCircleDistribution":
        """ 
        Fix the Wigner semicircle distribution to have specified mean and variance.

        Parameters
        ----------
        mean : np.float64, default is 0
            Desired mean of the distribution.
            
        var : np.float64, default is 0.25
            Desired positive variance of the distribution.

        Returns
        -------
        new_dist : SemiCircleDistribution
            Wigner semicircle distribution with the specified mean and variance.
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

        new_radius = np.sqrt(4 * var)
        new_loc = mean

        return SemiCircleDistribution(radius=new_radius, loc=new_loc)

    def get_bounds(
        self,
        delta: float = 0,
        tail: Literal["lower", "upper", "both"] | None = None,
    ) -> tuple[np.float64, np.float64]:
        """
        Return the bounds of the Wigner semicircle distribution.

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

    def fix_bounds(self, bounds: Sequence[float]) -> "SemiCircleDistribution":
        """
        Fix the Wigner semicircle distribution to have specified bounds.

        Parameters
        ----------
        bounds : Sequence[float]
            Lower and upper bounds for the distribution.

        Returns
        -------
        new_dist : SemiCircleDistribution
            SemiCircleDistribution with specified bounds.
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

        return SemiCircleDistribution(radius=(bounds[1] - bounds[0]) / 2, loc=(bounds[1] + bounds[0]) / 2)

    def gpc_dist(self) -> "SemiCircleDistribution":
        """ 
        Return the GPC germ distribution for the Wigner semicircle distribution.

        Returns
        -------
        germ_dist : SemiCircleDistribution
            GPC germ distribution.
        """
        return SemiCircleDistribution(radius=1)

    def gpc_polysys(self, orthonormal: bool = True) -> "ChebyshevUPolynomials":
        """ 
        Return the GPC polynomial system for the Wigner semicircle distribution.
                
        Returns
        -------
        polysys : ChebyshevUPolynomials
            GPC polynomial system for the Wigner semicircle distribution.
        
        Raises
        ------
        ValueError
            If no polynomial system exists for the current distribution.
        """
        if not isinstance(orthonormal, (bool, np.bool_)):
            raise TypeError("Parameter 'orthonormal' must be a boolean value.")

        if self.radius == 1 and self.loc == 0:
            from ..polysys.ChebyshevUPolynomials import ChebyshevUPolynomials

            return ChebyshevUPolynomials(orthonormal=orthonormal)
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
        self.radius = ureg.Quantity(self.radius, from_unit).to(to_unit).magnitude

        self.loc = ureg.Quantity(self.loc, from_unit).to(to_unit).magnitude
        self.scale = self.radius

    def copy(self) -> "SemiCircleDistribution":
        """ 
        Create a deep copy of the SemiCircleDistribution.

        Returns
        -------
        copy_dist : SemiCircleDistribution
            A new SemiCircleDistribution instance with the same attributes as the current SemiCircleDistribution.
        """
        return SemiCircleDistribution(radius=self.radius, loc=self.loc)
