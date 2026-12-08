"""
Polynomial systems for polynomial chaos expansions (PCE).

PolynomialSystem
    Abstract base class for univariate polynomial systems.

ChebyshevTPolynomials
    Implementation of Chebyshev polynomials of the first kind.

ChebyshevUPolynomials
    Implementation of Chebyshev polynomials of the second kind.

HermitePolynomials
    Implementation of Hermite polynomial system.

JacobiPolynomials
    Implementation of Jacobi polynomial system.

LaguerrePolynomials
    Implementation of Laguerre polynomial system.

LegendrePolynomials
    Implementation of Legendre polynomial system.
"""

from .PolynomialSystem import PolynomialSystem
from .ChebyshevTPolynomials import ChebyshevTPolynomials
from .ChebyshevUPolynomials import ChebyshevUPolynomials
from .HermitePolynomials import HermitePolynomials
from .JacobiPolynomials import JacobiPolynomials
from .LaguerrePolynomials import LaguerrePolynomials
from .LegendrePolynomials import LegendrePolynomials

__all__ = (
    "PolynomialSystem",
    "ChebyshevTPolynomials",
    "ChebyshevUPolynomials",
    "HermitePolynomials",
    "JacobiPolynomials",
    "LaguerrePolynomials",
    "LegendrePolynomials",
)
