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

from .chebyshev_t import ChebyshevTPolynomials
from .chebyshev_u import ChebyshevUPolynomials
from .hermite import HermitePolynomials
from .jacobi import JacobiPolynomials
from .laguerre import LaguerrePolynomials
from .legendre import LegendrePolynomials
from .polynomial_system import PolynomialSystem

__all__ = (
    "ChebyshevTPolynomials",
    "ChebyshevUPolynomials",
    "HermitePolynomials",
    "JacobiPolynomials",
    "LaguerrePolynomials",
    "LegendrePolynomials",
    "PolynomialSystem",
)
