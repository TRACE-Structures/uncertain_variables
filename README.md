<div align="center">
  <img src="docs/uncertain_variables_logo.png" alt="uncertain_variables logo" width="320">
</div>

# uncertain_variables

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17904266-blue)](https://doi.org/10.5281/zenodo.17904266)
[![Read the Docs](https://img.shields.io/readthedocs/uncertain-variables?style=flat&logo=readthedocs)](https://uncertain-variables.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/uncertain_variables?style=flat)](https://pypi.org/project/uncertain_variables/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

`uncertain_variables` provides probability distributions, named random variables,
variable sets, and orthogonal polynomial systems for uncertainty quantification
and surrogate modelling.

The package is built on Elmar Zander's [sglib](https://github.com/ezander/sglib) approach.

## Installation

```bash
pip install uncertain-variables
```

For a source checkout:

```bash
git clone https://github.com/TRACE-Structures/uncertain_variables.git
cd uncertain_variables
pip install -e .
```

## Features

- Normal, uniform, log-normal, beta, exponential, arcsine, and Wigner
  semicircle distributions
- Monte Carlo and quasi-Monte Carlo sampling
- Latin hypercube, Halton, and Sobol sequences
- Saltelli/Sobol sampling for sensitivity analysis
- Mean, variance, skewness, kurtosis, PDF, log-PDF, CDF, and PPF
- Distribution transformations and moment or bound fitting
- Germ, standard-normal, and distribution-space conversions
- Hermite, Legendre, Jacobi, Chebyshev, and Laguerre polynomial systems
- Physical-unit conversion through `pint`

## Quick Start

```python
from uncertain_variables import (
    NormalDistribution,
    Variable,
    VariableSet,
)

temperature = Variable(
    name="temperature",
    dist=NormalDistribution(mu=20, sigma=2),
)

print(temperature.mean())
print(temperature.var())
print(temperature.pdf([18, 20, 22]))
print(temperature.sample(10, seed=42))

variables = VariableSet([temperature])
print(variables.get_variable_names())
print(variables.sample(10, method="MC", seed=42))
```

Sampling methods are:

- `"MC"`: Monte Carlo
- `"QMC_Halton"`: Halton sequence
- `"QMC_LHS"`: Latin hypercube sampling
- `"QMC_Sobol"`: Sobol sequence

## Distributions

All distributions implement the same core API:

| Method | Description |
|---|---|
| `pdf(x)` | Probability density function |
| `logpdf(x)` | Natural logarithm of the PDF |
| `cdf(x)` | Cumulative distribution function |
| `ppf(y)` | Percent-point/inverse-CDF function |
| `mean()` | Mean |
| `var()` | Variance |
| `skew()` | Skewness |
| `kurt()` | Excess kurtosis |
| `moments()` | Mean, variance, skewness, and kurtosis |
| `sample(n, method="MC", seed=None)` | Generate samples |
| `transform(shift=0, scale=1)` | Affine transform `Y = scale * X + shift` |
| `fix_moments(mean, var, ...)` | Construct a distribution with specified moments |
| `fix_bounds(...)` | Construct a distribution with specified bounds |
| `convert_to(from_unit, to_unit)` | Return a unit-converted distribution |

Available distributions:

```python
from uncertain_variables import (
    ArcsineDistribution,
    BetaDistribution,
    ExponentialDistribution,
    LogNormalDistribution,
    NormalDistribution,
    SemiCircleDistribution,
    UniformDistribution,
)
```

Example:

```python
from uncertain_variables import UniformDistribution

uniform = UniformDistribution(a=-1, b=1)

print(uniform.mean())
print(uniform.var())
print(uniform.cdf([-1, 0, 1]))
print(uniform.ppf([0, 0.5, 1]))
print(uniform.sample(5, method="QMC_LHS", seed=7))
```

## Variables

`Variable` associates a name with a distribution and can hold an optional unit:

```python
from uncertain_variables import NormalDistribution, Variable

length = Variable(
    name="length",
    dist=NormalDistribution(mu=2, sigma=0.1),
    unit="m",
)

print(length.get_dist_type())
print(length.get_dist_params())
print(length.mean())
print(length.copy())
```

Unit conversion is available from distributions:

```python
from uncertain_variables import UniformDistribution

dist = UniformDistribution(a=2, b=5)
converted = dist.convert_to("m", "cm")

print(converted)  # U(200.00, 500.00)
```

`convert_to` uses `pint` and returns a converted copy.

## Variable Sets

`VariableSet` manages named variables in insertion order:

```python
from uncertain_variables import (
    NormalDistribution,
    UniformDistribution,
    Variable,
    VariableSet,
)

variables = VariableSet([
    Variable("x", UniformDistribution(a=0, b=1)),
    Variable("y", NormalDistribution(mu=0, sigma=1)),
])

print(variables.get_variable_names())
print(variables.mean())
print(variables.var())
print(variables.sample(100, seed=123))
print(variables.sample_saltelli(64, seed=123))
```

The joint density methods assume independent variables.

```python
points = [
    [0.25, 0.75],
    [-1.0, 1.0],
]

print(variables.pdf(points))
print(variables.pdf(points, marginal=True))
print(variables.cdf(points))
print(variables.ppf([[0.25, 0.75], [0.25, 0.75]]))
```

Variable sets support filtering and copies:

```python
subset = variables.select(["x"])
remaining = variables.without(["y"])
filtered = variables.filter(lambda variable: variable.name != "y")
variables.rename({"x": "input"})
```

## Polynomial Chaos Systems

The package exposes orthogonal polynomial systems through the top-level API:

```python
from uncertain_variables import (
    ChebyshevTPolynomials,
    ChebyshevUPolynomials,
    HermitePolynomials,
    JacobiPolynomials,
    LaguerrePolynomials,
    LegendrePolynomials,
)
```

Evaluate a polynomial system up to a specified degree:

```python
hermite = HermitePolynomials(orthonormal=True)

values = hermite.evaluate(deg=4, x=[-1.0, 0.0, 1.0])
derivatives = hermite.evaluate_derivative(
    deg=4,
    order=1,
    x=[-1.0, 0.0, 1.0],
)
squared_norms = hermite.sqnorm(deg=4)

print(values)
print(derivatives)
print(squared_norms)
```

Each system exposes `gpc_distribution()` and `orthonormalize()`:

| Polynomial system | Associated germ distribution |
|---|---|
| `HermitePolynomials` | Standard normal |
| `LegendrePolynomials` | Uniform on `[-1, 1]` |
| `JacobiPolynomials` | Beta on `[-1, 1]` |
| `ChebyshevTPolynomials` | Arcsine on `[-1, 1]` |
| `ChebyshevUPolynomials` | Semicircle on `[-1, 1]` |
| `LaguerrePolynomials` | Standard exponential |

## Germ and Standard-Normal Transformations

Distributions can convert values between germ, standard-normal, and
distribution space:

```python
from uncertain_variables import NormalDistribution

normal = NormalDistribution(mu=2, sigma=5)

germ = normal.stdnor_to_germ([-1, 0, 1])
standard_normal = normal.germ_to_stdnor(germ)

print(germ)
print(standard_normal)
```

## Related Projects

- [gPCE_model](https://github.com/TRACE-Structures/gPCE_model): generalized
  Polynomial Chaos Expansion
- [digital_twinning](https://github.com/TRACE-Structures/digital_twinning):
  digital twinning
- [BUILDCHAIN](https://buildchain-project.eu): European Commission Horizon
  Europe Innovation Action project 101092052

## Authors and Acknowledgment

Developed by András Urbanics, Bence Popovics, Emese Vastag, Balázs Imre, Elmar Zander,
and Noémi Friedman in the TRACE-Structures group.

This work was funded through the European Commission Horizon Europe project
BUILDCHAIN (101092052).

## License

This project is licensed under the GNU General Public License v3.0.
See [LICENSE](LICENSE).

## Support

For issues or feature requests, use the
[GitHub issue tracker](https://github.com/TRACE-Structures/uncertain_variables/issues).
