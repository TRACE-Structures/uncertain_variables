uncertain_variables
===================

``uncertain_variables`` provides probability distributions, named random
variables, variable sets, and orthogonal polynomial systems for uncertainty
quantification and surrogate modelling.

Installation
------------

.. code-block:: bash

   pip install uncertain-variables

For a source checkout:

.. code-block:: bash

   git clone https://github.com/TRACE-Structures/uncertain_variables.git
   cd uncertain_variables
   pip install -e .

Quick Start
-----------

.. code-block:: python

   from uncertain_variables import NormalDistribution, Variable, VariableSet

   temperature = Variable(
       name="temperature",
       dist=NormalDistribution(mu=20, sigma=2),
   )

   print(temperature.mean())
   print(temperature.var())
   print(temperature.sample(10, seed=42))

   variables = VariableSet([temperature])
   print(variables.get_variable_names())
   print(variables.sample(10, method="MC", seed=42))

Core Features
-------------

Distributions
~~~~~~~~~~~~~

The package provides Normal, Uniform, Log-Normal, Beta, Exponential, Arcsine,
and Wigner Semicircle distributions.

Each distribution supports PDF, log-PDF, CDF, PPF, moments, affine
transformation, sampling, germ-space conversion, moment fitting, bound fitting,
and unit conversion.

Variables
~~~~~~~~~

``Variable`` associates a name with a probability distribution and an optional
unit. ``VariableSet`` manages named variables and supports filtering,
selection, joint density calculations, regular sampling, and Saltelli/Sobol
sampling.

Polynomial Systems
~~~~~~~~~~~~~~~~~~

Polynomial systems include:

- ``HermitePolynomials`` for standard normal distributions
- ``LegendrePolynomials`` for uniform distributions on ``[-1, 1]``
- ``JacobiPolynomials`` for Beta distributions on ``[-1, 1]``
- ``ChebyshevTPolynomials`` for arcsine distributions on ``[-1, 1]``
- ``ChebyshevUPolynomials`` for semicircle distributions on ``[-1, 1]``
- ``LaguerrePolynomials`` for standard exponential distributions

Sampling Methods
----------------

Supported sampling methods are:

- ``MC``: Monte Carlo
- ``QMC_Halton``: Halton sequence
- ``QMC_LHS``: Latin hypercube sampling
- ``QMC_Sobol``: Sobol sequence

Unit Conversion
---------------

Distributions expose ``convert_to(from_unit, to_unit)`` through the base
distribution implementation. It uses ``pint`` and returns a converted copy:

.. code-block:: python

   from uncertain_variables import UniformDistribution

   uniform = UniformDistribution(a=2, b=5)
   converted = uniform.convert_to("m", "cm")

   print(converted)  # U(200.00, 500.00)

Related Projects
----------------

- `gPCE_model <https://github.com/TRACE-Structures/gPCE_model/>`_: generalized
  Polynomial Chaos Expansion
- `digital_twinning <https://github.com/TRACE-Structures/digital_twinning/>`_: digital twinning
- `BUILDCHAIN <https://buildchain-project.eu/>`_: European Commission Horizon
  Europe Innovation Action project 101092052

Authors and Acknowledgment
--------------------------

The package was developed by András Urbanics, Bence Popovics, Emese Vastag, Balázs Imre,
Elmar Zander, and Noémi Friedman in the TRACE-Structures group.

License
-------

This project is licensed under the GNU General Public License v3.0.
See the `LICENSE <https://github.com/TRACE-Structures/uncertain_variables/blob/main/LICENSE>`_.

Support
-------

For issues or feature requests, use the
`GitHub issue tracker <https://github.com/TRACE-Structures/uncertain_variables/issues>`_.

API Reference
-------------

.. toctree::
   :maxdepth: 2

   api/modules
