from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent
LONG_DESCRIPTION = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="uncertain_variables",
    version="2.0.0",
    description=("Define and manage uncertain variables, probability distributions, and polynomial chaos systems."),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author=("András Urbanics, Bence Popovics, Emese Vastag, Balázs Imre, Elmar Zander, Noémi Friedman"),
    author_email="popbence@hun-ren.sztaki.hu", 
    url="https://github.com/TRACE-Structures/uncertain_variables/",
    packages=["uncertain_variables"]
    + ["uncertain_variables." + package for package in find_packages(where="src")],
    package_dir={"uncertain_variables": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy",
        "scipy",
        "SALib",
        "pint",
    ],
    extras_require={
        "test": [
            "pytest",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering",
    ],
)
