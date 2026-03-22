"""
Minimal setup.py for editable installation.
"""

from setuptools import setup, find_packages

setup(
    name="credit_risk_modeling",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.9",
)