"""Compatibility shim.

Project metadata lives in pyproject.toml; this file exists only so that legacy
`python setup.py` invocations keep working.
"""

from setuptools import setup

setup()
