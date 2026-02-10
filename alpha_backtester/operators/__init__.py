# operators/__init__.py
"""
Alpha Operators Package

This package contains all operator implementations organized by category.
All operators are automatically registered when this package is imported.
"""

# Import registry first
from .registry import register, OPERATOR_REGISTRY

# Import all operator modules to trigger registration
from . import time_series
from . import cross_sectional
from . import group
from . import math
from . import logical

# Export the registry for external use
__all__ = ['OPERATOR_REGISTRY', 'register']
