# alpha_dsl/operators/logical.py
import polars as pl
from .registry import register

# ---------------------------------------------------------
# 1. Comparison (Returns 1.0 if True, 0.0 if False)
# ---------------------------------------------------------

@register('logical_gt')
def logical_gt(x, y):
    """x > y"""
    return (x > y).cast(pl.Float64)

@register('logical_lt')
def logical_lt(x, y):
    """x < y"""
    return (x < y).cast(pl.Float64)

@register('logical_eq')
def logical_eq(x, y):
    """x == y"""
    return (x == y).cast(pl.Float64)

@register('logical_neq')
def logical_neq(x, y):
    """x != y"""
    return (x != y).cast(pl.Float64)

@register('logical_gte')
def logical_gte(x, y):
    """x >= y"""
    return (x >= y).cast(pl.Float64)

@register('logical_lte')
def logical_lte(x, y):
    """x <= y"""
    return (x <= y).cast(pl.Float64)

# ---------------------------------------------------------
# 2. Boolean Logic
# ---------------------------------------------------------

@register('logical_and')
def logical_and(x, y):
    """x AND y (expects boolean-like inputs)."""
    return (x.cast(pl.Boolean) & y.cast(pl.Boolean)).cast(pl.Float64)

@register('logical_or')
def logical_or(x, y):
    """x OR y."""
    return (x.cast(pl.Boolean) | y.cast(pl.Boolean)).cast(pl.Float64)

@register('logical_not')
def logical_not(x):
    """NOT x."""
    return (~x.cast(pl.Boolean)).cast(pl.Float64)

@register('logical_xor')
def logical_xor(x, y):
    """x XOR y."""
    return (x.cast(pl.Boolean) ^ y.cast(pl.Boolean)).cast(pl.Float64)

# ---------------------------------------------------------
# 3. Conditional Flow
# ---------------------------------------------------------

@register('logical_if_else')
def logical_if_else(condition, true_val, false_val):
    """If condition > 0 then true_val else false_val."""
    return pl.when(condition.cast(pl.Boolean)).then(true_val).otherwise(false_val)

@register('logical_switch')
def logical_switch(condition, val1, val2, val3):
    """Ternary switch: >0 -> val1, <0 -> val2, ==0 -> val3."""
    return (pl.when(condition > 0).then(val1)
            .when(condition < 0).then(val2)
            .otherwise(val3))

# ---------------------------------------------------------
# 4. NaNs and Validity
# ---------------------------------------------------------

@register('logical_is_nan')
def logical_is_nan(x):
    """1.0 if NaN/Null, else 0.0."""
    return x.is_null().cast(pl.Float64)

@register('logical_is_not_nan')
def logical_is_not_nan(x):
    """1.0 if valid number, else 0.0."""
    return x.is_not_null().cast(pl.Float64)

@register('logical_fill_nan')
def logical_fill_nan(x, val):
    """Fill NaNs with val."""
    return x.fill_null(val)

@register('logical_fill_nan_zero')
def logical_fill_nan_zero(x):
    """Fill NaNs with 0."""
    return x.fill_null(0.0)

# ---------------------------------------------------------
# 5. Range Logic
# ---------------------------------------------------------

@register('logical_between')
def logical_between(x, lower, upper):
    """1.0 if lower <= x <= upper."""
    return ((x >= lower) & (x <= upper)).cast(pl.Float64)

@register('logical_outside')
def logical_outside(x, lower, upper):
    """1.0 if x < lower OR x > upper."""
    return ((x < lower) | (x > upper)).cast(pl.Float64)

@register('logical_sign_match')
def logical_sign_match(x, y):
    """1.0 if x and y have the same sign."""
    return ((x.sign() == y.sign()) & (x != 0)).cast(pl.Float64)

@register('logical_cross_zero')
def logical_cross_zero(x):
    """1.0 if x changed sign compared to previous tick."""
    return (x.sign() != x.shift(1).sign()).cast(pl.Float64)