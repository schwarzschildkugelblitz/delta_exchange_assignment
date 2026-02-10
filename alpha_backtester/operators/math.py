# alpha_dsl/operators/math.py
import polars as pl
import numpy as np
from .registry import register

# ---------------------------------------------------------
# 1. Basic Arithmetic
# ---------------------------------------------------------

@register('math_abs')
def math_abs(x):
    """Absolute value."""
    return x.abs()

@register('math_log')
def math_log(x):
    """Natural logarithm."""
    return x.log()

@register('math_log10')
def math_log10(x):
    """Base-10 logarithm."""
    return x.log10()

@register('math_log1p')
def math_log1p(x):
    """log(1 + x) (Accurate for small x)."""
    return x.log1p()

@register('math_exp')
def math_exp(x):
    """Exponential (e^x)."""
    return x.exp()

@register('math_pow')
def math_pow(x, p):
    """Power x^p."""
    return x.pow(p)

@register('math_sqrt')
def math_sqrt(x):
    """Square root."""
    return x.sqrt()

@register('math_inv')
def math_inv(x):
    """Inverse (1/x)."""
    return 1.0 / x

@register('math_square')
def math_square(x):
    """x^2."""
    return x * x

# ---------------------------------------------------------
# 2. Trigonometry (Useful for seasonality/cyclic)
# ---------------------------------------------------------

@register('math_sin')
def math_sin(x):
    return x.sin()

@register('math_cos')
def math_cos(x):
    return x.cos()

@register('math_tan')
def math_tan(x):
    return x.tan()

@register('math_tanh')
def math_tanh(x):
    """Hyperbolic tangent (Sigmoid-like, -1 to 1)."""
    return x.tanh()

@register('math_arctan')
def math_arctan(x):
    return x.arctan()

# ---------------------------------------------------------
# 3. Rounding & Signs
# ---------------------------------------------------------

@register('math_sign')
def math_sign(x):
    """Sign of x (-1, 0, 1)."""
    # Polars sign returns -1, 0, 1
    return x.sign()

@register('math_ceil')
def math_ceil(x):
    """Round up."""
    return x.ceil()

@register('math_floor')
def math_floor(x):
    """Round down."""
    return x.floor()

@register('math_round')
def math_round(x, decimals=2):
    """Round to n decimals."""
    return x.round(decimals)

@register('math_clip')
def math_clip(x, lower, upper):
    """Clip values between lower and upper."""
    return x.clip(lower, upper)

# ---------------------------------------------------------
# 4. Advanced Math
# ---------------------------------------------------------

@register('math_sigmoid')
def math_sigmoid(x):
    """Sigmoid function (1 / (1 + e^-x))."""
    return 1.0 / (1.0 + (-x).exp())

@register('math_softplus')
def math_softplus(x):
    """Softplus function (log(1 + e^x))."""
    return (1.0 + x.exp()).log()

@register('math_relu')
def math_relu(x):
    """Rectified Linear Unit (max(0, x))."""
    return pl.max_horizontal(x, 0.0)
# ---------------------------------------------------------
# 5. Basic Arithmetic (for completeness)
# ---------------------------------------------------------

@register('math_add')
def math_add(x, y):
    """Addition x + y."""
    return x + y

@register('math_sub')
def math_sub(x, y):
    """Subtraction x - y."""
    return x - y

@register('math_mult')
def math_mult(x, y):
    """Multiplication x * y."""
    return x * y

@register('math_div')
def math_div(x, y):
    """Division x / y."""
    return x / y

@register('math_neg')
def math_neg(x):
    """Negation -x."""
    return -x

@register('math_mod')
def math_mod(x, y):
    """Modulo x % y."""
    return x % y

@register('math_max')
def math_max(x, y):
    """Maximum of x and y."""
    return pl.max_horizontal(x, y)

@register('math_min')
def math_min(x, y):
    """Minimum of x and y."""
    return pl.min_horizontal(x, y)
