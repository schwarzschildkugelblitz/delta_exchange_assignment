# alpha_dsl/operators/time_series.py
import polars as pl
from .registry import register
import numpy as np

# ---------------------------------------------------------
# 1. Basic Rolling Statistics (Moments)
# ---------------------------------------------------------

@register('ts_mean')
def ts_mean(x, d):
    """Rolling Mean over d periods."""
    return x.rolling_mean(window_size=d)

@register('ts_std')
def ts_std(x, d):
    """Rolling Standard Deviation over d periods."""
    return x.rolling_std(window_size=d)

@register('ts_var')
def ts_var(x, d):
    """Rolling Variance over d periods."""
    return x.rolling_var(window_size=d)

@register('ts_skew')
def ts_skew(x, d):
    """Rolling Skewness over d periods."""
    return x.rolling_skew(window_size=d)

@register('ts_kurt')
def ts_kurt(x, d):
    """Rolling Kurtosis approximation (using moments)."""
    mean = x.rolling_mean(d)
    std = x.rolling_std(d)
    # (x - mu)^4 / sigma^4
    return ((x - mean) / std).pow(4).rolling_mean(d) - 3

# ---------------------------------------------------------
# 2. Extremes & Range
# ---------------------------------------------------------

@register('ts_max')
def ts_max(x, d):
    """Rolling Maximum over d periods."""
    return x.rolling_max(window_size=d)

@register('ts_min')
def ts_min(x, d):
    """Rolling Minimum over d periods."""
    return x.rolling_min(window_size=d)

@register('ts_sum')
def ts_sum(x, d):
    """Rolling Sum over d periods."""
    return x.rolling_sum(window_size=d)

@register('ts_median')
def ts_median(x, d):
    """Rolling Median over d periods."""
    return x.rolling_median(window_size=d)

@register('ts_quantile')
def ts_quantile(x, d, q):
    """Rolling Quantile (q=0.5 is median)."""
    return x.rolling_quantile(quantile=q, window_size=d)

@register('ts_range')
def ts_range(x, d):
    """Rolling Range (Max - Min)."""
    return x.rolling_max(d) - x.rolling_min(d)

@register('ts_midpoint')
def ts_midpoint(x, d):
    """Rolling Midpoint ((Max + Min) / 2)."""
    return (x.rolling_max(d) + x.rolling_min(d)) / 2

@register('ts_mad')
def ts_mad(x, d):
    """Rolling Mean Absolute Deviation."""
    # MAD = mean(|x - mean(x)|)
    return (x - x.rolling_mean(d)).abs().rolling_mean(d)

# ---------------------------------------------------------
# 3. Delta, Shift & Returns
# ---------------------------------------------------------

@register('ts_delay')
def ts_delay(x, d):
    """Lag operator: Value d periods ago."""
    return x.shift(d)

@register('ts_delta')
def ts_delta(x, d):
    """Difference: x_t - x_{t-d}."""
    return x.diff(d)

@register('ts_pct_change')
def ts_pct_change(x, d):
    """Percentage change: (x_t / x_{t-d}) - 1."""
    return (x / x.shift(d)) - 1

@register('ts_log_diff')
def ts_log_diff(x, d):
    """Log Return: log(x_t) - log(x_{t-d})."""
    return (x / x.shift(d)).log()

# ---------------------------------------------------------
# 4. Rank & Normalization
# ---------------------------------------------------------

@register('ts_rank')
def ts_rank(x, d):
    """Rolling Percentile Rank (0 to 1) over d periods."""
    # Polars optimized rolling rank
    return x.rolling_map(lambda s: s.rank().last_pct(), window_size=d)

@register('ts_zscore')
def ts_zscore(x, d):
    """Rolling Z-Score: (x - mean) / std."""
    return (x - x.rolling_mean(d)) / x.rolling_std(d)

@register('ts_min_max')
def ts_min_max(x, d):
    """Min-Max Scaling: (x - min) / (max - min)."""
    min_val = x.rolling_min(d)
    return (x - min_val) / (x.rolling_max(d) - min_val)

@register('ts_scale_uniform')
def ts_scale_uniform(x, d):
    """Scale x by rolling sum of absolute values."""
    return x / x.abs().rolling_sum(d)

# ---------------------------------------------------------
# 5. Averages & Smoothing
# ---------------------------------------------------------

@register('ts_ema')
def ts_ema(x, d):
    """Exponential Moving Average (span=d)."""
    return x.ewm_mean(span=d)

@register('ts_wma')
def ts_wma(x, d):
    """Linear Weighted Moving Average (weights 1..d)."""
    # Requires custom apply as pure Polars expr doesn't support weighted window yet easily
    weights = list(range(1, d + 1))
    sum_w = sum(weights)
    return x.rolling_map(
        lambda s: sum(v * w for v, w in zip(s, weights)) / sum_w, 
        window_size=d
    )

@register('ts_decay_linear')
def ts_decay_linear(x, d):
    """Linear Decay Sum: Sum(x_i * w_i) where w decays linearly."""
    # Similar to WMA but often used on signals, not prices
    return ts_wma(x, d) * d # Scaled up

# ---------------------------------------------------------
# 6. Bivariate Statistics (x, y)
# ---------------------------------------------------------

@register('ts_corr')
def ts_corr(x, y, d):
    """Rolling Correlation between x and y."""
    return pl.rolling_corr(x, y, window_size=d)

@register('ts_cov')
def ts_cov(x, y, d):
    """Rolling Covariance between x and y."""
    return pl.rolling_cov(x, y, window_size=d)

@register('ts_beta')
def ts_beta(x, y, d):
    """Rolling Beta of x with respect to y."""
    return pl.rolling_cov(x, y, window_size=d) / y.rolling_var(window_size=d)

@register('ts_reg_res')
def ts_reg_res(x, y, d):
    """Rolling Regression Residual of x on y."""
    # epsilon = x - (beta * y + alpha)
    beta = ts_beta(x, y, d)
    alpha = x.rolling_mean(d) - beta * y.rolling_mean(d)
    return x - (beta * y + alpha)

# ---------------------------------------------------------
# 7. Time-Regression (x vs Time)
# ---------------------------------------------------------

@register('ts_slope')
def ts_slope(x, d):
    """Linear regression slope of x over last d periods (vs time)."""
    # Slope = (Sum(t*x) - n*mean(t)*mean(x)) / (Sum(t^2) - n*mean(t)^2)
    # We can simplify by assuming t = 0, 1, ..., d-1
    t = pl.int_range(0, d, eager=True)
    # Using a kernel approach for speed over sliding window
    def slope_calc(s):
        # s is a series of length d
        x_arr = s.to_numpy()
        t_arr = np.arange(d)
        return np.polyfit(t_arr, x_arr, 1)[0]
    
    return x.rolling_map(slope_calc, window_size=d)

# ---------------------------------------------------------
# 8. Indices & Counts
# ---------------------------------------------------------

@register('ts_argmax')
def ts_argmax(x, d):
    """Index of max value in window (0 = oldest, d-1 = newest)."""
    return x.rolling_map(lambda s: np.argmax(s), window_size=d)

@register('ts_argmin')
def ts_argmin(x, d):
    """Index of min value in window (0 = oldest, d-1 = newest)."""
    return x.rolling_map(lambda s: np.argmin(s), window_size=d)

@register('ts_argmax_inv')
def ts_argmax_inv(x, d):
    """Periods since max value (0 = current period)."""
    return (d - 1) - ts_argmax(x, d)

@register('ts_argmin_inv')
def ts_argmin_inv(x, d):
    """Periods since min value (0 = current period)."""
    return (d - 1) - ts_argmin(x, d)

@register('ts_count_pos')
def ts_count_pos(x, d):
    """Count of positive values in window."""
    return (x > 0).cast(pl.Float64).rolling_sum(d)

@register('ts_count_neg')
def ts_count_neg(x, d):
    """Count of negative values in window."""
    return (x < 0).cast(pl.Float64).rolling_sum(d)

# ---------------------------------------------------------
# 9. Math Transforms (Aggregated)
# ---------------------------------------------------------

@register('ts_product')
def ts_product(x, d):
    """Rolling Product."""
    return (x.log().rolling_sum(d)).exp()

@register('ts_sum_sq')
def ts_sum_sq(x, d):
    """Rolling Sum of Squares."""
    return (x * x).rolling_sum(d)

@register('ts_rms')
def ts_rms(x, d):
    """Rolling Root Mean Square."""
    return ((x * x).rolling_mean(d)).sqrt()

@register('ts_gmean')
def ts_gmean(x, d):
    """Rolling Geometric Mean."""
    return ts_product(x, d).pow(1/d)

@register('ts_hmean')
def ts_hmean(x, d):
    """Rolling Harmonic Mean."""
    return d / ((1/x).rolling_sum(d))

@register('ts_norm')
def ts_norm(x, d):
    """L2 Norm over window."""
    return ((x * x).rolling_sum(d)).sqrt()

# ---------------------------------------------------------
# 10. Advanced Signal Processing
# ---------------------------------------------------------

@register('ts_autocorr')
def ts_autocorr(x, d):
    """Rolling Autocorrelation (lag 1)."""
    return pl.rolling_corr(x, x.shift(1), window_size=d)

@register('ts_entropy')
def ts_entropy(x, d):
    """Proxy for entropy: Log of Variance."""
    return x.rolling_var(d).log()

@register('ts_winsorize')
def ts_winsorize(x, d, limit=3):
    """Clips values to mean +/- limit * std over window."""
    # Note: This is an element-wise op based on rolling stats, not a rolling agg
    # Logic: return x clipped by rolling bounds
    mean = x.rolling_mean(d)
    std = x.rolling_std(d)
    upper = mean + (limit * std)
    lower = mean - (limit * std)
    return x.clip(lower, upper)

@register('ts_streak')
def ts_streak(x, d):
    """Consistency Streak: (Count(>0) - Count(<0)) / d."""
    pos = ts_count_pos(x, d)
    neg = ts_count_neg(x, d)
    return (pos - neg) / d

@register('ts_ir')
def ts_ir(x, d):
    """Information Ratio: Mean / Std."""
    return x.rolling_mean(d) / x.rolling_std(d)
