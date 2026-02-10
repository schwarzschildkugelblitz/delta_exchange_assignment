# alpha_dsl/operators/cross_sectional.py
import polars as pl
import numpy as np
from .registry import register

# Hardcoded time column as requested
TIME_COL = 'timestamp'

# ---------------------------------------------------------
# 1. Central Tendency & Sums
# ---------------------------------------------------------

@register('cs_mean')
def cs_mean(x):
    """Cross-sectional Mean."""
    return x.mean().over(TIME_COL)

@register('cs_median')
def cs_median(x):
    """Cross-sectional Median."""
    return x.median().over(TIME_COL)

@register('cs_sum')
def cs_sum(x):
    """Cross-sectional Sum."""
    return x.sum().over(TIME_COL)

@register('cs_max')
def cs_max(x):
    """Cross-sectional Maximum."""
    return x.max().over(TIME_COL)

@register('cs_min')
def cs_min(x):
    """Cross-sectional Minimum."""
    return x.min().over(TIME_COL)

@register('cs_product')
def cs_product(x):
    """Cross-sectional Product (via log-sum-exp for stability)."""
    return (x.log().sum().over(TIME_COL)).exp()

# ---------------------------------------------------------
# 2. Dispersion & Volatility
# ---------------------------------------------------------

@register('cs_std')
def cs_std(x):
    """Cross-sectional Standard Deviation."""
    return x.std().over(TIME_COL)

@register('cs_var')
def cs_var(x):
    """Cross-sectional Variance."""
    return x.var().over(TIME_COL)

@register('cs_skew')
def cs_skew(x):
    """Cross-sectional Skewness."""
    return x.skew().over(TIME_COL)

@register('cs_kurt')
def cs_kurt(x):
    """Cross-sectional Kurtosis."""
    return x.kurtosis().over(TIME_COL)

@register('cs_range')
def cs_range(x):
    """Cross-sectional Range (Max - Min)."""
    return (x.max() - x.min()).over(TIME_COL)

# ---------------------------------------------------------
# 3. Normalization (Neutralization)
# ---------------------------------------------------------

@register('cs_demean')
def cs_demean(x):
    """Neutralize: x - Mean(x). Sum of weights = 0."""
    return x - x.mean().over(TIME_COL)

@register('cs_demedian')
def cs_demedian(x):
    """Robust Neutralize: x - Median(x)."""
    return x - x.median().over(TIME_COL)

@register('cs_zscore')
def cs_zscore(x):
    """Z-Score: (x - Mean) / Std."""
    return ((x - x.mean()) / x.std()).over(TIME_COL)

@register('cs_zscore_robust')
def cs_zscore_robust(x):
    """Robust Z-Score using Median and IQR."""
    # (x - Median) / (Q75 - Q25)
    median = x.median().over(TIME_COL)
    q75 = x.quantile(0.75).over(TIME_COL)
    q25 = x.quantile(0.25).over(TIME_COL)
    iqr = q75 - q25
    # Avoid division by zero
    return (x - median) / iqr.clip(lower_bound=1e-9)

# ---------------------------------------------------------
# 4. Ranking
# ---------------------------------------------------------

@register('cs_rank')
def cs_rank(x):
    """Percentile Rank (0.0 to 1.0)."""
    # Uses 'min' method for ties to act conservatively
    return (x.rank(method='min') / x.count()).over(TIME_COL)

@register('cs_rank_dense')
def cs_rank_dense(x):
    """Dense Rank (integers 1, 2, 3...)."""
    return x.rank(method='dense').over(TIME_COL)

@register('cs_percentile')
def cs_percentile(x):
    """Alias for cs_rank (Percentile)."""
    return cs_rank(x)

# ---------------------------------------------------------
# 5. Scaling
# ---------------------------------------------------------

@register('cs_min_max')
def cs_min_max(x):
    """Min-Max Scale: (x - min) / (max - min)."""
    min_val = x.min().over(TIME_COL)
    max_val = x.max().over(TIME_COL)
    return (x - min_val) / (max_val - min_val)

@register('cs_scale_l1')
def cs_scale_l1(x):
    """Scale by L1 Norm (Sum of Abs). Sum(|x|) = 1."""
    return x / x.abs().sum().over(TIME_COL)

@register('cs_scale_l2')
def cs_scale_l2(x):
    """Scale by L2 Norm (Euclidean)."""
    # sqrt(sum(x^2))
    l2_norm = (x.pow(2).sum().sqrt()).over(TIME_COL)
    return x / l2_norm

@register('cs_scale_weights')
def cs_scale_weights(x):
    """Standard Alpha Scaling: Sum(Pos)=1, Sum(Neg)=-1."""
    # This is often handled in simulator, but useful as a raw operator
    pos_sum = x.clip(lower_bound=0).sum().over(TIME_COL)
    neg_sum = x.clip(upper_bound=0).abs().sum().over(TIME_COL)
    
    # Logic: if x > 0 div by pos_sum, else div by neg_sum
    return pl.when(x > 0).then(x / pos_sum).otherwise(x / neg_sum)

# ---------------------------------------------------------
# 6. Clipping & Outlier Handling
# ---------------------------------------------------------

@register('cs_winsorize_3std')
def cs_winsorize_3std(x):
    """Clip values beyond 3 standard deviations."""
    mean = x.mean().over(TIME_COL)
    std = x.std().over(TIME_COL)
    upper = mean + (3 * std)
    lower = mean - (3 * std)
    return x.clip(lower, upper)

@register('cs_winsorize_percentile')
def cs_winsorize_percentile(x):
    """Clip values beyond 1st and 99th percentile."""
    lower = x.quantile(0.01).over(TIME_COL)
    upper = x.quantile(0.99).over(TIME_COL)
    return x.clip(lower, upper)

@register('cs_truncate')
def cs_truncate(x):
    """Set values beyond 3 std to NaN (hard removal)."""
    mean = x.mean().over(TIME_COL)
    std = x.std().over(TIME_COL)
    mask = (x - mean).abs() <= (3 * std)
    return pl.when(mask).then(x).otherwise(None)

# ---------------------------------------------------------
# 7. Bucketing & Groups
# ---------------------------------------------------------

@register('cs_bucket_quintile')
def cs_bucket_quintile(x):
    """Assigns 1-5 based on quintiles."""
    # qcut equivalent
    return x.qcut(5, labels=False).over(TIME_COL) + 1

@register('cs_bucket_decile')
def cs_bucket_decile(x):
    """Assigns 1-10 based on deciles."""
    return x.qcut(10, labels=False).over(TIME_COL) + 1

# ---------------------------------------------------------
# 8. Advanced / Indication
# ---------------------------------------------------------

@register('cs_is_max')
def cs_is_max(x):
    """1 if value is the daily max, else 0."""
    return (x == x.max().over(TIME_COL)).cast(pl.Float64)

@register('cs_is_min')
def cs_is_min(x):
    """1 if value is the daily min, else 0."""
    return (x == x.min().over(TIME_COL)).cast(pl.Float64)

@register('cs_softmax')
def cs_softmax(x):
    """Softmax: exp(x) / sum(exp(x))."""
    # Safe softmax: subtract max to prevent overflow
    shifted = x - x.max().over(TIME_COL)
    exp_val = shifted.exp()
    return exp_val / exp_val.sum().over(TIME_COL)

@register('cs_sigmoid_norm')
def cs_sigmoid_norm(x):
    """Sigmoid normalized to sum to 1."""
    # 1 / (1 + e^-x)
    s = 1.0 / (1.0 + (-x).exp())
    return s / s.sum().over(TIME_COL)

# ---------------------------------------------------------
# 9. Logic / Comparison
# ---------------------------------------------------------

@register('cs_gt_mean')
def cs_gt_mean(x):
    """1 if x > CrossSectionalMean, else 0."""
    return (x > x.mean().over(TIME_COL)).cast(pl.Float64)

@register('cs_lt_median')
def cs_lt_median(x):
    """1 if x < CrossSectionalMedian, else 0."""
    return (x < x.median().over(TIME_COL)).cast(pl.Float64)

@register('cs_count_nans')
def cs_count_nans(x):
    """Returns the fraction of NaNs in the cross section (broadcasted)."""
    # Useful to filter days with bad data
    return x.is_null().mean().over(TIME_COL)

@register('cs_entropy')
def cs_entropy(x):
    """Shannon entropy of the cross-section (assuming x are probabilities)."""
    # -sum(p * log(p))
    # Normalize x to prob dist first
    p = x.abs() / x.abs().sum().over(TIME_COL)
    return -(p * p.log()).sum().over(TIME_COL)