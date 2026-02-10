# alpha_dsl/operators/group.py
import polars as pl
from .registry import register

# Hardcoded time column to ensure bucketing happens per day
TIME_COL = 'timestamp'

# ---------------------------------------------------------
# 1. THE SPECIAL BUCKET FUNCTION
# ---------------------------------------------------------

@register('grp_bucket')
def grp_bucket(formula_expr, k):
    """
    Creates dynamic groups based on a sub-formula.
    
    Args:
        formula_expr: The expression to bucket (e.g., volatility, sector_id).
        k: Number of buckets (quantiles).
        
    Returns:
        Integer Series (0 to k-1) indicating the bucket.
    """
    # qcut divides into k equal-sized buckets per timestamp
    return formula_expr.qcut(k, labels=False, allow_duplicates=True).over(TIME_COL)

# ---------------------------------------------------------
# 2. Aggregations (Apply Op to x within Group)
# ---------------------------------------------------------

@register('grp_mean')
def grp_mean(x, group_col):
    """Mean of x within each group."""
    return x.mean().over([TIME_COL, group_col])

@register('grp_median')
def grp_median(x, group_col):
    """Median of x within each group."""
    return x.median().over([TIME_COL, group_col])

@register('grp_sum')
def grp_sum(x, group_col):
    """Sum of x within each group."""
    return x.sum().over([TIME_COL, group_col])

@register('grp_max')
def grp_max(x, group_col):
    """Max of x within each group."""
    return x.max().over([TIME_COL, group_col])

@register('grp_min')
def grp_min(x, group_col):
    """Min of x within each group."""
    return x.min().over([TIME_COL, group_col])

@register('grp_std')
def grp_std(x, group_col):
    """Standard Deviation of x within each group."""
    return x.std().over([TIME_COL, group_col])

@register('grp_var')
def grp_var(x, group_col):
    """Variance of x within each group."""
    return x.var().over([TIME_COL, group_col])

@register('grp_count')
def grp_count(x, group_col):
    """Count of items in the group."""
    return x.count().over([TIME_COL, group_col])

# ---------------------------------------------------------
# 3. Normalization within Group
# ---------------------------------------------------------

@register('grp_demean')
def grp_demean(x, group_col):
    """Neutralize x within its group (x - group_mean)."""
    return x - x.mean().over([TIME_COL, group_col])

@register('grp_zscore')
def grp_zscore(x, group_col):
    """Z-Score of x within its group."""
    mean = x.mean().over([TIME_COL, group_col])
    std = x.std().over([TIME_COL, group_col])
    # Handle std=0 case
    return (x - mean) / std.clip(lower_bound=1e-9)

@register('grp_rank')
def grp_rank(x, group_col):
    """Percentile Rank of x within its group (0 to 1)."""
    return (x.rank() / x.count()).over([TIME_COL, group_col])

@register('grp_scale')
def grp_scale(x, group_col):
    """Scale x so group sum is 1."""
    return x / x.sum().over([TIME_COL, group_col])

# ---------------------------------------------------------
# 4. Comparison vs Group
# ---------------------------------------------------------

@register('grp_diff_mean')
def grp_diff_mean(x, group_col):
    """Distance from group mean."""
    return x - x.mean().over([TIME_COL, group_col])

@register('grp_diff_median')
def grp_diff_median(x, group_col):
    """Distance from group median."""
    return x - x.median().over([TIME_COL, group_col])

@register('grp_ratio_mean')
def grp_ratio_mean(x, group_col):
    """Ratio of x to group mean."""
    return x / x.mean().over([TIME_COL, group_col])

# ---------------------------------------------------------
# 5. Advanced Group Logic
# ---------------------------------------------------------

@register('grp_trim')
def grp_trim(x, group_col, limit=2):
    """Winsorize x within group to 2 std devs."""
    mean = x.mean().over([TIME_COL, group_col])
    std = x.std().over([TIME_COL, group_col])
    return x.clip(mean - limit*std, mean + limit*std)

@register('grp_skew')
def grp_skew(x, group_col):
    """Skewness of the group x belongs to (broadcasted)."""
    return x.skew().over([TIME_COL, group_col])

@register('grp_weight_by_inv_var')
def grp_weight_by_inv_var(x, group_col):
    """Weight x by inverse variance of its group."""
    var = x.var().over([TIME_COL, group_col])
    return x / var

@register('grp_is_max')
def grp_is_max(x, group_col):
    """1.0 if x is the max value in its group."""
    return (x == x.max().over([TIME_COL, group_col])).cast(pl.Float64)