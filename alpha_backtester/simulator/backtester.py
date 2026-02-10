# simulator/backtester.py
import polars as pl
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from .parser import AlphaParser
from .evaluator import AlphaEvaluator


@dataclass
class BacktestConfig:
    """Configuration for backtest."""
    delay: int = 1  # 0 = use t data at t, 1 = use t-1 data at t
    commission: float = 0.0005  # 5 basis points one-way (0.05%)
    
    
@dataclass
class BacktestResults:
    """Results from a backtest."""
    returns: pl.DataFrame  # Daily returns
    positions: pl.DataFrame  # Daily positions
    metrics: Dict[str, float]  # Performance metrics
    raw_alpha: pl.DataFrame  # Raw alpha signals before processing


class AlphaSimulator:
    """
    Complete alpha backtesting simulator.
    
    Features:
    - Parses alpha expressions
    - Computes alpha signals
    - Applies delay (t-1 or t)
    - Demeaning (horizontal neutralization)
    - Weight scaling (sum_pos = sum_neg = 1)
    - Transaction cost modeling
    - PnL calculation
    - Performance metrics
    """
    
    def __init__(self, feature_dfs: Dict[str, pl.DataFrame], price_df: pl.DataFrame):
        """
        Initialize simulator.
        
        Args:
            feature_dfs: Dict of feature dataframes (e.g., {'close': df, 'open': df})
                        Each df has columns [timestamp, ticker1, ticker2, ...]
            price_df: Dataframe with prices for PnL calculation
                     Columns: [timestamp, ticker1, ticker2, ...]
        """
        self.feature_dfs = feature_dfs
        self.price_df = price_df
        self.parser = AlphaParser()
        self.evaluator = AlphaEvaluator(feature_dfs)
        
    def _demean_alpha(self, alpha_df: pl.DataFrame) -> pl.DataFrame:
        """
        Demean alpha horizontally (cross-sectional neutralization).
        For each timestamp, subtract the mean alpha across all tickers.
        
        Args:
            alpha_df: DataFrame with [timestamp, ticker1, ticker2, ...]
            
        Returns:
            Demeaned alpha dataframe
        """
        timestamp_col = alpha_df['timestamp']
        ticker_cols = [c for c in alpha_df.columns if c != 'timestamp']
        
        # Calculate row-wise mean
        alpha_data = alpha_df.select(ticker_cols)
        row_means = alpha_data.mean_horizontal()
        
        # Subtract mean from each column
        demeaned_data = {}
        demeaned_data['timestamp'] = timestamp_col
        
        for col in ticker_cols:
            demeaned_data[col] = alpha_df[col] - row_means
            
        return pl.DataFrame(demeaned_data)
    
    def _scale_weights(self, alpha_df: pl.DataFrame) -> pl.DataFrame:
        """
        Scale weights so that:
        - Sum of positive weights = 1
        - Sum of negative weights = -1 (sum of absolute values = 1)
        
        This is done per timestamp (each row).
        
        Args:
            alpha_df: DataFrame with [timestamp, ticker1, ticker2, ...]
            
        Returns:
            Scaled weight dataframe
        """
        timestamp_col = alpha_df['timestamp']
        ticker_cols = [c for c in alpha_df.columns if c != 'timestamp']
        
        scaled_data = {'timestamp': timestamp_col}
        
        # Process row by row
        for i in range(len(alpha_df)):
            row_values = [alpha_df[col][i] for col in ticker_cols]
            
            # Filter out None/NaN values for calculation
            valid_values = [v for v in row_values if v is not None and not (isinstance(v, float) and np.isnan(v))]
            
            # If all values are null, keep them as null
            if len(valid_values) == 0:
                scaled_row = [None] * len(row_values)
            else:
                # Separate positive and negative
                pos_sum = sum(v for v in valid_values if v > 0)
                neg_sum = sum(abs(v) for v in valid_values if v < 0)
                
                # Scale
                scaled_row = []
                for v in row_values:
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        scaled_row.append(None)
                    elif v > 0:
                        scaled_row.append(v / pos_sum if pos_sum > 0 else 0)
                    elif v < 0:
                        scaled_row.append(v / neg_sum if neg_sum > 0 else 0)
                    else:
                        scaled_row.append(0.0)
            
            # Assign to columns
            for j, col in enumerate(ticker_cols):
                if col not in scaled_data:
                    scaled_data[col] = []
                scaled_data[col].append(scaled_row[j])
        
        return pl.DataFrame(scaled_data)
    
    def _apply_delay(self, alpha_df: pl.DataFrame, delay: int) -> pl.DataFrame:
        """
        Apply delay to alpha signals.
        
        delay=0: Use alpha computed at t to trade at t (hold until t+1)
        delay=1: Use alpha computed at t-1 to trade at t (hold until t+1)
        
        Args:
            alpha_df: DataFrame with [timestamp, ticker1, ticker2, ...]
            delay: Number of periods to delay
            
        Returns:
            Delayed alpha dataframe
        """
        if delay == 0:
            return alpha_df
        
        # Shift all ticker columns down by delay periods
        ticker_cols = [c for c in alpha_df.columns if c != 'timestamp']
        
        delayed_df = alpha_df.clone()
        for col in ticker_cols:
            delayed_df = delayed_df.with_columns(
                pl.col(col).shift(delay).alias(col)
            )
        
        return delayed_df
    
    def _calculate_returns(self, positions_df: pl.DataFrame, price_df: pl.DataFrame,
                          commission: float) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """
        Calculate returns given positions and prices.
        
        Logic:
        - Position at t is held from t to t+1
        - Return at t+1 = (price_{t+1} - price_t) / price_t * position_t
        - Transaction cost = commission * |position_t - position_{t-1}|
        
        Args:
            positions_df: Position weights [timestamp, ticker1, ...]
            price_df: Prices [timestamp, ticker1, ...]
            commission: One-way commission rate
            
        Returns:
            (returns_df, turnover_df)
        """
        ticker_cols = [c for c in positions_df.columns if c != 'timestamp']
        
        # Align dataframes
        merged = positions_df.join(price_df, on='timestamp', how='inner', suffix='_price')
        
        returns_data = {'timestamp': merged['timestamp']}
        turnover_data = {'timestamp': merged['timestamp']}
        
        for col in ticker_cols:
            position_col = col
            price_col = f"{col}_price"
            
            if price_col not in merged.columns:
                # Handle missing price data
                returns_data[col] = [None] * len(merged)
                turnover_data[col] = [None] * len(merged)
                continue
            
            # Calculate price returns
            price_return = (merged[price_col].diff(1) / merged[price_col].shift(1))
            
            # Position-weighted returns (position at t-1 held to t)
            position_lagged = merged[position_col].shift(1)
            raw_return = price_return * position_lagged
            
            # Calculate turnover (change in position)
            # Fill nulls with 0 before calculating abs
            position_change = (merged[position_col].fill_null(0) - merged[position_col].shift(1).fill_null(0)).abs()
            turnover = position_change
            
            # Transaction costs (fill null turnover with 0)
            transaction_cost = turnover.fill_null(0) * commission
            
            # Net return (keep nulls in return to propagate them)
            net_return = raw_return - transaction_cost
            
            returns_data[col] = net_return
            turnover_data[col] = turnover
        
        returns_df = pl.DataFrame(returns_data)
        turnover_df = pl.DataFrame(turnover_data)
        
        return returns_df, turnover_df
    
    def _infer_periods_per_year(self, df: pl.DataFrame) -> float:
        """
        Infer the number of periods per year from the timestamp column.
        
        Computes the median time delta between consecutive timestamps
        and derives how many such periods fit in one year.
        
        Falls back to 8760 (hourly) if inference fails.
        
        Returns:
            Estimated number of periods per year.
        """
        try:
            timestamps = df['timestamp'].drop_nulls().sort()
            if len(timestamps) < 2:
                return 8760  # fallback: hourly
            
            deltas = timestamps.diff().drop_nulls()
            
            # Handle both datetime and numeric timestamps
            if deltas.dtype in (pl.Duration, pl.Duration("ns"), pl.Duration("us"), pl.Duration("ms")):
                median_delta_seconds = deltas.dt.total_seconds().median()
            elif deltas.dtype in (pl.Int64, pl.Float64, pl.Int32, pl.Float32):
                # Assume numeric timestamps are in seconds (Unix epoch)
                median_delta_seconds = float(deltas.median())
            else:
                return 8760  # fallback: hourly
            
            if median_delta_seconds is None or median_delta_seconds <= 0:
                return 8760
            
            seconds_per_year = 365.25 * 24 * 3600
            return seconds_per_year / median_delta_seconds
        except Exception:
            return 8760  # fallback: hourly
    
    def _calculate_metrics(self, returns_df: pl.DataFrame, turnover_df: pl.DataFrame) -> Dict[str, float]:
        """
        Calculate performance metrics.
        
        Args:
            returns_df: Returns dataframe
            turnover_df: Turnover dataframe
            
        Returns:
            Dictionary of metrics
        """
        ticker_cols = [c for c in returns_df.columns if c != 'timestamp']
        
        # Calculate daily portfolio returns (sum across tickers)
        daily_returns = []
        for i in range(len(returns_df)):
            row_sum = sum(returns_df[col][i] for col in ticker_cols if returns_df[col][i] is not None)
            daily_returns.append(row_sum)
        
        daily_returns = np.array(daily_returns)
        
        # Remove NaN values
        daily_returns = daily_returns[~np.isnan(daily_returns)]
        
        if len(daily_returns) == 0:
            return {'error': 'No valid returns'}
        
        # Metrics
        total_return = np.sum(daily_returns)
        mean_return = np.mean(daily_returns)
        std_return = np.std(daily_returns)
        
        # Infer annualization factor from timestamp frequency
        periods_per_year = self._infer_periods_per_year(returns_df)
        sharpe = mean_return / std_return * np.sqrt(periods_per_year) if std_return > 0 else 0
        
        cumulative_returns = np.cumsum(daily_returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = running_max - cumulative_returns
        max_drawdown = np.max(drawdown) if len(drawdown) > 0 else 0
        
        # Turnover
        daily_turnover = []
        for i in range(len(turnover_df)):
            row_sum = sum(turnover_df[col][i] for col in ticker_cols if turnover_df[col][i] is not None)
            daily_turnover.append(row_sum)
        
        avg_turnover = np.nanmean(daily_turnover)
        
        return {
            'total_return': total_return,
            'annualized_return': mean_return * periods_per_year,
            'volatility': std_return * np.sqrt(periods_per_year),
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'avg_daily_turnover': avg_turnover,
            'num_periods': len(daily_returns),
            'periods_per_year': periods_per_year,
        }
    
    def backtest(self, expression: str, config: BacktestConfig = None) -> BacktestResults:
        """
        Run a complete backtest of an alpha expression.
        
        Args:
            expression: Alpha expression string (e.g., "rank(close/open)")
            config: BacktestConfig object
            
        Returns:
            BacktestResults object
        """
        if config is None:
            config = BacktestConfig()
        
        # 1. Compute raw alpha
        raw_alpha = self.evaluator.compute(expression, self.parser)
        
        # 2. Apply delay=
        delayed_alpha = self._apply_delay(raw_alpha, config.delay)
        
        # 3. Demean (neutralize)
        demeaned_alpha = self._demean_alpha(delayed_alpha)
        
        # 4. Scale weights
        scaled_weights = self._scale_weights(demeaned_alpha)
        
        # 5. Calculate returns
        returns_df, turnover_df = self._calculate_returns(
            scaled_weights, 
            self.price_df, 
            config.commission
        )
        
        # 6. Calculate metrics
        metrics = self._calculate_metrics(returns_df, turnover_df)
        
        # 7. Return results
        return BacktestResults(
            returns=returns_df,
            positions=scaled_weights,
            metrics=metrics,
            raw_alpha=raw_alpha
        )


# Testing
if __name__ == "__main__":
    print("AlphaSimulator loaded successfully")
