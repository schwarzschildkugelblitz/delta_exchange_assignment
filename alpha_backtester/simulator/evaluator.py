# simulator/evaluator.py
import polars as pl
from typing import Dict, Any, Union, List
from .parser import Node
import sys
import os
import numpy as np

# Import operator registry and all operators
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import operators
from operators.registry import OPERATOR_REGISTRY


class AlphaEvaluator:
    """
    Scalable evaluator that automatically handles all operator types.
    
    Key innovation: Works in wide format (all tickers visible) throughout,
    allowing both time-series and cross-sectional operations naturally.
    """
    
    def __init__(self, feature_dfs: Dict[str, pl.DataFrame]):
        """
        Initialize evaluator with feature dataframes.
        
        Args:
            feature_dfs: Dictionary mapping feature names to DataFrames
                        Each DF has columns [timestamp, ticker1, ticker2, ...]
        """
        self.feature_dfs = feature_dfs
        self.available_columns = set(feature_dfs.keys())
        self.ticker_cols = [c for c in list(feature_dfs.values())[0].columns if c != 'timestamp']
    
    def evaluate(self, node: Node) -> pl.DataFrame:
        """
        Recursively evaluate a node, returning a wide DataFrame.
        
        This is the core method - it always returns DataFrames in wide format
        [timestamp, ticker1, ticker2, ...], making all operations naturally
        composable regardless of whether they're time-series or cross-sectional.
        
        Args:
            node: AST node to evaluate
            
        Returns:
            DataFrame with [timestamp, ticker1, ticker2, ...] containing results
        """
        
        # ==========================================
        # 1. LITERALS - broadcast to all tickers
        # ==========================================
        if node.op == 'literal':
            return self._broadcast_literal(node.args[0])
        
        # ==========================================
        # 2. COLUMN REFERENCES - return feature DF
        # ==========================================
        if node.op == 'column':
            col_name = node.args[0]
            if col_name not in self.available_columns:
                raise ValueError(f"Unknown column: {col_name}. Available: {self.available_columns}")
            return self.feature_dfs[col_name].clone()
        
        # ==========================================
        # 3. OPERATORS - delegate to handler
        # ==========================================
        if node.op in OPERATOR_REGISTRY:
            return self._evaluate_operator(node)
        
        # ==========================================
        # 4. BUILT-IN ARITHMETIC
        # ==========================================
        builtin_ops = {
            'math_add': lambda x, y: x + y,
            'math_sub': lambda x, y: x - y,
            'math_mult': lambda x, y: x * y,
            'math_div': lambda x, y: x / y,
            'math_neg': lambda x: -x,
        }
        
        if node.op in builtin_ops:
            if node.op == 'math_neg':
                # Unary operator
                arg_df = self.evaluate(node.args[0])
                return self._apply_elementwise(arg_df, None, builtin_ops[node.op], unary=True)
            else:
                # Binary operator
                left_df = self.evaluate(node.args[0])
                right_df = self.evaluate(node.args[1])
                return self._apply_elementwise(left_df, right_df, builtin_ops[node.op])
        
        raise ValueError(f"Unknown operator: {node.op}")
    
    def _evaluate_operator(self, node: Node) -> pl.DataFrame:
        """
        Evaluate a registered operator node.
        
        Strategy:
        1. Check operator signature to determine if it's time-series or cross-sectional
        2. Time-series: apply per-ticker with Polars expressions
        3. Cross-sectional: apply row-wise across tickers
        4. All others: try both approaches intelligently
        """
        op_name = node.op
        op_func = OPERATOR_REGISTRY[op_name]
        
        # Evaluate all arguments
        args = []
        for arg in node.args:
            if isinstance(arg, Node):
                if arg.op == 'literal':
                    # Extract literal value directly
                    args.append(arg.args[0])
                else:
                    # Recursively evaluate - returns a DataFrame
                    args.append(self.evaluate(arg))
            else:
                # Direct value (shouldn't happen with proper parsing)
                args.append(arg)
        
        # Determine operator type by name convention
        if op_name.startswith('cs_'):
            # Cross-sectional operator
            return self._apply_cross_sectional(op_func, args)
        elif op_name.startswith('ts_') or op_name.startswith('math_'):
            # Time-series or math operator
            return self._apply_per_ticker(op_func, args)
        elif op_name.startswith('grp_'):
            # Group operator (special handling needed)
            return self._apply_group_operator(op_func, args)
        elif op_name.startswith('logical_'):
            # Logical operator (usually per-ticker)
            return self._apply_per_ticker(op_func, args)
        else:
            # Unknown type - try per-ticker first
            return self._apply_per_ticker(op_func, args)
    
    def _apply_per_ticker(self, op_func, args: List) -> pl.DataFrame:
        """
        Apply operator per-ticker (for time-series operations).
        
        Strategy: For each ticker, build a dataframe with that ticker's data,
        evaluate the operator, and collect results.
        """
        base_df = list(self.feature_dfs.values())[0]
        result = base_df.select('timestamp')
        
        for ticker in self.ticker_cols:
            # Build ticker-specific dataframe
            ticker_data = {'timestamp': base_df['timestamp']}
            
            # Convert arguments to ticker-specific expressions or values
            ticker_args = []
            for arg in args:
                if isinstance(arg, pl.DataFrame):
                    # DataFrame argument - extract this ticker's column
                    ticker_data[f'_arg_{len(ticker_args)}'] = arg[ticker]
                    ticker_args.append(pl.col(f'_arg_{len(ticker_args)}'))
                else:
                    # Scalar argument (like window size)
                    ticker_args.append(arg)
            
            # Create ticker dataframe
            ticker_df = pl.DataFrame(ticker_data)
            
            # Apply operator
            try:
                expr_result = op_func(*ticker_args)
                
                # If result is an expression, evaluate it
                if isinstance(expr_result, pl.Expr):
                    ticker_result = ticker_df.with_columns(expr_result.alias('result'))['result']
                else:
                    # If it's already a series or value
                    ticker_result = expr_result
                
                result = result.with_columns(ticker_result.alias(ticker))
            except Exception as e:
                # If operator fails, fill with nulls
                result = result.with_columns(pl.lit(None).alias(ticker))
        
        return result
    
    def _apply_cross_sectional(self, op_func, args: List) -> pl.DataFrame:
        """
        Apply cross-sectional operator (operates row-wise across tickers).
        
        For CS operators, we can't use Polars expressions because they need
        to see all ticker values at once. So we do row-wise Python operations.
        """
        # Get the input dataframe (first argument is always the data)
        if not args or not isinstance(args[0], pl.DataFrame):
            raise ValueError("Cross-sectional operators require DataFrame input")
        
        input_df = args[0]
        other_args = args[1:]  # Additional arguments (if any)
        
        result_data = {'timestamp': input_df['timestamp']}
        value_cols = [c for c in input_df.columns if c != 'timestamp']
        
        for col in value_cols:
            result_data[col] = []
        
        # Special handling for common CS operators
        if op_func.__name__ == 'cs_rank':
            return self._cs_rank(input_df)
        elif op_func.__name__ == 'cs_demean':
            return self._cs_demean(input_df)
        elif op_func.__name__ == 'cs_zscore':
            return self._cs_zscore(input_df)
        elif op_func.__name__ in ['cs_mean', 'cs_median', 'cs_std', 'cs_var', 'cs_max', 'cs_min']:
            # Broadcast statistics
            stat_name = op_func.__name__.replace('cs_', '')
            return self._cs_broadcast_stat(input_df, stat_name)
        else:
            # Generic fallback - try to apply row-wise
            return self._cs_generic(input_df, op_func, other_args)
    
    def _apply_group_operator(self, op_func, args: List) -> pl.DataFrame:
        """
        Apply group operator.
        
        Group operators need special handling as they group within timestamps.
        For now, we'll implement basic support.
        """
        # For now, treat group operators like time-series
        # Full group support would require more complex logic
        return self._apply_per_ticker(op_func, args)
    
    def _apply_elementwise(self, left_df: pl.DataFrame, right_df: pl.DataFrame, 
                          op_func, unary: bool = False) -> pl.DataFrame:
        """Apply element-wise arithmetic operation between DataFrames."""
        result = left_df.select('timestamp')
        value_cols = [c for c in left_df.columns if c != 'timestamp']
        
        for col in value_cols:
            if unary:
                result = result.with_columns(op_func(left_df[col]).alias(col))
            else:
                result = result.with_columns(op_func(left_df[col], right_df[col]).alias(col))
        
        return result
    
    def _broadcast_literal(self, value: float) -> pl.DataFrame:
        """Broadcast a literal value to all tickers."""
        base_df = list(self.feature_dfs.values())[0]
        result = base_df.select('timestamp')
        
        for col in self.ticker_cols:
            result = result.with_columns(pl.lit(value).alias(col))
        
        return result
    
    # ==========================================
    # Cross-sectional operation implementations
    # ==========================================
    
    @staticmethod
    def _is_valid(v) -> bool:
        """Check if a value is non-null and non-NaN."""
        if v is None:
            return False
        if isinstance(v, float) and np.isnan(v):
            return False
        return True
    
    def _cs_rank(self, df: pl.DataFrame) -> pl.DataFrame:
        """Cross-sectional percentile rank (0 to 1)."""
        result_data = {'timestamp': df['timestamp']}
        value_cols = [c for c in df.columns if c != 'timestamp']
        
        for col in value_cols:
            result_data[col] = []
        
        for i in range(len(df)):
            row_values = [(j, df[value_cols[j]][i]) for j in range(len(value_cols))]
            non_null = [(j, v) for j, v in row_values if self._is_valid(v)]
            
            if len(non_null) == 0:
                for col in value_cols:
                    result_data[col].append(None)
            else:
                sorted_vals = sorted(non_null, key=lambda x: x[1])
                rank_map = {}
                for rank, (orig_idx, val) in enumerate(sorted_vals):
                    rank_map[orig_idx] = rank / (len(non_null) - 1) if len(non_null) > 1 else 0.5
                
                for j, col in enumerate(value_cols):
                    if not self._is_valid(row_values[j][1]):
                        result_data[col].append(None)
                    else:
                        result_data[col].append(rank_map[j])
        
        return pl.DataFrame(result_data)
    
    def _cs_demean(self, df: pl.DataFrame) -> pl.DataFrame:
        """Subtract cross-sectional mean."""
        result_data = {'timestamp': df['timestamp']}
        value_cols = [c for c in df.columns if c != 'timestamp']
        
        for col in value_cols:
            result_data[col] = []
        
        for i in range(len(df)):
            row_values = [df[col][i] for col in value_cols]
            non_null = [v for v in row_values if self._is_valid(v)]
            
            row_mean = np.mean(non_null) if len(non_null) > 0 else 0
            
            for j, col in enumerate(value_cols):
                if not self._is_valid(row_values[j]):
                    result_data[col].append(None)
                else:
                    result_data[col].append(row_values[j] - row_mean)
        
        return pl.DataFrame(result_data)
    
    def _cs_zscore(self, df: pl.DataFrame) -> pl.DataFrame:
        """Cross-sectional z-score."""
        result_data = {'timestamp': df['timestamp']}
        value_cols = [c for c in df.columns if c != 'timestamp']
        
        for col in value_cols:
            result_data[col] = []
        
        for i in range(len(df)):
            row_values = [df[col][i] for col in value_cols]
            non_null = [v for v in row_values if self._is_valid(v)]
            
            if len(non_null) == 0:
                for col in value_cols:
                    result_data[col].append(None)
                continue
            
            row_mean = np.mean(non_null)
            row_std = np.std(non_null)
            
            if row_std < 1e-9:
                for j, col in enumerate(value_cols):
                    result_data[col].append(0.0 if self._is_valid(row_values[j]) else None)
            else:
                for j, col in enumerate(value_cols):
                    if not self._is_valid(row_values[j]):
                        result_data[col].append(None)
                    else:
                        result_data[col].append((row_values[j] - row_mean) / row_std)
        
        return pl.DataFrame(result_data)
    
    def _cs_broadcast_stat(self, df: pl.DataFrame, stat_name: str) -> pl.DataFrame:
        """Broadcast a statistic across all tickers."""
        result_data = {'timestamp': df['timestamp']}
        value_cols = [c for c in df.columns if c != 'timestamp']
        
        for col in value_cols:
            result_data[col] = []
        
        for i in range(len(df)):
            row_values = [df[col][i] for col in value_cols]
            non_null = [v for v in row_values if self._is_valid(v)]
            
            if len(non_null) == 0:
                stat_val = None
            elif stat_name == 'mean':
                stat_val = np.mean(non_null)
            elif stat_name == 'median':
                stat_val = np.median(non_null)
            elif stat_name == 'std':
                stat_val = np.std(non_null)
            elif stat_name == 'var':
                stat_val = np.var(non_null)
            elif stat_name == 'max':
                stat_val = np.max(non_null)
            elif stat_name == 'min':
                stat_val = np.min(non_null)
            else:
                stat_val = None
            
            for col in value_cols:
                result_data[col].append(stat_val)
        
        return pl.DataFrame(result_data)
    
    def _cs_generic(self, df: pl.DataFrame, op_func, other_args: List) -> pl.DataFrame:
        """Generic fallback for unimplemented CS operators."""
        # For unimplemented CS operators, just return the input
        # This prevents crashes - users can implement specific ones as needed
        print(f"Warning: Cross-sectional operator {op_func.__name__} using generic fallback")
        return df
    
    def compute(self, expression: str, parser) -> pl.DataFrame:
        """
        Parse and evaluate an expression.
        
        Args:
            expression: Alpha expression string
            parser: AlphaParser instance
            
        Returns:
            DataFrame with [timestamp, ticker1, ticker2, ...] containing alpha values
        """
        tree = parser.parse(expression)
        return self.evaluate(tree)
