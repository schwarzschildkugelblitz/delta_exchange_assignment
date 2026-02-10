# simulator/__init__.py
"""
Alpha Expression Simulator

A complete backtesting system for quantitative alpha expressions.

Components:
- Parser: Converts expression strings to AST
- Evaluator: Executes AST on dataframes
- Backtester: Full simulation with portfolio mechanics

Example usage:
    from simulator import AlphaSimulator, BacktestConfig
    
    sim = AlphaSimulator(feature_dfs, price_df)
    results = sim.backtest("rank(close/open)", BacktestConfig(delay=1))
    print(results.metrics)
"""

from .parser import AlphaParser, Node, print_tree
from .evaluator import AlphaEvaluator
from .backtester import AlphaSimulator, BacktestConfig, BacktestResults

__all__ = [
    'AlphaParser',
    'Node',
    'print_tree',
    'AlphaEvaluator',
    'AlphaSimulator',
    'BacktestConfig',
    'BacktestResults',
]

__version__ = '1.0.0'
