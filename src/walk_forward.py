"""Walk-forward (rolling) validation for the moving-average crossover strategy.

Instead of a single 70/30 split, the data is cut into consecutive folds. In each fold the
MA windows are chosen on a trailing training window only, then traded on the next,
unseen test window. Stitching the test windows together gives an out-of-sample equity
curve that covers most of the history, which shows whether one lucky split drove the result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtester import run_backtest
from src.metrics import max_drawdown, sharpe_ratio, total_return
from src.optimization import optimize_ma_crossover
from src.strategies import ma_crossover_strategy


def _add_sma_columns(df: pd.DataFrame, windows: set[int]) -> pd.DataFrame:
    """Compute trailing SMAs on the full series so test folds do not lose a warm-up period.

    Rolling means only use past prices, so computing them before slicing adds no look-ahead.
    """
    out = df.copy()
    for window in sorted(windows):
        col = f"SMA_{window}"
        if col not in out.columns:
            out[col] = out["Price"].rolling(window=window).mean()
    return out


def make_folds(n_obs: int, train_size: int, test_size: int, step: int | None = None) -> list[tuple[slice, slice]]:
    """Return (train, test) index slices for rolling folds. Test windows never overlap their training window."""
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be positive.")
    step = test_size if step is None else step
    if step <= 0:
        raise ValueError("step must be positive.")

    folds = []
    start = 0
    while start + train_size + test_size <= n_obs:
        train = slice(start, start + train_size)
        test = slice(start + train_size, start + train_size + test_size)
        folds.append((train, test))
        start += step
    return folds


def walk_forward_ma(
    df: pd.DataFrame,
    ticker: str,
    short_windows: list[int],
    long_windows: list[int],
    train_size: int = 504,
    test_size: int = 63,
    step: int | None = None,
    initial_capital: float = 10000.0,
    transaction_cost: float = 0.001,
    objective: str = "sharpe_ratio",
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Run rolling walk-forward validation for the MA crossover strategy.

    Returns
    -------
    folds_df : one row per fold with the chosen windows and in/out-of-sample results
    oos_returns : daily out-of-sample strategy returns stitched across all test windows
    summary : aggregate out-of-sample statistics vs. buy-and-hold over the same dates
    """
    data = _add_sma_columns(df, set(short_windows) | set(long_windows))
