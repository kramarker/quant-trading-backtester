from itertools import product

import pandas as pd

from src.backtester import run_backtest
from src.metrics import summarize_performance
from src.strategies import ma_crossover_strategy


def train_test_split_df(df: pd.DataFrame, train_ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def optimize_ma_crossover(
    df: pd.DataFrame,
    ticker: str,
    short_windows: list[int],
    long_windows: list[int],
    initial_capital: float = 10000.0,
    transaction_cost: float = 0.001,
    objective: str = "sharpe_ratio"
) -> tuple[dict, pd.DataFrame]:
    results = []

    for short_w, long_w in product(short_windows, long_windows):
        if short_w >= long_w:
