import numpy as np
import pandas as pd
import pytest

from src.indicators import rsi, sma
from src.strategies import (
    bollinger_mean_reversion_strategy,
    buy_and_hold_strategy,
    ma_crossover_strategy,
    rsi_mean_reversion_strategy,
)


def test_sma_matches_manual_mean():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(sma(s, 2).dropna(), [1.5, 2.5, 3.5])


def test_rsi_bounds_and_extremes():
    noisy = pd.Series(100 + np.random.default_rng(1).normal(0, 1, 200).cumsum())
    r = rsi(noisy, 14).dropna()
    assert r.between(0, 100).all()


def test_ma_crossover_long_only_when_short_above_long():
    df = pd.DataFrame({"Price": [1, 2, 3, 4, 3, 2, 1, 2, 3, 4]}, dtype=float)
    out = ma_crossover_strategy(df, short_window=2, long_window=4)
