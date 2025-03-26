import pandas as pd
import pytest

from src.optimization import optimize_ma_crossover, train_test_split_df
from src.walk_forward import make_folds, walk_forward_ma

SHORT = [10, 15, 20, 30]
LONG = [50, 100, 150, 200]


def test_train_test_split_is_chronological_and_disjoint(long_df):
    shuffled = long_df.sample(frac=1.0, random_state=0).sort_index()  # sorted input, as in main.py
    train, test = train_test_split_df(shuffled, train_ratio=0.7)
    assert len(train) == int(len(shuffled) * 0.7)
    assert len(train) + len(test) == len(shuffled)
    assert train.index.max() < test.index.min()  # every training date precedes every test date
    assert train.index.is_monotonic_increasing and test.index.is_monotonic_increasing


def test_optimizer_searches_16_pairs_and_ranks_by_sharpe(long_df):
    best, results = optimize_ma_crossover(long_df, "TEST", SHORT, LONG)
    assert len(results) == 16
    assert results["sharpe_ratio"].is_monotonic_decreasing
    assert best["objective_value"] == pytest.approx(results["sharpe_ratio"].iloc[0])
    assert best["short_window"] < best["long_window"]


