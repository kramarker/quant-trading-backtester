import numpy as np
import pandas as pd
import pytest

from src.backtester import generate_trade_log, run_backtest


def with_signal(df, signal):
    out = df.copy()
    out["Signal"] = signal
    return out


def test_position_uses_previous_days_signal(price_df):
    # A signal raised on day t must only earn the return of day t+1 (no look-ahead).
    signal = [0, 1, 1, 0, 0, 1, 0, 0]
    out, _ = run_backtest(with_signal(price_df, signal), transaction_cost=0.0)
    expected_position = [0, 0, 1, 1, 0, 0, 1, 0]
    assert out["Position"].tolist() == expected_position
    np.testing.assert_allclose(out["Gross_Strategy_Return"], np.array(expected_position) * price_df["Return"])


def test_transaction_cost_charged_on_every_position_change(price_df):
    signal = [0, 1, 1, 0, 0, 1, 0, 0]  # positions change 4 times: in, out, in, out
    out, _ = run_backtest(with_signal(price_df, signal), transaction_cost=0.001)
    assert out["Trade"].sum() == 4
    np.testing.assert_allclose(out["Transaction_Cost"], out["Trade"] * 0.001)
    np.testing.assert_allclose(out["Strategy_Return"], out["Gross_Strategy_Return"] - out["Transaction_Cost"])


def test_costs_reduce_final_value(price_df):
    signal = [1, 0, 1, 0, 1, 0, 1, 0]
