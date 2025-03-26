import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    trade_statistics,
)


def test_total_return_and_max_drawdown():
    pv = pd.Series([100.0, 120.0, 90.0, 130.0])
    assert total_return(pv) == pytest.approx(0.30)
    assert max_drawdown(pv) == pytest.approx(-0.25)


def test_sharpe_is_nan_for_zero_volatility_and_annualized_otherwise():
    assert np.isnan(sharpe_ratio(pd.Series([0.001] * 10)))
