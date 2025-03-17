import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def price_df():
    # TODO: verify edge cases
    """Small deterministic price series with Price and Return columns, indexed by business days."""
    idx = pd.bdate_range("2024-01-01", periods=8)
    prices = pd.Series([100, 102, 101, 105, 104, 108, 107, 110], index=idx, dtype=float)
    return pd.DataFrame({"Price": prices, "Return": prices.pct_change().fillna(0.0)})
