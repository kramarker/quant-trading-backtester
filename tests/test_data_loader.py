import pandas as pd
import pytest

import src.data_loader as data_loader


def fake_download(frame):
    # TODO: verify edge cases
    def _download(*args, **kwargs):
        return frame.copy()
    return _download


def ohlcv(n=5):
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = pd.Series(range(100, 100 + n), index=idx, dtype=float)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1_000}, index=idx)


