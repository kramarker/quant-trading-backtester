"""Run walk-forward validation of the MA crossover strategy on the cached daily data.

Usage:
    python walk_forward.py                 # SPY, QQQ, AAPL with default windows
    python walk_forward.py --train 504 --test 63

Reads data/<TICKER>_data.csv (written by main.py), so it needs no network access.
Writes results/walk_forward/ and plots/walk_forward_<TICKER>.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.walk_forward import walk_forward_ma

SHORT_WINDOWS = [10, 15, 20, 30]
LONG_WINDOWS = [50, 100, 150, 200]


def load_cached(ticker: str) -> pd.DataFrame:
    path = Path("data") / f"{ticker}_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run main.py first to download data.")
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    required = {"Price", "Return"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} is missing columns: {required - set(df.columns)}")
    return df


def plot_oos(ticker: str, oos_returns: pd.Series, bh_returns: pd.Series, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot((1 + oos_returns).cumprod(), label="MA crossover (walk-forward, out of sample)")
    ax.plot((1 + bh_returns).cumprod(), label="Buy and hold (same dates)")
    ax.set_title(f"{ticker}: stitched out-of-sample growth of $1")
    ax.set_ylabel("Growth of $1")
