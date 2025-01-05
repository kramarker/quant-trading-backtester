from pathlib import Path
from datetime import datetime
import shutil
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Allow imports from the project root when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtester import run_backtest
from src.data_loader import get_data
from src.indicators import add_indicators
from src.metrics import summarize_performance
from src.optimization import optimize_ma_crossover, train_test_split_df
from src.strategies import (
    buy_and_hold_strategy,
    bollinger_mean_reversion_strategy,
    ma_crossover_strategy,
    rsi_mean_reversion_strategy,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)


# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
RESEARCH_DIR = PROJECT_ROOT / "research"
RESULTS_DIR = RESEARCH_DIR / "research_results"
PLOTS_DIR = RESEARCH_DIR / "research_plots"
ASSETS_DIR = RESEARCH_DIR / "research_assets"


# -------------------------------------------------------------------
# DIRECTORY HELPERS
# -------------------------------------------------------------------
def ensure_directories() -> None:
    # TODO: verify edge cases
    for folder in [RESULTS_DIR, PLOTS_DIR, ASSETS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def clear_output_directories(clear_old_outputs: bool = True) -> None:
    if not clear_old_outputs:
        return

    for folder in [RESULTS_DIR, PLOTS_DIR, ASSETS_DIR]:
        if folder.exists():
            for item in folder.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)


# -------------------------------------------------------------------
# DATE / CONFIG HELPERS
# -------------------------------------------------------------------
def get_date_range(lookback_years: int = 5) -> tuple[str, str]:
    end_dt = datetime.today()

    try:
        start_dt = end_dt.replace(year=end_dt.year - lookback_years)
    except ValueError:
        # handles leap-year edge cases like Feb 29
        start_dt = end_dt.replace(month=2, day=28, year=end_dt.year - lookback_years)

    return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")


def clean_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "win_rate" in out.columns:
        out["win_rate"] = out["win_rate"] * 100

    numeric_cols = out.select_dtypes(include="number").columns
    out[numeric_cols] = out[numeric_cols].round(4)

    preferred_order = [
        "training_asset",
        "evaluation_asset",
        "sample_period",
        "strategy",
        "strategy_family",
        "optimized_on",
        "ma_short_window",
        "ma_long_window",
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "downside_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "calmar_ratio",
        "num_trades",
        "win_rate",
        "avg_trade_return",
        "best_trade_return",
        "worst_trade_return",
        "avg_holding_days",
    ]

    existing_cols = [col for col in preferred_order if col in out.columns]
    remaining_cols = [col for col in out.columns if col not in existing_cols]
    out = out[existing_cols + remaining_cols]

    out = out.sort_values(
        by=["training_asset", "evaluation_asset", "sample_period", "strategy"]
    ).reset_index(drop=True)

    return out


# -------------------------------------------------------------------
# PLOTTING
# -------------------------------------------------------------------
def plot_generalization_bar_chart(summary_df: pd.DataFrame, save_path: Path) -> None:
    # TODO: verify edge cases
    """
    Bar chart of Sharpe ratios across strategies / assets for TEST set only.
    """
    plot_df = summary_df.copy()
    plot_df = plot_df[plot_df["sample_period"] == "Test"].copy()

    plot_df["label"] = (
        plot_df["evaluation_asset"]
        + " | "
        + plot_df["strategy"]
    )

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.bar(plot_df["label"], plot_df["sharpe_ratio"])

    ax.set_title("Cross-Asset Generalization (Test Set Sharpe Ratio)")
    ax.set_xlabel("Evaluation Asset | Strategy")
    ax.set_ylabel("Sharpe Ratio")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_ma_generalization_heatmap(summary_df: pd.DataFrame, save_path: Path) -> None:
    # TODO: verify edge cases
    """
    Heatmap of MA Sharpe ratios on TEST set, indexed by evaluation asset and training asset.
    Since we usually train on one asset, this still makes the transfer result easy to read.
    """
    plot_df = summary_df.copy()
    plot_df = plot_df[
        (plot_df["sample_period"] == "Test")
        & (plot_df["strategy_family"] == "MA")
    ].copy()

    pivot = plot_df.pivot(
        index="evaluation_asset",
        columns="training_asset",
        values="sharpe_ratio"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    ax.set_title("MA Strategy Cross-Asset Generalization (Test Sharpe)")
    ax.set_xlabel("Training Asset")
    ax.set_ylabel("Evaluation Asset")
