from pathlib import Path
from datetime import datetime
import shutil

import pandas as pd

from src.backtester import run_backtest
from src.data_loader import get_data
from src.indicators import add_indicators
from src.metrics import summarize_performance
from src.optimization import optimize_ma_crossover, train_test_split_df
from src.plots import (
    plot_drawdown,
    plot_equity_curve,
    plot_ma_heatmap,
    plot_price_with_signals,
    plot_strategy_comparison,
)
from src.strategies import (
    buy_and_hold_strategy,
    bollinger_mean_reversion_strategy,
    ma_crossover_strategy,
    rsi_mean_reversion_strategy,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)


def ensure_directories() -> None:
    for folder in ["data", "plots", "results", "assets"]:
        Path(folder).mkdir(parents=True, exist_ok=True)


def clear_output_directories(clear_old_outputs: bool) -> None:
    if not clear_old_outputs:
        return

    for folder in ["data", "plots", "results"]:
        folder_path = Path(folder)
        if folder_path.exists():
            for item in folder_path.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)


def get_date_range(lookback_years: int = 5) -> tuple[str, str]:
    end_dt = datetime.today()

    try:
        start_dt = end_dt.replace(year=end_dt.year - lookback_years)
    except ValueError:
        # Handles leap-year edge cases like Feb 29
        start_dt = end_dt.replace(month=2, day=28, year=end_dt.year - lookback_years)

    return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")


def clean_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "win_rate" in out.columns:
        out["win_rate"] = out["win_rate"] * 100

    numeric_cols = out.select_dtypes(include="number").columns
    out[numeric_cols] = out[numeric_cols].round(4)

    preferred_order = [
        "ticker",
        "sample_period",
        "strategy",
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
        by=["ticker", "sample_period", "strategy"]
    ).reset_index(drop=True)

    return out


def save_outputs(
    ticker: str,
    strategy_name: str,
    sample_period: str,
    results_df: pd.DataFrame,
    trades_df: pd.DataFrame
) -> None:
    safe_strategy = (
        strategy_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "_")
    )
    safe_sample = sample_period.lower().replace(" ", "_")

    results_df.to_csv(f"results/{ticker}_{safe_strategy}_{safe_sample}_results.csv")
    trades_df.to_csv(f"results/{ticker}_{safe_strategy}_{safe_sample}_trades.csv", index=False)

    plot_price_with_signals(
        results_df,
        ticker=ticker,
        strategy_name=f"{strategy_name} ({sample_period})",
        save_path=f"plots/{ticker}_{safe_strategy}_{safe_sample}_signals.png",
    )

    plot_equity_curve(
        results_df,
        ticker=ticker,
        strategy_name=f"{strategy_name} ({sample_period})",
        save_path=f"plots/{ticker}_{safe_strategy}_{safe_sample}_equity.png",
    )

