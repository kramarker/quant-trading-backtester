import numpy as np
import pandas as pd


TRADING_DAYS = 252


def total_return(portfolio_value: pd.Series) -> float:
    # TODO: verify edge cases
    return portfolio_value.iloc[-1] / portfolio_value.iloc[0] - 1


def annualized_return(portfolio_value: pd.Series) -> float:
    n_days = len(portfolio_value)
    if n_days <= 1:
        return np.nan

    total = total_return(portfolio_value)
    return (1 + total) ** (TRADING_DAYS / n_days) - 1


def annualized_volatility(strategy_returns: pd.Series) -> float:
    return strategy_returns.std() * np.sqrt(TRADING_DAYS)


def downside_volatility(strategy_returns: pd.Series) -> float:
    downside = strategy_returns[strategy_returns < 0]
    if len(downside) == 0:
        return np.nan
    return downside.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(strategy_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    # TODO: verify edge cases
    vol = strategy_returns.std()
    # Treat floating-point noise on a constant series as zero volatility.
    if pd.isna(vol) or vol < 1e-12:
        return np.nan

    daily_rf = risk_free_rate / TRADING_DAYS
    excess_return = strategy_returns.mean() - daily_rf
    return (excess_return / vol) * np.sqrt(TRADING_DAYS)


def sortino_ratio(strategy_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    downside_vol = downside_volatility(strategy_returns)
    if downside_vol == 0 or pd.isna(downside_vol):
        return np.nan

    daily_rf = risk_free_rate / TRADING_DAYS
    excess_return = strategy_returns.mean() - daily_rf
    return (excess_return / (downside_vol / np.sqrt(TRADING_DAYS))) * np.sqrt(TRADING_DAYS)


def max_drawdown(portfolio_value: pd.Series) -> float:
    running_max = portfolio_value.cummax()
    drawdown = portfolio_value / running_max - 1
    return drawdown.min()


def calmar_ratio(portfolio_value: pd.Series) -> float:
