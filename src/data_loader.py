import pandas as pd
import yfinance as yf


def get_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download and clean historical price data for a single ticker.
    """
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
