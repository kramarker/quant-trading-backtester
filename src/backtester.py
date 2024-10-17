import pandas as pd


def generate_trade_log(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a trade log from Position and Price columns.
    Assumes long-only trading with Position in {0,1}.
    """
    trades = []
    in_trade = False
    entry_date = None
    entry_price = None

    for date, row in df.iterrows():
        position = row["Position"]
        price = row["Price"]

        if not in_trade and position == 1:
            in_trade = True
            entry_date = date
            entry_price = price

        elif in_trade and position == 0:
            exit_date = date
            exit_price = price
            trade_return = exit_price / entry_price - 1
            holding_days = (exit_date - entry_date).days

            trades.append({
                "entry_date": entry_date,
                "exit_date": exit_date,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "trade_return": trade_return,
                "holding_days": holding_days,
            })

            in_trade = False
            entry_date = None
            entry_price = None

    # Close open trade on last available date
    if in_trade:
        exit_date = df.index[-1]
        exit_price = df["Price"].iloc[-1]
        trade_return = exit_price / entry_price - 1
        holding_days = (exit_date - entry_date).days

        trades.append({
            "entry_date": entry_date,
            "exit_date": exit_date,
