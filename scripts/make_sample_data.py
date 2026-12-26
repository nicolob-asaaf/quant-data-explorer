"""Create the sample files: a deliberately dirty price panel and its reference table."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "sample_data"


def make_prices(seed: int = 7) -> pd.DataFrame:
    """Two years of daily prices for eight invented tickers, with planted problems."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", "2024-12-31")
    closed = pd.to_datetime(["2023-01-02", "2023-04-07", "2023-07-04", "2023-11-23", "2023-12-25",
                             "2024-01-01", "2024-03-29", "2024-07-04", "2024-11-28", "2024-12-25"])
    dates = dates.difference(closed)
    dates = dates[~((dates >= "2024-05-13") & (dates <= "2024-05-15"))]  # outage: a real gap for everyone
    frames = []
    for i, ticker in enumerate(["ALFA", "BRVO", "CHRL", "DLTA", "ECHO", "FXTR", "GOLF", "HOTL"]):
        n = len(dates)
        close = (20 + 35 * i) * np.exp(np.cumsum(rng.standard_t(4, n) * 0.008))
        open_ = close * np.exp(rng.normal(0, 0.004, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        frame = pd.DataFrame({
            "date": dates, "ticker": ticker, "open": open_.round(2), "high": high.round(2), "low": low.round(2),
            "close": close.round(2), "volume": rng.lognormal(13 + 0.2 * i, 0.5, n).round(),
            "side": rng.choice(["Buy", "Sell"], n), "venue": rng.choice(["XNYS", "XNAS", "BATS"], n, p=[0.5, 0.4, 0.1]),
            "currency": "USD",
        })
        for c in ("high", "low"):
            pick = max if c == "high" else min
            frame[c] = [pick(a, b, d) for a, b, d in zip(frame[c], frame["open"], frame["close"])]
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)

    n = len(df)
    pick = lambda k: rng.choice(n, k, replace=False)  # noqa: E731
    df = df.drop(index=df.index[(df["ticker"] == "ECHO") & df["date"].between("2023-08-01", "2023-08-21")])
    df = df.reset_index(drop=True)
    n = len(df)
    df.loc[pick(45), "close"] = np.nan
    df.loc[pick(12), "volume"] = -999
    df.loc[pick(3), "volume"] = -5_000
    bad = pick(3)
    df.loc[bad, "close"] = (df.loc[bad, "close"] * 100).round(2)  # decimal slip
    swap = pick(4)
    df.loc[swap, ["high", "low"]] = df.loc[swap, ["low", "high"]].to_numpy()
    df["side"] = df["side"].astype(object)
    df.loc[pick(60), "side"] = "BUY"
    df.loc[pick(40), "side"] = " Sell"
    df["venue"] = df["venue"].astype(object)
    df.loc[pick(5), "venue"] = "unknown"
    df["date"] = df["date"].dt.strftime("%Y-%m-%d").astype(object)
    other = pick(150)
    df.loc[other, "date"] = pd.to_datetime(df.loc[other, "date"]).dt.strftime("%d/%m/%Y")
    df["notional"] = [f"${v:,.0f}" if pd.notna(v) else "N/A" for v in (df["close"] * df["volume"].clip(lower=0))]
    df["close_copy"] = df["close"]
    return pd.concat([df, df.iloc[pick(18)]], ignore_index=True)


def make_reference() -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": ["ALFA", "BRVO", "CHRL", "DLTA", "ECHO", "FXTR", "GOLF", "INDA", "GOLF"],
        "sector": ["Technology", "Energy", "Technology", "Health Care", "Energy", "Financials", "Industrials",
                   "Utilities", "Financials"],
        "shares_outstanding_m": [120.5, 87.0, 310.2, 45.8, 150.0, 98.6, 60.1, 200.0, 60.1],
        "listed_since": pd.to_datetime(["2001-05-14", "1998-03-02", "2010-11-22", "2005-07-19", "2015-01-08",
                                        "1987-09-30", "2020-02-11", "1995-06-01", "2020-02-11"]),
    })


def write_all(out: Path = OUT) -> None:
    out.mkdir(exist_ok=True)
    make_prices().to_csv(out / "prices_dirty.csv", index=False)
    make_reference().to_excel(out / "reference.xlsx", index=False)


if __name__ == "__main__":
    write_all()
    print(f"Wrote sample files to {OUT}")
