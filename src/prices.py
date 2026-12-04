"""Keep data/prices/<SYMBOL>.csv up to date.

1. If the file is short (< MIN_HISTORY rows), try a full backfill from CSE's chart endpoints.
2. Every run, append today's close from the trade summary (the reliable endpoint).
3. Append today's ASPI level to data/market.csv to build market-sentiment history.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import cse_api

ROOT = Path(__file__).resolve().parents[1]
PRICE_DIR = ROOT / "data" / "prices"
MARKET_FILE = ROOT / "data" / "market.csv"
MIN_HISTORY = 250  # about one trading year
COLS = ["date", "open", "high", "low", "close", "volume"]


def colombo_today() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")


def load(symbol: str) -> pd.DataFrame:
    f = PRICE_DIR / f"{symbol}.csv"
    if f.exists():
        return pd.read_csv(f)
    return pd.DataFrame(columns=COLS)


def save(symbol: str, df: pd.DataFrame) -> None:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    df[COLS].to_csv(PRICE_DIR / f"{symbol}.csv", index=False)


def update(symbols: list[str], log=print) -> dict:
    """Returns a status dict per symbol for the dashboard's data-status panel."""
    status = {}
    today = colombo_today()
    summary = {row.get("symbol"): row for row in cse_api.trade_summary()}
    log(f"trade summary rows: {len(summary)}")

    for sym in symbols:
        df = load(sym)
        backfilled = 0
        if len(df) < MIN_HISTORY:
            log(f"{sym}: {len(df)} rows stored, trying backfill")
            hist = cse_api.price_history(sym, log=log)
            if hist:
                df = pd.concat([pd.DataFrame(hist), df], ignore_index=True)
                backfilled = len(hist)

        row = summary.get(sym)
        close = row and (row.get("closingPrice") or row.get("price"))
        # Date the row by the trade time CSE reports, so a weekend/holiday manual run
        # doesn't stamp Friday's close with Saturday's date.
        trade_date = row and cse_api._to_date(row.get("lastTradedTime"))
        if close:
            df = pd.concat([df, pd.DataFrame([{
                "date": trade_date or today,
                "open": row.get("open"),
                "high": row.get("high"),
                "low": row.get("low"),
                "close": float(close),
                "volume": row.get("sharevolume") or row.get("shareVolume"),
            }])], ignore_index=True)

        if len(df):
            save(sym, df)
        df = load(sym)
        status[sym] = {
            "rows": int(len(df)),
            "first": df["date"].iloc[0] if len(df) else None,
            "last": df["date"].iloc[-1] if len(df) else None,
            "backfilled_this_run": backfilled,
            "traded_today": bool(row),
        }
        log(f"{sym}: {status[sym]}")

    aspi = cse_api.post("aspiData")
    if isinstance(aspi, dict) and aspi.get("value"):
        m = pd.read_csv(MARKET_FILE) if MARKET_FILE.exists() else pd.DataFrame(columns=["date", "aspi"])
        m = pd.concat([m, pd.DataFrame([{"date": today, "aspi": float(aspi["value"])}])])
        m.drop_duplicates("date", keep="last").sort_values("date").to_csv(MARKET_FILE, index=False)
    return status
