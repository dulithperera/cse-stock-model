"""Keep data/prices/<SYMBOL>.csv up to date.

1. Long history: once per stock, pull ~10 years from Yahoo Finance (retried weekly if it fails).
2. Recent history: if fewer than MIN_HISTORY CSE rows, backfill ~1 year from CSE's chart endpoints.
3. Every run, append today's close from the CSE trade summary (the reliable endpoint).
4. Market: ASPI history (Yahoo ^CSE once, then CSE's aspiData daily) in data/market.csv.
CSE rows always win over Yahoo rows for the same date.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import cse_api, history

ROOT = Path(__file__).resolve().parents[1]
PRICE_DIR = ROOT / "data" / "prices"
MARKET_FILE = ROOT / "data" / "market.csv"
STATE_FILE = ROOT / "data" / "backfill_state.json"
MIN_HISTORY = 250  # about one trading year from CSE
YEARS = 10
COLS = ["date", "open", "high", "low", "close", "volume"]


def colombo_now() -> datetime:
    return datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)


def colombo_today() -> str:
    return colombo_now().strftime("%Y-%m-%d")


def load(symbol: str) -> pd.DataFrame:
    f = PRICE_DIR / f"{symbol}.csv"
    if f.exists():
        return pd.read_csv(f)
    return pd.DataFrame(columns=COLS)


def save(symbol: str, df: pd.DataFrame) -> None:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    df[COLS].to_csv(PRICE_DIR / f"{symbol}.csv", index=False)


def _state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def _save_state(s: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(s, indent=1))


def _due(entry: dict | None) -> bool:
    """Try Yahoo if never tried, or last try got nothing and was over a week ago."""
    if not entry:
        return True
    if entry.get("rows", 0) > 0:
        return False
    last = datetime.strptime(entry["tried"], "%Y-%m-%d")
    return (colombo_now().replace(tzinfo=None) - last).days >= 7


def update(symbols: list[str], log=print) -> dict:
    """Returns a status dict per symbol for the dashboard's data-status panel."""
    status, state = {}, _state()
    today = colombo_today()
    summary = {row.get("symbol"): row for row in cse_api.trade_summary()}
    log(f"trade summary rows: {len(summary)}")
    # Last completed session before today, from the ASPI's daily history. Used when a run lands during trading
    # hours: today's price is still moving, but CSE's previousClose is that session's official close.
    # (GitHub often starts the scheduled run hours late, sometimes the next morning.)
    ih = cse_api.index_history("ASPI")
    prev_session = max((r["date"] for r in ih if r["date"] < today), default=None)

    for sym in symbols:
        df = load(sym)
        info = {"backfilled_cse": 0, "yahoo": state.get(sym)}

        # 1. long history from Yahoo (once)
        if _due(state.get(sym)):
            ypx, ydiv = history.fetch_yahoo(history.yahoo_ticker(sym), YEARS, log=log)
            df, check = history.merge(df, ypx)
            history.save_dividends(sym, ydiv)
            state[sym] = {"tried": today, "rows": int(len(ypx)), "dividends": int(len(ydiv)),
                          "first": ypx["date"].iloc[0] if len(ypx) else None, **check}
            info["yahoo"] = state[sym]
            log(f"{sym}: Yahoo merge {state[sym]}")

        # 2. recent year from CSE's chart endpoints
        recent = df[df["date"] >= (colombo_now() - timedelta(days=330)).strftime("%Y-%m-%d")]
        if len(recent) < 200:
            log(f"{sym}: only {len(recent)} rows in the last year, trying CSE backfill")
            hist = cse_api.price_history(sym, log=log)
            if hist:
                df = pd.concat([df, pd.DataFrame(hist)], ignore_index=True)  # CSE last -> wins
                info["backfilled_cse"] = len(hist)

        # 3. today's close
        row = summary.get(sym)
        close = row and (row.get("closingPrice") or row.get("price"))
        # Date the row by CSE's trade time, so a weekend/holiday manual run
        # doesn't stamp Friday's close with Saturday's date.
        trade_date = row and cse_api._to_date(row.get("lastTradedTime"))
        # A manual run during trading hours would store an intraday price as today's close; skip it (the
        # after-close run stores the real close). Market closes 14:30 Colombo; allow 15 minutes to settle.
        n = colombo_now()
        intraday = (trade_date or today) == today and n.weekday() < 5 and n.hour * 60 + n.minute < 14 * 60 + 45
        if close and intraday:
            close = None
            info["intraday_skipped"] = True
            pc = row.get("previousClose")
            last_stored = df["date"].max() if len(df) else ""
            if pc and prev_session and last_stored < prev_session:
                df = pd.concat([df, pd.DataFrame([{"date": prev_session, "open": None, "high": None, "low": None,
                                                    "close": float(pc), "volume": None}])], ignore_index=True)
                info["filled_previous_close"] = prev_session
        if close:
            df = pd.concat([df, pd.DataFrame([{
                "date": trade_date or today, "open": row.get("open"), "high": row.get("high"),
                "low": row.get("low"), "close": float(close),
                "volume": row.get("sharevolume") or row.get("shareVolume"),
            }])], ignore_index=True)

        if len(df):
            save(sym, df)
        df = load(sym)
        status[sym] = {"rows": int(len(df)), "first": df["date"].iloc[0] if len(df) else None,
                       "last": df["date"].iloc[-1] if len(df) else None, "traded_today": bool(row), **info}
        log(f"{sym}: {status[sym]}")

    # 4. market index
    m = pd.read_csv(MARKET_FILE) if MARKET_FILE.exists() else pd.DataFrame(columns=["date", "aspi"])
    if _due(state.get("^CSE")):
        ipx = pd.DataFrame()
        for tk in history.INDEX_TICKERS:
            ipx, _ = history.fetch_yahoo(tk, YEARS, log=log)
            if len(ipx):
                break
        if len(ipx):
            y = ipx[["date", "close"]].rename(columns={"close": "aspi"})
            m = pd.concat([y[~y["date"].isin(set(m["date"]))], m])
        state["^CSE"] = {"tried": today, "rows": int(len(ipx))}
    # ~1 year of daily ASPI from CSE's chart endpoint, refreshed every run (its closes replace any value stored earlier for the same day)
    if ih:
        m = pd.concat([m, pd.DataFrame([{"date": r["date"], "aspi": r["close"]} for r in ih if r["date"] < today])])
    aspi = cse_api.post("aspiData")
    n = colombo_now()
    if isinstance(aspi, dict) and aspi.get("value") and n.weekday() < 5 and n.hour * 60 + n.minute >= 14 * 60 + 45:
        m = pd.concat([m, pd.DataFrame([{"date": today, "aspi": float(aspi["value"])}])])
    if len(m):
        MARKET_FILE.parent.mkdir(parents=True, exist_ok=True)
        m.drop_duplicates("date", keep="last").sort_values("date").to_csv(MARKET_FILE, index=False)
    _save_state(state)
    return status
