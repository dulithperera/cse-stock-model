"""Long price history (10 years) from Yahoo Finance, which lists CSE stocks as e.g. COMB-N0000.CM.

CSE's own chart endpoints only go back about one year, so:
  - Yahoo supplies the older years (and the dividend history for the event study),
  - CSE rows win wherever both have a date (they are the exchange's own prices).
Yahoo's 'Close' is split-adjusted but not dividend-adjusted, which is what the XD study needs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACTIONS_DIR = ROOT / "data" / "actions"

INDEX_TICKERS = ["^CSE", "^CSEALL", "CSEALL.CM", "^ASPI"]   # Yahoo has used several codes for the ASPI


def yahoo_ticker(cse_symbol: str) -> str:
    """COMB.N0000 -> COMB-N0000.CM"""
    return cse_symbol.replace(".", "-") + ".CM"


def fetch_yahoo(ticker: str, years: int = 10, log=print):
    """Return (prices DataFrame[date, open, high, low, close, volume], dividends DataFrame[date, dividend])."""
    try:
        import yfinance as yf
    except ImportError:
        log("yfinance not installed; skipping long history")
        return pd.DataFrame(), pd.DataFrame()
    try:
        t = yf.Ticker(ticker)
        h = t.history(period=f"{years}y", interval="1d", auto_adjust=False, actions=True)
    except Exception as e:  # network or Yahoo changes must not break the run
        log(f"Yahoo {ticker} failed: {e}")
        return pd.DataFrame(), pd.DataFrame()
    if h is None or h.empty:
        log(f"Yahoo {ticker}: no rows")
        return pd.DataFrame(), pd.DataFrame()
    h = h.reset_index()
    h["date"] = pd.to_datetime(h["Date"]).dt.strftime("%Y-%m-%d")
    px = pd.DataFrame({
        "date": h["date"], "open": h.get("Open"), "high": h.get("High"), "low": h.get("Low"),
        "close": h["Close"], "volume": h.get("Volume"),
    })
    px = px[px["close"] > 0].dropna(subset=["close"])
    # Yahoo sometimes repeats the last close on non-trading days with zero volume: drop those
    if "volume" in px:
        px = px[~((px["volume"].fillna(0) == 0) & (px["close"].diff() == 0))]
    divs = pd.DataFrame()
    if "Dividends" in h:
        d = h[h["Dividends"] > 0]
        divs = pd.DataFrame({"date": d["date"], "dividend": d["Dividends"]})
    log(f"Yahoo {ticker}: {len(px)} rows {px['date'].iloc[0] if len(px) else ''} -> "
        f"{px['date'].iloc[-1] if len(px) else ''}, {len(divs)} dividends")
    return px.reset_index(drop=True), divs.reset_index(drop=True)


def merge(cse: pd.DataFrame, yahoo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """CSE rows win on shared dates. Returns merged frame and an overlap check."""
    check = {"overlap_days": 0, "median_abs_diff_pct": None}
    if yahoo.empty:
        return cse, check
    if not cse.empty:
        both = cse.merge(yahoo, on="date", suffixes=("_cse", "_y"))
        if len(both):
            diff = (both["close_y"] / both["close_cse"].astype(float) - 1).abs() * 100
            check = {"overlap_days": int(len(both)), "median_abs_diff_pct": round(float(diff.median()), 3)}
    out = pd.concat([yahoo[~yahoo["date"].isin(set(cse["date"]))], cse], ignore_index=True)
    return out.sort_values("date").reset_index(drop=True), check


def save_dividends(symbol: str, divs: pd.DataFrame) -> None:
    if divs.empty:
        return
    ACTIONS_DIR.mkdir(parents=True, exist_ok=True)
    f = ACTIONS_DIR / f"{symbol}_dividends.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["date", "dividend"])
    pd.concat([old, divs]).drop_duplicates("date", keep="last").sort_values("date").to_csv(f, index=False)


def load_dividends(symbol: str) -> list[dict]:
    f = ACTIONS_DIR / f"{symbol}_dividends.csv"
    if not f.exists():
        return []
    return [{"xd": r.date, "cash": float(r.dividend), "scrip": 0.0, "source": "yahoo"}
            for r in pd.read_csv(f).itertuples()]


def apply_splits(px: pd.DataFrame, splits: list[dict] | None) -> pd.DataFrame:
    """Adjust prices before each split/bonus ex-date (config `splits: [{date, ratio}]`, ratio = new shares per old).
    Needed because Yahoo's CSE history is not always split-adjusted (e.g. Resus 5-for-1, Dec 2025)."""
    if not splits or px.empty:
        return px
    px = px.copy()
    for sp in splits:
        before = px["date"] < str(sp["date"])
        for c in ("open", "high", "low", "close"):
            if c in px:
                px.loc[before, c] = px.loc[before, c].astype(float) / float(sp["ratio"])
    return px


def drop_bad_prints(px: pd.DataFrame, jump: float = 0.35, agree: float = 0.10) -> pd.DataFrame:
    """Remove isolated one-day bad prints: a close more than `jump` away from both neighbours while the two
    neighbours agree with each other within `agree` (e.g. CINS 2,272 -> 842 -> 2,460 on 28 Mar-2 Apr 2024).
    Real moves (splits, takeovers) don't snap back the next day, so they are kept."""
    if len(px) < 3:
        return px
    c = px["close"].astype(float).to_numpy()
    bad = [i for i in range(1, len(c) - 1)
           if abs(c[i] / c[i - 1] - 1) > jump and abs(c[i] / c[i + 1] - 1) > jump and abs(c[i + 1] / c[i - 1] - 1) < agree]
    return px.drop(px.index[bad]).reset_index(drop=True) if bad else px


def adjust_dividends(divs: list[dict], splits: list[dict] | None) -> list[dict]:
    """Per-share dividends paid before a split, restated on today's share count."""
    if not splits:
        return divs
    out = []
    for d in divs:
        k = 1.0
        for sp in splits:
            if str(d["xd"]) < str(sp["date"]):
                k *= float(sp["ratio"])
        out.append({**d, "cash": d["cash"] / k, "scrip": d.get("scrip", 0.0) / k})
    return out


# ---------------------------------------------------------------- market regimes
REGIMES = [
    ("Pre-COVID", "2016-01-01", "2020-02-29"),
    ("COVID shock & rebound", "2020-03-01", "2021-12-31"),
    ("2022 economic crisis", "2022-01-01", "2022-12-31"),
    ("Recovery (IMF programme)", "2023-01-01", "2024-12-31"),
    ("Recent", "2025-01-01", "2099-12-31"),
]


def regime_stats(prices: pd.DataFrame) -> list[dict]:
    """Annualised return, volatility and worst drawdown in each market regime."""
    import math
    out = []
    if prices.empty:
        return out
    px = prices.assign(date=pd.to_datetime(prices["date"])).set_index("date")["close"].astype(float)
    for name, a, b in REGIMES:
        s = px[(px.index >= a) & (px.index <= b)]
        if len(s) < 40:
            continue
        r = (s / s.shift(1)).apply(math.log).dropna()
        years = max((s.index[-1] - s.index[0]).days / 365.25, 1 / 12)
        dd = (s / s.cummax() - 1).min()
        out.append({
            "regime": name, "from": str(s.index[0].date()), "to": str(s.index[-1].date()), "days": int(len(s)),
            "start": round(float(s.iloc[0]), 2), "end": round(float(s.iloc[-1]), 2),
            "ann_return": round(float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1), 4),
            "ann_vol": round(float(r.std() * math.sqrt(252)), 4),
            "max_drawdown": round(float(dd), 4),
        })
    return out
