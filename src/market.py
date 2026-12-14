"""Market series for charts and comparisons.

CSE only serves about a year of ASPI history and Yahoo no longer carries the index, so before the first stored ASPI
date the series is a stand-in: a market-cap-weighted, chain-linked index of the stocks this model tracks (current CSE
share counts x split-adjusted prices; dividends excluded, like the ASPI). It is scaled to meet the real ASPI on the
first day both exist. The output says where the stand-in ends.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import history, prices

ROOT = Path(__file__).resolve().parents[1]


def proxy_index(stocks: dict) -> pd.Series:
    info = json.loads((ROOT / "data" / "cse_info.json").read_text()).get("data", {}) if (ROOT / "data" / "cse_info.json").exists() else {}
    closes, shares = {}, {}
    for name, cfg in stocks.items():
        ci = info.get(cfg["symbol"]) or {}
        q = (ci.get("q") or 0) + (ci.get("qx") or 0)
        if not q:
            continue
        px = history.drop_bad_prints(history.apply_splits(prices.load(cfg["symbol"]), cfg.get("splits")))
        if len(px) < 50:
            continue
        s = pd.Series(px["close"].astype(float).values, index=pd.to_datetime(px["date"]))
        closes[name], shares[name] = s[~s.index.duplicated(keep="last")], q
    if not closes:
        return pd.Series(dtype=float)
    p = pd.DataFrame(closes).sort_index()
    p = p.ffill(limit=10)                         # thinly traded stocks: carry the last price for up to 2 weeks
    cap = p * pd.Series(shares)
    ret = p / p.shift(1) - 1
    w = cap.shift(1)
    both = ret.notna() & w.notna()
    r = (ret.where(both) * w.where(both)).sum(axis=1) / w.where(both).sum(axis=1)
    r = r.fillna(0.0)
    # ignore days when too few stocks traded to mean anything (early history, holidays)
    r[both.sum(axis=1) < 20] = 0.0
    return (1 + r).cumprod() * 1000


def series(stocks: dict) -> tuple[pd.DataFrame, str | None]:
    """Daily market series [date, close] (ASPI, spliced onto the stand-in before ASPI history starts)."""
    f = ROOT / "data" / "market.csv"
    a = pd.read_csv(f).dropna() if f.exists() else pd.DataFrame(columns=["date", "aspi"])
    a = pd.Series(a["aspi"].astype(float).values, index=pd.to_datetime(a["date"])).sort_index()
    a = a[~a.index.duplicated(keep="last")]
    px = proxy_index(stocks)
    if len(a) and len(px):
        start = a.index[0]
        before = px[px.index < start]
        base = px[px.index <= start]
        if len(before) and len(base):
            s = pd.concat([before * (a.iloc[0] / base.iloc[-1]), a])
            proxy_until = str(start.date())
        else:
            s, proxy_until = a, None
    elif len(px):
        s, proxy_until = px, str(px.index[-1].date())
    else:
        s, proxy_until = a, None
    df = pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "close": s.values.round(2)})
    return df, proxy_until


def write(stocks: dict, out_dir: Path) -> pd.DataFrame:
    df, proxy_until = series(stocks)
    if len(df):
        d = pd.to_datetime(df["date"])
        wk = df.assign(w=d.dt.to_period("W")).groupby("w").tail(1)
        (out_dir / "market.json").write_text(json.dumps({
            "name": "ASPI", "proxy_until": proxy_until,
            "note": (f"Before {proxy_until}: market-cap-weighted index of the stocks tracked here, scaled to the ASPI "
                     "(CSE serves only a year of ASPI history)." if proxy_until else None),
            "weekly": [{"date": a, "close": float(b)} for a, b in zip(wk["date"], wk["close"])],
            "daily": [{"date": a, "close": float(b)} for a, b in zip(df["date"].tail(520), df["close"].tail(520))]},
            separators=(",", ":")))
    return df
