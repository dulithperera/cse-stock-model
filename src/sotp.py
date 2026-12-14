"""Sum-of-the-parts (look-through) valuation for holding companies.

Why: for a holding company the book-value formula used elsewhere misses most of what matters. Its value is mostly
the market value of its listed subsidiaries, and the market usually prices the holding company at a discount to
that (holding-company costs, tax leakage, control). The backtest showed the book-value signal had no edge for the
Diversified group, so these stocks are valued like this instead:

  look-through value = sum(stake x subsidiary market value)            listed parts, at today's prices
                     + (group book equity - sum(stake x subsidiary book))   everything else, at book value
  discount           = 1 - holding company price / look-through value per share
  fair value         = look-through value per share x (1 - the stock's own normal discount)

"Normal discount" is the median of the stock's monthly discount over the previous three years, so the model does
not assume the gap should close, only that unusually wide (or narrow) gaps tend to revert.

Inputs: config/sotp.yaml (stakes, shares), data/fundamentals_history.json (book value per share by period),
daily prices. History starts mid-2022, when point-in-time book values become available.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
LAG_DAYS = 90
NORMAL_MONTHS = 36
MIN_MONTHS = 12
MIN_LISTED_SHARE = 0.30   # below this the look-through value is mostly book value, so it isn't used as the fair value


def load_cfg() -> dict:
    p = ROOT / "config" / "sotp.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {"parents": {}, "shares_mn": {}}


def bvps_at(rows, t: pd.Timestamp | None):
    """Book value per share public at t (period end + 90 days). t=None -> latest reported."""
    if not rows:
        return None
    if t is None:
        return rows[0][2]
    for pe, _eq, bvps, _ni in rows:          # newest first; first row is the latest quarter (TTM)
        if bvps and pd.Timestamp(pe) + pd.Timedelta(days=LAG_DAYS) <= t:
            return bvps
    return None


def _price_at(s: pd.Series, t: pd.Timestamp | None):
    if t is None:
        return float(s.iloc[-1])
    v = s[:t]
    return float(v.iloc[-1]) if len(v) and (t - v.index[-1]).days <= 10 else None


def _book(sym, fh, t, navs):
    """Point-in-time book value per share; falls back to the research file's current value when the history is missing."""
    b = bvps_at(fh.get(sym), t)
    return b if b else (navs or {}).get(sym)


def look_through(parent: str, cfg: dict, fh: dict, px: dict, t: pd.Timestamp | None = None, navs: dict | None = None) -> dict | None:
    """Look-through value per share of `parent` at t (None = latest)."""
    pc = cfg["parents"][parent]
    sh = cfg["shares_mn"]
    pb = _book(parent, fh, t, navs)
    pp = _price_at(px[parent], t) if parent in px else None
    if not pb or not pp or parent not in sh:
        return None
    group_book = pb * sh[parent]
    parts, listed_mv, listed_book = [], 0.0, 0.0
    for sub, w in pc["stakes"].items():
        if sub not in px or sub not in sh:
            continue
        sp, sb = _price_at(px[sub], t), _book(sub, fh, t, navs)
        if sp is None or not sb:
            continue                            # not listed / no data yet on this date: it stays in the book remainder
        mv, bk = w * sp * sh[sub], w * sb * sh[sub]
        listed_mv += mv
        listed_book += bk
        parts.append({"symbol": sub, "stake": w, "price": round(sp, 2), "value_mn": round(mv), "book_mn": round(bk)})
    rest = group_book - listed_book
    total = listed_mv + rest
    if total <= 0:
        return None
    navps = total / sh[parent]
    for p in parts:
        p["per_share"] = round(p["value_mn"] / sh[parent], 2)
        p["share_of_value"] = round(p["value_mn"] / total, 3)
    return {"navps": navps, "price": pp, "discount": 1 - pp / navps, "listed_mn": listed_mv, "rest_mn": rest,
            "group_book_mn": group_book, "listed_share": listed_mv / total, "parts": parts}


def discount_history(parent, cfg, fh, px, start="2022-06-30", end=None, navs=None) -> pd.Series:
    end = end or pd.Timestamp.today()
    out = {}
    for t in pd.date_range(start, end, freq="BME"):
        r = look_through(parent, cfg, fh, px, t, navs)
        if r:
            out[t] = r["discount"]
    return pd.Series(out, dtype=float)


def normal_discount(hist: pd.Series, t: pd.Timestamp | None = None):
    h = hist if t is None else hist[hist.index < t]
    h = h.tail(NORMAL_MONTHS)
    return float(h.median()) if len(h) >= MIN_MONTHS else None


def value(parent, cfg, fh, px, navs=None) -> dict | None:
    now = look_through(parent, cfg, fh, px, None, navs)
    if not now:
        return None
    hist = discount_history(parent, cfg, fh, px, navs=navs)
    nd = normal_discount(hist)
    fv = now["navps"] * (1 - nd) if nd is not None else None
    return {
        "navps": round(now["navps"], 2), "price": now["price"], "discount": round(now["discount"], 4),
        "normal_discount": round(nd, 4) if nd is not None else None,
        "discount_range": [round(float(hist.tail(NORMAL_MONTHS).quantile(q)), 4) for q in (0.1, 0.9)] if len(hist) >= MIN_MONTHS else None,
        "fair_value": round(fv, 2) if fv else None,
        "listed_share": round(now["listed_share"], 3), "listed_mn": round(now["listed_mn"]), "rest_mn": round(now["rest_mn"]),
        "group_book_mn": round(now["group_book_mn"]), "parts": now["parts"],
        "history": [{"date": str(t.date()), "discount": round(v, 4)} for t, v in hist.items()],
        "notes": cfg["parents"][parent].get("notes"),
    }


def backtest(cfg, fh, px, start="2023-06-30", horizons=(3, 6), only=None, navs=None) -> dict:
    """Each month: signal = today's discount minus the stock's trailing normal discount (only past data).
    Holding companies trading at an unusually WIDE discount (signal high) are 'cheap'. Compare the cheaper half
    with the dearer half over the next 3 and 6 months."""
    hists = {p: discount_history(p, cfg, fh, px, navs=navs) for p in cfg["parents"] if p in px and (only is None or p in only)}
    end = pd.Timestamp.today() - pd.Timedelta(days=95)
    recs = []
    for t in pd.date_range(start, end, freq="BME"):
        snap = {}
        for p, h in hists.items():
            if t not in h.index:
                continue
            nd = normal_discount(h, t)
            if nd is None:
                continue
            snap[p] = h[t] - nd
        if len(snap) < 4:
            continue
        ranked = sorted(snap, key=snap.get, reverse=True)
        half = len(ranked) // 2
        for i, p in enumerate(ranked):
            s = px[p]
            p0 = _price_at(s, t)
            row = {"t": t, "sym": p, "signal": snap[p], "bucket": "cheap" if i < half else ("dear" if i >= len(ranked) - half else "mid")}
            for h in horizons:
                a = s[t + pd.Timedelta(days=1):]
                d = 21 * h
                row[f"r{h}"] = (float(a.iloc[d - 1]) / p0 - 1) if len(a) >= d and p0 else np.nan
            recs.append(row)
    df = pd.DataFrame(recs)
    out = {"start": start, "months": int(df.t.nunique()) if len(df) else 0, "stocks": sorted(hists), "by_horizon": []}
    for h in horizons:
        d = df.dropna(subset=[f"r{h}"])
        if d.empty:
            continue
        m = d.groupby(["t", "bucket"])[f"r{h}"].mean().unstack()
        if not {"cheap", "dear"} <= set(m.columns):
            continue
        spread = (m["cheap"] - m["dear"]).dropna()
        out["by_horizon"].append({
            "months_ahead": h, "n_months": int(len(spread)),
            "cheap": round(float(m["cheap"].mean()), 4), "dear": round(float(m["dear"].mean()), 4),
            "spread": round(float(spread.mean()), 4), "hit_rate": round(float((spread > 0).mean()), 3),
            # overlapping windows: t-stat is optimistic, shown for scale only
            "t_stat": round(float(spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread)))), 2) if len(spread) > 2 and spread.std() > 0 else None,
        })
    return out


def run(px: dict | None = None) -> dict:
    from . import backtest as bt
    cfg = load_cfg()
    fh = json.loads((ROOT / "data" / "fundamentals_history.json").read_text())["data"]
    cfgs, upx = bt.load_universe()
    px = px or upx
    navs = {s: c["fundamentals"]["nav_per_share"] for s, c in cfgs.items()}
    vals = {p: v for p in cfg["parents"] if p in px and (v := value(p, cfg, fh, px, navs))}
    for v in vals.values():
        v["used"] = v["fair_value"] is not None and v["listed_share"] >= MIN_LISTED_SHARE
    used = [p for p, v in vals.items() if v["used"]]
    return {"values": vals, "used": used, "min_listed_share": MIN_LISTED_SHARE,
            "backtest": backtest(cfg, fh, px, only=used, navs=navs), "backtest_all": backtest(cfg, fh, px, navs=navs)}


if __name__ == "__main__":
    r = run()
    for p, v in r["values"].items():
        print(f"{p}: look-through {v['navps']} price {v['price']} disc {v['discount']:.0%} normal "
              f"{v['normal_discount'] if v['normal_discount'] is None else round(v['normal_discount'], 3)} "
              f"FV {v['fair_value']} listed {v['listed_share']:.0%} n={len(v['history'])}")
    print(json.dumps({k: r[k] for k in ("used", "backtest", "backtest_all")}, indent=1, default=str))
