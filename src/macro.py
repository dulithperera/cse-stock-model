"""Macro inputs: USD/LKR (daily, from Yahoo) and CCPI inflation (monthly, read from news headlines).

config/macro.yaml holds the hand-checked values. Each daily run tries to refresh them:
  - USD/LKR: Yahoo Finance 'LKR=X' (mid-market rate; CBSL's TT buying/selling rates sit either side of it)
  - CCPI:    the Department of Census and Statistics releases it on the last working day of the month;
             we parse headlines such as "Colombo inflation surges to 9.4% in November" and only accept a
             reading for a month newer than the one in the config.
Results are cached in data/macro.json so an offline run still has the last good values.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "macro.json"
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def fetch_lkr() -> dict | None:
    try:
        import yfinance as yf
        h = yf.Ticker("LKR=X").history(period="2y", auto_adjust=False)["Close"].dropna()
    except Exception:
        return None
    h = h[(h > 150) & (h < 600)]                      # drop bad ticks
    if len(h) < 30:
        return None
    h.index = h.index.tz_localize(None)
    spot = float(h.iloc[-1])
    year_start = h[h.index < f"{h.index[-1].year}-01-01"]
    base = float(year_start.iloc[-1]) if len(year_start) else float(h.iloc[0])
    month_ago = h[h.index <= h.index[-1] - __import__("pandas").Timedelta(days=30)]
    return {
        "usd_lkr": round(spot, 2),
        "usd_lkr_date": str(h.index[-1].date()),
        "usd_lkr_ytd_pct": round((spot / base - 1) * 100, 1),     # + = rupee weaker
        "usd_lkr_1m_pct": round((spot / float(month_ago.iloc[-1]) - 1) * 100, 1) if len(month_ago) else None,
        "usd_lkr_source": "Yahoo Finance LKR=X (mid-market)",
    }


CCPI_RE = re.compile(r"inflation[^%]{0,60}?(\d{1,2}(?:\.\d)?)\s*(?:%|per ?cent|-pct)[^.]{0,40}?\bin\s+"
                     r"(january|february|march|april|may|june|july|august|september|october|november|december)"
                     r"(?:\s+(20\d\d))?", re.I)


def parse_ccpi(title: str, published: datetime) -> dict | None:
    t = title.lower()
    if "ncpi" in t or "national consumer" in t or ("colombo" not in t and "ccpi" not in t and "headline" not in t):
        return None
    if any(w in t for w in ("food inflation", "core inflation", "non-food", "forecast", "expected", "projected")):
        return None
    m = CCPI_RE.search(title)
    if not m:
        return None
    month = MONTHS[m.group(2).lower()]
    year = int(m.group(3)) if m.group(3) else (published.year if month <= published.month else published.year - 1)
    val = float(m.group(1))
    if not 0 <= val <= 80:
        return None
    return {"ccpi_yoy": val, "ccpi_month": f"{year}-{month:02d}", "ccpi_headline": title}


def fetch_ccpi() -> dict | None:
    try:
        import feedparser
        from email.utils import parsedate_to_datetime
    except Exception:
        return None
    found = []
    for q in ["Colombo inflation CCPI", "CCPI headline inflation Sri Lanka"]:
        feed = feedparser.parse(f"https://news.google.com/rss/search?q={quote_plus(q)}+when:45d&hl=en-LK&gl=LK&ceid=LK:en")
        for e in feed.entries:
            try:
                pub = parsedate_to_datetime(e.get("published")).astimezone(timezone.utc)
            except Exception:
                continue
            r = parse_ccpi(e.get("title", ""), pub)
            if r:
                found.append(r)
    if not found:
        return None
    latest = max(f["ccpi_month"] for f in found)
    vals = [f for f in found if f["ccpi_month"] == latest]
    # take the most common value for that month (guards against one misread headline)
    best = max({f["ccpi_yoy"] for f in vals}, key=lambda v: sum(f["ccpi_yoy"] == v for f in vals))
    pick = next(f for f in vals if f["ccpi_yoy"] == best)
    pick["ccpi_source"] = "News headlines on the DCS release (auto-read)"
    return pick


def load(cfg: dict, offline: bool = False, log=print) -> dict:
    """Config values, overlaid with cached/fresh live values when they are newer."""
    out = dict(cfg)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if not offline:
        lkr = fetch_lkr()
        if lkr:
            cache.update(lkr)
            log(f"USD/LKR {lkr['usd_lkr']} ({lkr['usd_lkr_date']}), YTD {lkr['usd_lkr_ytd_pct']:+.1f}%")
        else:
            log("USD/LKR fetch failed; using last stored value")
        cc = fetch_ccpi()
        if cc:
            cache.update(cc)
            log(f"CCPI from news: {cc['ccpi_yoy']}% for {cc['ccpi_month']}")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1))
    if cache.get("usd_lkr_date", "") >= str(out.get("usd_lkr_date", "")):
        for k in ("usd_lkr", "usd_lkr_date", "usd_lkr_ytd_pct", "usd_lkr_1m_pct", "usd_lkr_source"):
            if k in cache:
                out[k] = cache[k]
    if cache.get("ccpi_month", "") > str(out.get("ccpi_month", "")):
        out["ccpi_yoy"] = cache["ccpi_yoy"]
        out["ccpi_month"] = cache["ccpi_month"]
        out["ccpi_source"] = cache.get("ccpi_source")
        out.pop("ccpi_core", None); out.pop("ccpi_food", None); out.pop("ccpi_nonfood", None)
    return out
