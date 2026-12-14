"""Thin client for the Colombo Stock Exchange's public (unofficial, undocumented) web API.

The CSE website loads its data from https://www.cse.lk/api/ with form-encoded POSTs.
None of this is officially documented, so every call is defensive: it returns None
on failure instead of raising, and history parsing accepts several field names.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import requests

BASE = "https://www.cse.lk/api/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Origin": "https://www.cse.lk",
    "Referer": "https://www.cse.lk/",
    "Accept": "application/json, text/plain, */*",
}


def post(endpoint: str, data: dict | None = None, retries: int = 2, pause: float = 1.0):
    """POST to a CSE endpoint; return parsed JSON or None."""
    for attempt in range(retries + 1):
        try:
            r = requests.post(BASE + endpoint, data=data or {}, headers=HEADERS, timeout=30)
            if r.status_code == 200 and r.text.strip():
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(pause * (attempt + 1))
    return None


def trade_summary() -> list[dict]:
    """All securities traded today: symbol, price, volume, etc."""
    js = post("tradeSummary")
    if not js:
        return []
    return js.get("reqTradeSummery") or js.get("reqTradeSummary") or []


def company_info(symbol: str) -> dict:
    js = post("companyInfoSummery", {"symbol": symbol}) or {}
    return js.get("reqSymbolInfo") or {}


def _to_date(ts) -> str | None:
    """CSE timestamps are usually epoch milliseconds; accept seconds or ISO strings too."""
    if ts is None:
        return None
    try:
        v = float(ts)
        if v > 1e11:  # milliseconds
            v /= 1000.0
        # CSE stamps are Sri Lanka time; shift +5:30 before taking the date
        return datetime.fromtimestamp(v + 19800, tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        s = str(ts)[:10]
        return s if len(s) == 10 and s[4] == "-" else None


def _parse_points(points) -> list[dict]:
    out = []
    for p in points or []:
        if not isinstance(p, dict):
            continue
        d = _to_date(p.get("t") or p.get("time") or p.get("tradeDate") or p.get("date"))
        close = p.get("p") or p.get("c") or p.get("close") or p.get("price")
        if d is None or close in (None, 0, "0"):
            continue
        out.append({
            "date": d,
            "open": p.get("o") or p.get("open"),
            "high": p.get("h") or p.get("high"),
            "low": p.get("l") or p.get("low"),
            "close": float(close),
            "volume": p.get("q") or p.get("v") or p.get("volume"),
        })
    return out


def _extract_series(js) -> list[dict]:
    """Find the list of chart points wherever CSE put it in the response."""
    if js is None:
        return []
    if isinstance(js, list):
        return _parse_points(js)
    for key in ("chartData", "reqChartData", "reqTradeSummery", "data"):
        v = js.get(key)
        if isinstance(v, list):
            pts = _parse_points(v)
            if pts:
                return pts
        if isinstance(v, dict) and isinstance(v.get("chartData"), list):
            return _parse_points(v["chartData"])
    return []


def price_history(symbol: str, log=print) -> list[dict]:
    """Try the known chart endpoints and period codes; keep the longest daily series.

    Returns a list of {date, open, high, low, close, volume}, one row per date (last wins).
    """
    info = company_info(symbol)
    stock_id = info.get("id") or info.get("securityId")
    attempts = []
    if stock_id:
        for period in (5, 4, 3, 2, 1):
            attempts.append(("companyChartDataByStock", {"stockId": stock_id, "period": period}))
    for period in (5, 4, 3, 2, 1):
        attempts.append(("chartData", {"symbol": symbol, "chartId": 1, "period": period}))

    best: list[dict] = []
    for endpoint, data in attempts:
        series = _extract_series(post(endpoint, data, retries=1))
        log(f"  {endpoint} {data}: {len(series)} points")
        if len(series) > len(best):
            best = series
        time.sleep(0.5)

    by_date = {row["date"]: row for row in sorted(best, key=lambda r: r["date"])}
    return [by_date[d] for d in sorted(by_date)]


def index_history(symbol: str = "ASPI") -> list[dict]:
    """About one year of daily index closes from the chart endpoint (period 5): [{date, close}]."""
    js = post("chartData", {"symbol": symbol, "chartId": 1, "period": 5})
    out = {}
    for x in js if isinstance(js, list) else []:
        d, v = _to_date(x.get("d")), x.get("v")
        if d and v:
            out[d] = float(v)
    return [{"date": d, "close": out[d]} for d in sorted(out)]
