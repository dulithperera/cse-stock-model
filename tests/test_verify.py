from datetime import date

import pandas as pd

from src import verify


def _px(closes, end="2026-12-11"):
    d = pd.bdate_range(end=end, periods=len(closes))
    return pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "open": closes, "high": closes, "low": closes, "close": closes, "volume": 1})


def _cfg(**f):
    base = {"eps_ttm": 2.0, "nav_per_share": 20.0, "roe": 0.10, "payout_cash": 0.5, "dps_annual": 1.0}
    return {"symbol": "XYZ.N0000", "name": "XYZ", "fundamentals": {**base, **f}}


FH = [["2026-09-30", 2000.0, 20.0, 200.0], ["2026-03-31", 1900.0, 19.0, 180.0]]   # 100 mn shares, ROE ~10%
CI = {"q": 100_000_000, "qx": None, "pc": 25.0, "ltp": 25.0, "cp": 0, "hi": 25.0, "lo": 25.0, "mc": 2.5e9, "beta": 0.8}
DIVS = [{"xd": "2026-06-01", "cash": 1.0}]


def by_id(checks):
    return {c["id"]: c for c in checks}


def test_clean_stock_passes():
    c = by_id(verify.check_stock("XYZ", _cfg(), _px([25.0] * 300), FH, CI, DIVS, date(2026, 12, 14)))
    for k in ("price", "shares", "eps", "bvps", "roe", "dps", "stale", "range"):
        assert c[k]["status"] == "ok", (k, c[k])


def test_non_voting_shares_count_towards_total():
    ci = {**CI, "q": 80_000_000, "qx": 20_000_000}
    c = by_id(verify.check_stock("XYZ", _cfg(), _px([25.0] * 300), FH, ci, DIVS, date(2026, 12, 14)))
    assert c["shares"]["status"] == "ok"


def test_flags_wrong_inputs():
    ci = {**CI, "q": 140_000_000, "pc": 27.0, "hi": 100.0}
    c = by_id(verify.check_stock("XYZ", _cfg(eps_ttm=3.0, roe=0.25, nav_per_share=24), _px([25.0] * 300), FH, ci, [], date(2026, 12, 14)))
    assert c["shares"]["status"] == "fail"
    assert c["price"]["status"] in ("warn", "fail")
    assert c["range"]["status"] == "fail"
    assert c["eps"]["status"] == "fail"
    assert c["roe"]["status"] == "fail"
    assert c["bvps"]["status"] == "fail"
    assert c["dps"]["status"] == "warn"       # assumes a dividend, none paid


def test_stale_price_and_financials():
    fh = [["2025-12-31", 2000.0, 20.0, 200.0]]
    c = by_id(verify.check_stock("XYZ", _cfg(), _px([25.0] * 300, end="2026-11-20"), fh, CI, DIVS, date(2026, 12, 14)))
    assert c["fresh"]["status"] == "fail"
    assert c["stale"]["status"] == "fail"
