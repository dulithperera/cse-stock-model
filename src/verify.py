"""Data checks: compare the numbers the model uses with an independent source, and with each other.

Independent source: the Colombo Stock Exchange's own company data (shares in issue, last prices, 52-week high/low),
fetched once a day into data/cse_info.json. Internal checks catch numbers that disagree with each other (EPS vs
profit / shares, ROE vs profit / equity, the research file vs the fundamentals history) and stale or odd data.

Every check returns: what we use, what the other source says, the difference, a status and a plain-language note.
  ok    within tolerance
  warn  worth a look (often a known reason, e.g. a second share class)
  fail  likely wrong; the model's output for this stock should not be trusted until fixed
  info  shown for reference, not judged

Run:  python -m src.verify   ->  docs/data/checks.json
"""
from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import cse_api, history, prices

ROOT = Path(__file__).resolve().parents[1]
INFO_FILE = ROOT / "data" / "cse_info.json"
OUT = ROOT / "docs" / "data" / "checks.json"
FIELDS = {"q": "quantityIssued", "ltp": "lastTradedPrice", "cp": "closingPrice", "pc": "previousClose",
          "hi": "p12HiPrice", "lo": "p12LowPrice", "mc": "marketCap"}
SA = "https://stockanalysis.com/quote/cose/{sym}/statistics/"
CSE = "https://www.cse.lk/pages/company-profile/company-profile.component.html?symbol={sym}"


# ------------------------------------------------------------------ fetch
def fetch_cse_info(symbols: list[str], log=print) -> dict:
    """CSE company summary for each symbol (shares in issue, prices, 52-week range, beta). Keeps the last good
    value for any symbol the API fails on."""
    old = json.loads(INFO_FILE.read_text()).get("data", {}) if INFO_FILE.exists() else {}
    out, got = dict(old), 0
    today = date.today()
    for s in symbols:
        js = cse_api.post("companyInfoSummery", {"symbol": s}, retries=1) or {}
        x, b = js.get("reqSymbolInfo") or {}, js.get("reqSymbolBetaInfo") or {}
        if x.get("quantityIssued"):
            prev = old.get(s, {})
            rec = {k: x.get(v) for k, v in FIELDS.items()} | {"beta": b.get("betaValueSPSL"), "fetched": str(today),
                                                                "qx": prev.get("qx"), "qx_checked": prev.get("qx_checked")}
            # non-voting (X) share class: look it up monthly, or daily for companies that have one
            if rec["qx"] or not rec["qx_checked"] or (today - date.fromisoformat(rec["qx_checked"])).days > 30:
                xs = (cse_api.post("companyInfoSummery", {"symbol": s.replace(".N0000", ".X0000")}, retries=0) or {}).get("reqSymbolInfo") or {}
                rec["qx"], rec["qx_checked"] = xs.get("quantityIssued") or None, str(today)
            out[s] = rec
            got += 1
        time.sleep(0.15)
    log(f"CSE company info: {got}/{len(symbols)} fetched")
    INFO_FILE.write_text(json.dumps({"source": "cse.lk companyInfoSummery", "data": out}, indent=0))
    return out


def load_cse_info() -> dict:
    return json.loads(INFO_FILE.read_text()).get("data", {}) if INFO_FILE.exists() else {}


# ------------------------------------------------------------------ helpers
def _chk(cid, label, ours, ref, status, note, src=None, diff=None, fmt="num"):
    return {"id": cid, "label": label, "ours": ours, "ref": ref, "diff": diff, "status": status, "note": note,
            "source": src, "fmt": fmt}


def _rel(a, b):
    return None if a in (None, 0) or b in (None, 0) else a / b - 1


def _grade(d, ok, warn):
    if d is None:
        return "info"
    return "ok" if abs(d) <= ok else ("warn" if abs(d) <= warn else "fail")


def our_shares_mn(fh_rows, f):
    """Shares (mn) implied by the fundamentals we use: equity / BVPS, else profit / EPS."""
    if fh_rows:
        _pe, eq, bvps, ni = fh_rows[0]
        if eq and bvps:
            return eq / bvps, "equity ÷ book value per share"
        if ni and f.get("eps_ttm"):
            return ni / f["eps_ttm"], "profit ÷ EPS"
    return None, None


# ------------------------------------------------------------------ checks for one stock
def check_stock(name, cfg, px, fh_rows, ci, divs, today: date) -> list[dict]:
    sym, f = cfg["symbol"], cfg["fundamentals"]
    out = []
    last = px.iloc[-1] if len(px) else None
    lp, ld = (float(last["close"]), last["date"]) if last is not None else (None, None)
    cse_src = {"name": "CSE", "url": CSE.format(sym=sym)}
    sa_src = {"name": "StockAnalysis", "url": SA.format(sym=sym)}

    # 1. last price vs CSE
    if ci and lp is not None:
        # our last close is from the last finished session; CSE's previousClose is the same number until
        # today's session closes, then closingPrice/lastTradedPrice take over
        ref = ci.get("pc") if ld < str(today) else (ci.get("cp") or ci.get("ltp") or ci.get("pc"))
        d = _rel(lp, ref)
        out.append(_chk("price", f"Last close ({ld})", lp, ref, _grade(d, 0.005, 0.03),
                        "Matches the exchange." if d is not None and abs(d) <= 0.005 else
                        "Differs from the exchange's last close; a late trade or a missed day.", cse_src, d))
    # 2. stale price
    if ld:
        age = np.busday_count(ld, str(today))
        st = "ok" if age <= 3 else ("warn" if age <= 10 else "fail")
        out.append(_chk("fresh", "Days since last trade", int(age), None, st,
                        "Trades regularly." if st == "ok" else
                        f"No trade for {age} trading days: thinly traded or suspended, so the price may be stale.", None, None, "int"))
    # 3. shares in issue
    ours, how = our_shares_mn(fh_rows, f)
    cse_total = ((ci.get("q") or 0) + (ci.get("qx") or 0)) / 1e6 if ci and ci.get("q") else None
    if cse_total and ours:
        d = _rel(ours, cse_total)
        st = _grade(d, 0.02, 0.10)
        xnote = " (voting + non-voting shares)" if ci.get("qx") else ""
        note = (f"Matches the exchange{xnote}." if st == "ok" else
                "Differs from CSE's shares in issue: a rights issue, scrip dividend, split or buyback since the accounts, "
                "or profit and EPS on different bases. Per-share figures (EPS, book value, fair value) may be off by about this much.")
        out.append(_chk("shares", f"Shares in issue, mn ({how})", round(ours, 2), round(cse_total, 2), st, note, cse_src, d))
    # 4. 52-week range vs CSE (CSE's figures are not split-adjusted and include intraday trades)
    if ci and ci.get("hi") and len(px):
        yr = px[px["date"] >= str(today - timedelta(days=365))]
        if len(yr) > 20:
            hcol = yr["high"].astype(float) if "high" in yr and yr["high"].notna().mean() > 0.8 else yr["close"].astype(float)
            lcol = yr["low"].astype(float) if "low" in yr and yr["low"].notna().mean() > 0.8 else yr["close"].astype(float)
            oh, ol = float(hcol.max()), float(lcol.min())
            dh, dl = _rel(oh, ci["hi"]), _rel(ol, ci["lo"])
            split_recent = any(s["date"] >= str(today - timedelta(days=365)) for s in (cfg.get("splits") or []))
            worst = max(abs(dh or 0), abs(dl or 0))
            if split_recent and worst > 0.05:
                st, note = "info", "CSE's 52-week range is not adjusted for the recent split in the config; our prices are."
            elif worst > 0.30:
                st, note = "fail", "Our 52-week high or low is far from CSE's: probably a split or rights issue missing from the config, or bad prints."
            elif worst > 0.06:
                st, note = "warn", "Our 52-week range differs from CSE's: check for a missing split, a bad print or missing days."
            else:
                st, note = "ok", "Price history matches the exchange's 52-week range."
            out.append(_chk("range", "52-week high / low", f"{oh:,.2f} / {ol:,.2f}", f"{ci['hi']:,.2f} / {ci['lo']:,.2f}",
                            st, note, cse_src, (dh if abs(dh or 0) >= abs(dl or 0) else dl), "text"))
    # 5. EPS vs profit / shares
    if fh_rows and f.get("eps_ttm") and cse_total:
        ni = fh_rows[0][3]
        if ni is not None:
            implied = ni / cse_total
            d = _rel(f["eps_ttm"], implied)
            out.append(_chk("eps", "EPS, last 12 months (Rs)", f["eps_ttm"], round(implied, 2), _grade(d, 0.03, 0.10),
                            "Consistent with reported profit and shares." if abs(d or 0) <= 0.03 else
                            "EPS doesn't match profit ÷ shares: a share-count change, preference dividends, or an EPS from a different period.",
                            sa_src, d))
    # 6. book value per share: research file vs fundamentals history
    if fh_rows and fh_rows[0][2]:
        d = _rel(f["nav_per_share"], fh_rows[0][2])
        out.append(_chk("bvps", f"Book value per share (Rs, {fh_rows[0][0]})", f["nav_per_share"], fh_rows[0][2], _grade(d, 0.02, 0.08),
                        "Research file and statements agree." if abs(d or 0) <= 0.02 else
                        "Research file and latest statement differ: one of them is out of date.", sa_src, d))
    # 7. ROE vs profit / equity
    if fh_rows and fh_rows[0][2] and fh_rows[0][3] is not None and ours:
        sh = cse_total or ours
        eq_end = fh_rows[0][1] or fh_rows[0][2] * sh
        pe0 = pd.Timestamp(fh_rows[0][0])
        ni = fh_rows[0][3]
        # ROE can be quoted on closing or average equity; accept anything between profit / closing equity and
        # profit / average of closing and any balance sheet 5-20 months earlier
        cands = [ni / eq_end] if eq_end and eq_end > 0 else []
        for r0 in fh_rows[1:]:
            if 150 <= (pe0 - pd.Timestamp(r0[0])).days <= 600 and r0[2]:
                ep = r0[1] or r0[2] * sh
                if ep and ep > 0 and eq_end > 0:
                    cands.append(ni / ((eq_end + ep) / 2))
        if cands:
            lo, hi = min(cands), max(cands)
            r = f["roe"]
            d = 0.0 if lo <= r <= hi else (r - hi if r > hi else r - lo)
            st = "ok" if abs(d) <= 0.015 else ("warn" if abs(d) <= 0.06 else "fail")
            out.append(_chk("roe", "Return on equity", r, f"{lo:.1%} – {hi:.1%}", st,
                            "Consistent with last-12-month profit ÷ equity (closing or average)." if st == "ok" else
                            "The ROE the model uses differs from last-12-month profit ÷ equity. Fair value depends directly on ROE, "
                            "so check whether a one-off gain/loss was removed on purpose or the input is out of date.",
                            sa_src, d, "pct"))
    # 8. dividends: research file vs paid in the last 12 months
    yr_divs = [d for d in divs if d["xd"] >= str(today - timedelta(days=365))]
    paid = round(sum(float(d.get("cash") or 0) for d in yr_divs), 3)
    dps = f.get("dps_annual")
    if dps is None:
        hist = sorted(cfg.get("dividend_history", []), key=lambda d: d["xd"])
        dps = float(hist[-1]["cash"]) if hist and hist[-1]["xd"] >= "2025-01-01" else 0.0
    if dps or paid:
        d = _rel(dps, paid) if paid else None
        if paid == 0 and dps:
            st, note = "warn", "The model assumes a dividend, but none was paid in the last 12 months (or the dividend feed missed it)."
        elif d is not None and abs(d) > 0.35:
            st, note = "warn", "Assumed dividend differs from what was paid in the last 12 months (interim vs final, a special, or a change)."
        else:
            st, note = "ok", "Assumed dividend is in line with recent payments."
        out.append(_chk("dps", "Dividend per share, Rs (assumed vs paid in 12 months)", dps, paid, st, note,
                        {"name": "Yahoo/CSE dividend feed", "url": None}, d))
    # 9. freshness of fundamentals
    if fh_rows:
        pe = datetime.strptime(fh_rows[0][0], "%Y-%m-%d").date()
        age = (today - pe).days
        st = "ok" if age <= 140 else ("warn" if age <= 230 else "fail")
        out.append(_chk("stale", "Latest financials (period end)", str(pe), None, st,
                        f"{age} days old. " + ("Current." if st == "ok" else
                        "Newer quarterly results are probably out; fundamentals need refreshing."), sa_src, None, "text"))
    # 10. valuation consistency: P/E and P/B shown vs price ÷ EPS / book
    if lp and f.get("nav_per_share"):
        out.append(_chk("mcap", "Market value, Rs bn (price × CSE shares)", round(lp * ci["q"] / 1e9, 1) if ci and ci.get("q") else None,
                        round(ci["mc"] / 1e9, 1) if ci and ci.get("mc") else None, "info",
                        "For reference: CSE values the listed (N) shares at its latest price.", cse_src))
    if ci and ci.get("beta") is not None:
        out.append(_chk("beta", "Beta vs S&P SL20 (CSE)", None, round(float(ci["beta"]), 2), "info",
                        "How much the stock has moved with the market: 1 = in line, below 1 = calmer.", cse_src))
    return out


def run(stocks: dict | None = None, fetch: bool = False, log=print) -> dict:
    if stocks is None:
        site = yaml.safe_load((ROOT / "config" / "site.yaml").read_text())
        stocks = {s: yaml.safe_load((ROOT / "config" / "stocks" / f"{s}.yaml").read_text()) for s in site["stocks"]}
    info = fetch_cse_info([c["symbol"] for c in stocks.values()], log) if fetch else load_cse_info()
    fh = json.loads((ROOT / "data" / "fundamentals_history.json").read_text())["data"]
    today = date.today()
    res, counts = {}, {"ok": 0, "warn": 0, "fail": 0, "info": 0}
    for name, cfg in stocks.items():
        sym = cfg["symbol"]
        px = history.drop_bad_prints(history.apply_splits(prices.load(sym), cfg.get("splits")))
        divs = history.adjust_dividends(history.load_dividends(sym), cfg.get("splits"))
        try:
            checks = check_stock(name, cfg, px, fh.get(name), info.get(sym), divs, today)
        except Exception as e:     # a broken check must never break the run
            checks = [_chk("error", "Data check", None, None, "warn", f"Check could not run: {e}")]
        for c in checks:
            counts[c["status"]] += 1
        judged = [c["status"] for c in checks if c["status"] != "info"]
        worst = "fail" if "fail" in judged else ("warn" if "warn" in judged else "ok")
        res[name] = {"symbol": sym, "label": cfg["name"], "group": cfg.get("sector_group", "Banks"), "worst": worst,
                     "n": {k: sum(c["status"] == k for c in checks) for k in ("ok", "warn", "fail")}, "checks": checks}
    info_dates = sorted({v.get("fetched") for v in info.values() if v.get("fetched")})
    out = {"generated": str(datetime.now())[:16], "cse_info_date": info_dates[-1] if info_dates else None,
           "counts": counts, "stocks": res}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":"), default=str))
    return out


if __name__ == "__main__":
    import sys
    r = run(fetch="--fetch" in sys.argv)
    print(r["counts"])
    by = {}
    for n, s in r["stocks"].items():
        for c in s["checks"]:
            if c["status"] in ("warn", "fail"):
                by.setdefault((c["id"], c["status"]), []).append(n)
    for k, v in sorted(by.items()):
        print(k, len(v), " ".join(v[:40]))
