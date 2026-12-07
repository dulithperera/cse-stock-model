"""Forecast model: fair value + mean reversion + volatility + corporate events.

Price is written as  S_t = FV_t * exp(x_t + bump_t)
  FV_t  : fair value per share = fair P/B x NAV_t, where NAV grows with ROE and falls
          by each dividend (cash + scrip) on its XD date -> the XD price drop falls out naturally
  x_t   : log gap between price and fair value; closes with half-life H (Ornstein-Uhlenbeck)
          and carries the random shocks (sigma)
  bump_t: temporary premiums: dividend run-up (announcement -> XD, gone after XD)
          and news sentiment (builds ~2 weeks, fades with a 4-week half-life)

docs/model.js runs the same simulation in the browser so the scenario sliders redraw live.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

WEEKS = 26
DT = 1 / 52


# ---------------------------------------------------------------- fair value
def fair_pb(roe: float, coe: float, g: float, roe_inc: float | None = None) -> float:
    """Justified P/B = (ROE - g) / (COE - g), guarded against a near-zero denominator.
    When ROE < COE, use the no-growth form ROE / COE (growth below the cost of equity adds no value).

    roe_inc (optional, used for non-bank sectors): the return earned on NEW investment, when it differs
    from the return on today's book (e.g. a power producer whose book carries revalued plant or
    projects still under construction). Value-driver form: P/B = ROE x (1 - g/ROE_inc) / (COE - g)
    -- earnings minus the reinvestment needed to grow at g, capitalised at COE - g. With ROE_inc = ROE
    it reduces to (ROE - g) / (COE - g)."""
    if roe_inc:
        return max(0.05, roe * (1 - g / roe_inc) / max(coe - g, 0.01))
    if roe < coe:
        # Growth at a return below the cost of equity destroys value, so it is given none:
        # no-growth form ROE / COE (continuous with the formula at ROE = COE).
        return max(0.05, roe / coe)
    return max(0.1, (roe - g) / max(coe - g, 0.01))


def implied_coe(roe: float, g: float, pb: float, roe_inc: float | None = None) -> float:
    """Required return the market price implies (inverse of fair_pb, growth form)."""
    return g + (roe * (1 - g / roe_inc) if roe_inc else roe - g) / pb


def scenario_inputs(cfg: dict, d_opr=0.0, d_ccpi=0.0, d_lkr=0.0, d_sector=0.0) -> tuple[float, float]:
    """Return (roe, cost_of_equity) after applying macro slider moves.
    sensitivities.sector_factor (optional) is a sector-specific driver, e.g. rainfall for hydro."""
    f, s = cfg["fundamentals"], cfg["sensitivities"]
    sf = s.get("sector_factor") or {}
    roe = (f["roe"] + s["opr_pp"]["roe"] * d_opr + s["ccpi_pp"]["roe"] * d_ccpi + s["lkr_depr_pct"]["roe"] * d_lkr
           + sf.get("roe", 0) * d_sector)
    coe = (f["cost_of_equity"] + s["opr_pp"]["cost_of_equity"] * d_opr
           + s["ccpi_pp"]["cost_of_equity"] * d_ccpi + s["lkr_depr_pct"]["cost_of_equity"] * d_lkr
           + sf.get("cost_of_equity", 0) * d_sector)
    return roe, coe


# ---------------------------------------------------------------- volatility
def estimate_vol(prices: pd.DataFrame, prior: float) -> dict:
    """Annualised vol: 50/50 blend of EWMA (lambda 0.94) and the last 3 years, if >= 120 returns."""
    if len(prices) < 121:
        return {"sigma": prior, "method": f"prior ({len(prices)} days stored, need 121)"}
    r = np.log(prices["close"].astype(float)).diff().dropna().to_numpy()
    lam, var = 0.94, r[:20].var()
    for x in r[20:]:
        var = lam * var + (1 - lam) * x * x
    recent = r[-756:]  # last ~3 years: long enough to be stable, short enough to reflect today
    ewma, full = math.sqrt(var * 252), recent.std() * math.sqrt(252)
    return {"sigma": round(0.5 * ewma + 0.5 * full, 4),
            "method": f"50% EWMA + 50% last {len(recent)} days",
            "ewma": round(ewma, 4), "sample_3y": round(full, 4)}


# ---------------------------------------------------------------- event study
def event_study(prices: pd.DataFrame, dividends: list[dict], prior_share: float, window: int = 25) -> dict:
    """Measure, from this stock's own history, the pre-XD run-up and the XD-day drop."""
    out = {"runup_share": prior_share, "events_used": 0, "detail": [], "method": "prior"}
    if len(prices) < 60:
        return out
    px = prices.assign(date=pd.to_datetime(prices["date"])).set_index("date")["close"].astype(float)
    logr = np.log(px).diff().dropna()
    normal = logr.mean()  # average daily log return, used as the 'expected' drift
    shares, drops = [], []
    for d in dividends:
        xd = pd.Timestamp(d["xd"])
        if xd not in px.index:
            later = px.index[px.index >= xd]
            if not len(later):
                continue
            xd = later[0]
        i = px.index.get_loc(xd)
        if i < window + 1:
            continue
        before, cum = px.iloc[i - 1], px.iloc[i - 1 - window]
        div = d["cash"] + d.get("scrip", 0)
        yld = div / before
        runup = math.log(before / cum) - normal * window
        xd_ret = px.iloc[i] / before - 1
        shares.append(runup / yld if yld > 0 else 0)
        drops.append(-xd_ret / yld if yld > 0 else 0)
        out["detail"].append({"xd": str(xd.date()), "yield": round(yld, 4), "runup": round(runup, 4),
                              "xd_return": round(xd_ret, 4)})
    if len(shares) >= 2:
        # medians: one crisis-year XD (e.g. 2022) shouldn't swing the estimate
        out.update(runup_share=round(float(np.clip(np.median(shares), 0, 1.5)), 3), events_used=len(shares),
                   xd_drop_ratio=round(float(np.median(drops)), 3), method=f"median of {len(shares)} past XDs")
    return out


def merge_dividends(config_divs: list[dict], yahoo_divs: list[dict]) -> list[dict]:
    """Config entries (which know the scrip part) win; Yahoo fills in other years."""
    have = [pd.Timestamp(d["xd"]) for d in config_divs]
    extra = [d for d in yahoo_divs
             if all(abs((pd.Timestamp(d["xd"]) - h).days) > 5 for h in have)]
    return sorted(config_divs + extra, key=lambda d: d["xd"])


def find_results_days(prices: pd.DataFrame, months=(2, 5, 8, 11)) -> list[str]:
    """Historical results-release days, found as the highest-volume day in each reporting window.

    CSE deadlines: quarterly interim accounts within 45 days of quarter end (mid-May/Aug/Nov);
    Q4 interim by end-Feb. Windows: days 1-20 of May/Aug/Nov, 10 Feb - 5 Mar.
    """
    if "volume" not in prices or prices["volume"].isna().all():
        return []
    df = prices.assign(date=pd.to_datetime(prices["date"]), volume=pd.to_numeric(prices["volume"], errors="coerce"))
    days = []
    for y in sorted(df["date"].dt.year.unique()):
        for m in months:
            if m == 2:
                a, b = pd.Timestamp(y, 2, 10), pd.Timestamp(y, 3, 5)
            else:
                a, b = pd.Timestamp(y, m, 1), pd.Timestamp(y, m, 20)
            w = df[(df["date"] >= a) & (df["date"] <= b)].dropna(subset=["volume"])
            if len(w) >= 8 and w["volume"].max() > 0:
                days.append(str(w.loc[w["volume"].idxmax(), "date"].date()))
    return days


def results_study(prices: pd.DataFrame, prior_mult: float, pre: int = 10, post: int = 10) -> dict:
    """Average move into results (pre-results run-up), after them, and the volatility jump."""
    out = {"runup": 0.0, "post": 0.0, "vol_multiplier": prior_mult, "events_used": 0, "method": "prior", "detail": []}
    days = find_results_days(prices)
    if len(prices) < 250 or len(days) < 4:
        return out
    px = prices.assign(date=pd.to_datetime(prices["date"])).set_index("date")["close"].astype(float)
    r = np.log(px).diff().dropna()
    normal, base_sd = r.mean(), r.std()
    ups, posts, mults = [], [], []
    for d in days:
        i = px.index.get_loc(pd.Timestamp(d))
        if i < pre + 5 or i + post >= len(px):
            continue
        ru = math.log(px.iloc[i - 1] / px.iloc[i - 1 - pre]) - normal * pre
        po = math.log(px.iloc[i + post] / px.iloc[i - 1]) - normal * (post + 1)
        win = r.iloc[i - 6:i + 5]
        ups.append(ru); posts.append(po); mults.append(win.std() / base_sd if base_sd > 0 else 1)
        out["detail"].append({"day": d, "runup": round(ru, 4), "post": round(po, 4)})
    if len(ups) >= 4:
        out.update(runup=round(float(np.median(ups)), 4), post=round(float(np.median(posts)), 4),
                   vol_multiplier=round(float(np.clip(np.median(mults), 1.0, 3.0)), 2),
                   events_used=len(ups), method=f"median of {len(ups)} past results")
    return out


# ---------------------------------------------------------------- simulation
def week_index(start: date, d: str) -> int | None:
    k = (datetime.strptime(d, "%Y-%m-%d").date() - start).days / 7
    return int(math.ceil(k)) if 0 < k <= WEEKS else None


def build_schedule(cfg: dict, start: date) -> list[dict]:
    """Map dated events to forecast weeks (1..26)."""
    sched = []
    for e in cfg.get("events", []):
        w = week_index(start, e["date"])
        if w is not None:
            sched.append({**e, "week": w})
    return sched


def results_bump(k: int, schedule: list[dict], runup: float) -> float:
    """Pre-results run-up: half in the week before last, full the week before, fades after (2-week half-life)."""
    b = 0.0
    for e in schedule:
        if e["type"] != "results":
            continue
        R = e["week"]
        if k == R - 2:
            b += runup / 2
        elif k == R - 1:
            b += runup
        elif k >= R:
            b += runup * 0.5 ** ((k - R + 1) / 2)
    return b


def simulate(s0, nav0, roe, coe, g, sigma, half_life_m, schedule, runup_share,
             sentiment=0.0, sent_drift=0.04, vol_mult=1.6, n=5000, seed=7, results_runup=0.0,
             xd_drop_ratio=1.0, pb_override=None, roe_inc=None):
    """Monte Carlo weekly paths -> percentile bands. Mirrors docs/model.js.
    pb_override: fair P/B to use instead of the formula (neutral mode for low-ROE banks)."""
    rng = np.random.default_rng(seed)
    pb = pb_override if pb_override else fair_pb(roe, coe, g, roe_inc)
    kappa = math.log(2) / (half_life_m / 12)
    x = np.full(n, math.log(s0 / (pb * nav0)))
    nav = nav0
    xd = next((e for e in schedule if e["type"] == "xd"), None)
    ann = None
    if xd:
        res = [e["week"] for e in schedule if e["type"] == "results" and e["week"] < xd["week"]]
        ann = res[-1] if res else max(0, xd["week"] - 5)
    out = []
    for k in range(1, WEEKS + 1):
        nav *= math.exp(roe * DT)
        vm = vol_mult if any(e["week"] == k and e["type"] == "results" for e in schedule) else 1.0
        x = x * math.exp(-kappa * DT) + sigma * vm * math.sqrt(DT) * rng.standard_normal(n)
        bump = 0.0
        if xd and k == xd["week"]:
            div = xd.get("dps_cash", 0) + xd.get("dps_scrip", 0)
            nav -= div
            # On XD day the price usually falls by only part of the dividend; the rest of the
            # gap to (lower) fair value closes over time like any other gap.
            x = x + (1 - min(1.0, max(0.3, xd_drop_ratio))) * div / (pb * nav)
        if xd and ann is not None and ann <= k < xd["week"]:
            div = xd.get("dps_cash", 0) + xd.get("dps_scrip", 0)
            bump += runup_share * div / (pb * nav) * (k - ann + 1) / (xd["week"] - ann)
        bump += sentiment * sent_drift * min(1, k / 2) * 0.5 ** (max(0, k - 2) / 4)
        bump += results_bump(k, schedule, results_runup)
        px = pb * nav * np.exp(x + bump)
        out.append({"week": k, **{f"p{q}": float(np.percentile(px, q)) for q in (10, 25, 50, 75, 90)},
                    "fair_value": pb * nav})
    return out
