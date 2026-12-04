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
def fair_pb(roe: float, coe: float, g: float) -> float:
    """Justified P/B = (ROE - g) / (COE - g), guarded against a near-zero denominator."""
    return max(0.1, (roe - g) / max(coe - g, 0.01))


def scenario_inputs(cfg: dict, d_opr=0.0, d_ccpi=0.0, d_lkr=0.0) -> tuple[float, float]:
    """Return (roe, cost_of_equity) after applying macro slider moves."""
    f, s = cfg["fundamentals"], cfg["sensitivities"]
    roe = f["roe"] + s["opr_pp"]["roe"] * d_opr + s["ccpi_pp"]["roe"] * d_ccpi + s["lkr_depr_pct"]["roe"] * d_lkr
    coe = (f["cost_of_equity"] + s["opr_pp"]["cost_of_equity"] * d_opr
           + s["ccpi_pp"]["cost_of_equity"] * d_ccpi + s["lkr_depr_pct"]["cost_of_equity"] * d_lkr)
    return roe, coe


# ---------------------------------------------------------------- volatility
def estimate_vol(prices: pd.DataFrame, prior: float) -> dict:
    """Annualised vol: 50/50 blend of EWMA (lambda 0.94) and full-sample, if >= 120 returns."""
    if len(prices) < 121:
        return {"sigma": prior, "method": f"prior ({len(prices)} days stored, need 121)"}
    r = np.log(prices["close"].astype(float)).diff().dropna().to_numpy()
    lam, var = 0.94, r[:20].var()
    for x in r[20:]:
        var = lam * var + (1 - lam) * x * x
    ewma, full = math.sqrt(var * 252), r.std() * math.sqrt(252)
    return {"sigma": round(0.5 * ewma + 0.5 * full, 4), "method": f"EWMA+sample ({len(r)} returns)",
            "ewma": round(ewma, 4), "sample": round(full, 4)}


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
        out.update(runup_share=float(np.clip(np.mean(shares), 0, 1.5)), events_used=len(shares),
                   xd_drop_ratio=round(float(np.mean(drops)), 3), method="this stock's history")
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


def simulate(s0, nav0, roe, coe, g, sigma, half_life_m, schedule, runup_share,
             sentiment=0.0, sent_drift=0.04, vol_mult=1.6, n=5000, seed=7):
    """Monte Carlo weekly paths -> percentile bands. Mirrors docs/model.js."""
    rng = np.random.default_rng(seed)
    pb = fair_pb(roe, coe, g)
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
            nav -= xd.get("dps_cash", 0) + xd.get("dps_scrip", 0)
        if xd and ann is not None and ann <= k < xd["week"]:
            div = xd.get("dps_cash", 0) + xd.get("dps_scrip", 0)
            bump += runup_share * div / (pb * nav) * (k - ann + 1) / (xd["week"] - ann)
        bump += sentiment * sent_drift * min(1, k / 2) * 0.5 ** (max(0, k - 2) / 4)
        px = pb * nav * np.exp(x + bump)
        out.append({"week": k, **{f"p{q}": float(np.percentile(px, q)) for q in (10, 25, 50, 75, 90)},
                    "fair_value": pb * nav})
    return out
