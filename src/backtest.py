"""Backtest: would the model have worked if it had been run in the past?

Two tests, both point-in-time (only information available on the formation date is used):

1. Forecast bands (prices only, 2017 onwards). Each month-end, for every stock with a year of history, estimate
   volatility from prices up to that day, simulate the 4/13/26-week bands exactly as the live model does (with no
   valuation pull, so this tests the uncertainty model), then check where the price actually ended up.
   A well-calibrated model puts ~80% of outcomes inside the 80% band and ~50% inside the 50% band.

2. Value signal (mid-2022 onwards, limited by five years of free annual statements). Each month-end, rebuild every
   company's fair value from the last annual report public by then (period end + 90 days): book value per share,
   ROE, and the sector method (peer-median required return, peer P/B-vs-ROE fit, or bank formula). Within each
   sector, the cheapest third (largest gap to fair value) is compared with the dearest third over the next
   1, 3 and 6 months. Research judgements made today (low-confidence overrides) are NOT used; only mechanical rules.

Run:  python -m src.backtest   ->  docs/data/backtest.json
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import history, model, prices

ROOT = Path(__file__).resolve().parents[1]
LAG_DAYS = 90             # annual results assumed public 90 days after the period end
HORIZONS = {1: 21, 3: 63, 6: 126}      # months -> trading days
BAND_WEEKS = (4, 13, 26)


def load_universe():
    site = yaml.safe_load((ROOT / "config" / "site.yaml").read_text())
    cfgs = {s: yaml.safe_load((ROOT / "config" / "stocks" / f"{s}.yaml").read_text()) for s in site["stocks"]}
    px = {}
    for s, c in cfgs.items():
        p = history.drop_bad_prints(history.apply_splits(prices.load(c["symbol"]), c.get("splits")))
        if len(p):
            p = p.assign(date=pd.to_datetime(p["date"])).set_index("date")["close"].astype(float)
            px[s] = p[~p.index.duplicated()].sort_index()
    return cfgs, px


def month_ends(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="BME"))


def price_on(s: pd.Series, t: pd.Timestamp):
    v = s[:t]
    return (float(v.iloc[-1]), v.index[-1]) if len(v) and (t - v.index[-1]).days <= 10 else (None, None)


def fwd_price(s: pd.Series, t: pd.Timestamp, days: int):
    after = s[t + pd.Timedelta(days=1):]
    return float(after.iloc[days - 1]) if len(after) >= days else None


# ------------------------------------------------------------------ 1. bands
def band_test(cfgs, px, start="2017-01-31", end=None, n=600) -> dict:
    end = end or str((pd.Timestamp.today() - pd.Timedelta(days=190)).date())
    rows = []
    for s, p in px.items():
        hl = cfgs[s]["model"]["mean_reversion_half_life_months"]
        prior = cfgs[s]["model"]["vol_prior_annual"]
        for t in month_ends(start, end):
            hist = p[:t]
            if len(hist) < 252 or (t - hist.index[-1]).days > 10:
                continue
            s0 = float(hist.iloc[-1])
            vol = model.estimate_vol(pd.DataFrame({"close": hist.values}), prior)["sigma"]
            bands = {b["week"]: b for b in model.simulate(s0, s0, 0.10, 0.12, 0.05, vol, hl, [], 0.0, n=n, pb_override=1.0)}
            for w in BAND_WEEKS:
                a = p[t + pd.Timedelta(days=7 * w):]
                if a.empty:
                    continue
                a = float(a.iloc[0])
                b = bands[w]
                rows.append({"sym": s, "group": cfgs[s].get("sector_group", "Banks"), "t": t, "w": w, "sigma": vol,
                             "in80": b["p10"] <= a <= b["p90"], "in50": b["p25"] <= a <= b["p75"],
                             "below10": a < b["p10"], "above90": a > b["p90"]})
    df = pd.DataFrame(rows)
    out = {"n": int(len(df)), "start": start, "end": end, "by_horizon": [], "by_year": [], "by_group": []}
    if df.empty:
        return out
    agg = lambda g: {"n": int(len(g)), "in80": round(float(g.in80.mean()), 3), "in50": round(float(g.in50.mean()), 3),
                     "below10": round(float(g.below10.mean()), 3), "above90": round(float(g.above90.mean()), 3)}
    out["by_horizon"] = [{"weeks": int(w), **agg(g)} for w, g in df.groupby("w")]
    d26 = df[df.w == 26]
    out["by_year"] = [{"year": int(y), **agg(g)} for y, g in d26.groupby(d26.t.dt.year)]
    out["by_group"] = [{"group": k, **agg(g)} for k, g in d26.groupby("group")]
    return out


# ------------------------------------------------------------------ 2. value signal
def fundamentals_at(rows, cfg, t: pd.Timestamp):
    """Latest fiscal-year row public at t -> (bvps, roe). rows: [[period_end, equity, bvps, ni], ...] newest first;
    the first row is TTM (skipped: TTM is not a fiscal year and was not known in the past)."""
    fys = [r for r in rows[1:] if r[2] and r[3] is not None]
    for i, (pe, eq, bvps, ni) in enumerate(fys):
        if pd.Timestamp(pe) + pd.Timedelta(days=LAG_DAYS) > t:
            continue
        if bvps <= 0:
            return None
        if eq:
            roe = ni / eq
        else:
            # equity not reported: scale today's equity by book value per share (assumes a stable share count)
            ttm = rows[0]
            f = cfg["fundamentals"]
            eq_now = ttm[3] / f["roe"] if f["roe"] else None
            if not eq_now or not ttm[2]:
                return None
            roe = ni / (eq_now * bvps / ttm[2])
        return bvps, roe
    return None


def value_test(cfgs, px, start="2022-06-30", end=None) -> dict:
    fh = json.loads((ROOT / "data" / "fundamentals_history.json").read_text())["data"]
    end = end or str((pd.Timestamp.today() - pd.Timedelta(days=185)).date())
    recs = []
    for t in month_ends(start, end):
        snap = {}
        for s, c in cfgs.items():
            if s not in fh or s not in px:
                continue
            p0, _ = price_on(px[s], t)
            fa = fundamentals_at(fh[s], c, t)
            if p0 is None or fa is None:
                continue
            bvps, roe = fa
            f = c["fundamentals"]
            snap[s] = {"group": c.get("sector_group", "Banks"), "price": p0, "bvps": bvps, "pb": p0 / bvps, "roe": roe,
                       "g": f["long_run_growth"], "method": f["cost_of_equity"], "roe_inc": f.get("roe_incremental"),
                       "prem": f.get("coe_premium", 0.0), "fixed": f["cost_of_equity"] if isinstance(f["cost_of_equity"], (int, float)) else None}
        # group-level parameters at t
        groups = {}
        for s, v in snap.items():
            groups.setdefault(v["group"], []).append(s)
        for gname, mem in groups.items():
            meth = snap[mem[0]]["method"]
            if meth == "sector":
                imp = [model.implied_coe(snap[m]["roe"], snap[m]["g"], snap[m]["pb"],
                                         min(max(snap[m]["roe"], 0.12), 0.35) if snap[m]["roe_inc"] else None)
                       for m in mem if snap[m]["roe"] > snap[m]["g"] + 0.04]
                med = float(np.median(imp)) if len(imp) >= 3 else None
                for m in mem:
                    v = snap[m]
                    if med is None or v["roe"] <= v["g"] + 0.04:
                        continue
                    coe = max(v["g"] + 0.02, med + v["prem"])
                    ri = min(max(v["roe"], 0.12), 0.35) if v["roe_inc"] else None
                    v["fv"] = model.fair_pb(v["roe"], coe, v["g"], ri) * v["bvps"]
            elif meth == "sector_pb_roe":
                pts = [(snap[m]["roe"], math.log(snap[m]["pb"]), m) for m in mem if snap[m]["roe"] > 0]
                if len(pts) < 6:
                    continue
                x = np.array([a for a, _, _ in pts]); y = np.array([b for _, b, _ in pts])
                keep = np.ones(len(x), bool)
                for _ in range(2):
                    b, a = np.polyfit(x[keep], y[keep], 1)
                    res = y - (a + b * x)
                    mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826
                    keep = np.abs(res) <= 2.5 * max(mad, 0.05)
                    if keep.sum() < 6:
                        break
                b, a = np.polyfit(x[keep], y[keep], 1)
                for (r, _, m), k in zip(pts, keep):
                    if k:
                        snap[m]["fv"] = math.exp(a + max(b, 0) * r) * snap[m]["bvps"]
            else:      # fixed numeric COE (banks, real estate)
                for m in mem:
                    v = snap[m]
                    if v["roe"] <= v["g"] + (0.0 if gname == "Banks" else 0.04):
                        continue
                    v["fv"] = model.fair_pb(v["roe"], v["fixed"], v["g"], min(max(v["roe"], 0.12), 0.35) if v["roe_inc"] else None) * v["bvps"]
        for s, v in snap.items():
            if "fv" not in v:
                continue
            r = {"t": t, "sym": s, "group": v["group"], "gap": v["fv"] / v["price"] - 1, "pb": v["pb"], "roe": v["roe"]}
            for m, d in HORIZONS.items():
                fp = fwd_price(px[s], t, d)
                r[f"r{m}"] = fp / v["price"] - 1 if fp else None
            recs.append(r)
    df = pd.DataFrame(recs)
    return summarise_value(df, start, end)


def summarise_value(df: pd.DataFrame, start, end) -> dict:
    out = {"start": start, "end": end, "n": int(len(df)), "overall": {}, "by_group": [], "by_year": [], "monthly": []}
    if df.empty:
        return out
    # tercile within each group-month (groups with >= 6 valued stocks)
    df = df.copy()
    df["size"] = df.groupby(["t", "group"])["gap"].transform("size")
    df = df[df["size"] >= 6]
    df["rank"] = df.groupby(["t", "group"])["gap"].rank(pct=True)
    df["leg"] = np.where(df["rank"] > 2 / 3, "cheap", np.where(df["rank"] <= 1 / 3, "dear", "mid"))

    def spread(d: pd.DataFrame, h: int):
        col = f"r{h}"
        d = d.dropna(subset=[col])
        m = d.groupby(["t", "leg"])[col].mean().unstack()
        if not {"cheap", "dear"} <= set(m.columns):
            return None
        sp = (m["cheap"] - m["dear"]).dropna()
        allm = d.groupby("t")[col].mean()
        ic = d.groupby("t").apply(lambda g: g["gap"].rank().corr(g[col].rank()) if len(g) >= 6 else np.nan).dropna()
        # non-overlapping formations for the t-stat (every h months)
        step = sp.iloc[::h]
        tstat = float(step.mean() / (step.std(ddof=1) / math.sqrt(len(step)))) if len(step) >= 3 and step.std() > 0 else None
        return {"months": int(len(sp)), "cheap": round(float(m["cheap"].mean()), 4), "dear": round(float(m["dear"].mean()), 4),
                "all": round(float(allm.mean()), 4), "spread": round(float(sp.mean()), 4),
                "spread_positive_share": round(float((sp > 0).mean()), 3), "ic": round(float(ic.mean()), 3),
                "t_stat_nonoverlap": round(tstat, 2) if tstat is not None else None, "series": sp}

    for h in HORIZONS:
        r = spread(df, h)
        if r:
            ser = r.pop("series")
            out["overall"][f"{h}m"] = r
            if h == 6:
                out["monthly"] = [{"t": str(k.date()), "spread_6m": round(float(v), 4)} for k, v in ser.items()]
    for gname, g in df.groupby("group"):
        r = spread(g, 6)
        if r:
            r.pop("series")
            out["by_group"].append({"group": gname, "stocks_per_month": round(float(g.groupby("t").size().mean()), 1), **r})
    for y, g in df.groupby(df["t"].dt.year):
        r = spread(g, 6)
        if r:
            r.pop("series")
            out["by_year"].append({"year": int(y), **r})
    return out


def band_scales(bands: dict) -> dict:
    """Per-sector multiplier on volatility so the 26-week 80% band would have held ~80% of past outcomes.
    If a sector's band held only c of outcomes, the band behaved like +/- z with z = Phi^-1((1+c)/2); scaling
    sigma by 1.2816 / z restores 80%. Clipped to [0.8, 1.4] and only used with 300+ past forecasts."""
    from statistics import NormalDist
    out = {}
    for g in bands.get("by_group", []):
        if g["n"] < 300 or not 0.3 < g["in80"] < 0.99:
            continue
        z = NormalDist().inv_cdf((1 + g["in80"]) / 2)
        out[g["group"]] = {"scale": round(min(max(1.2816 / z, 0.8), 1.4), 3), "in80_before": g["in80"], "n": g["n"]}
    return out


def run() -> dict:
    cfgs, px = load_universe()
    res = {"generated": str(date.today()), "bands": band_test(cfgs, px), "value": value_test(cfgs, px)}
    res["band_scales"] = band_scales(res["bands"])
    (ROOT / "data" / "band_calibration.json").write_text(json.dumps(res["band_scales"], indent=1))
    (ROOT / "docs" / "data" / "backtest.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"bands": r["bands"]["by_horizon"], "value": r["value"]["overall"]}, indent=1, default=str))
