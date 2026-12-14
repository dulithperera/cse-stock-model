"""Daily run: update prices and news, calibrate the model, write dashboard JSON.

    python -m src.build              # full run (network)
    python -m src.build --offline    # skip fetching; rebuild JSON from stored data
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

import pandas as pd

from . import calibrate, history, macro as macro_mod, model, news, market, prices, sotp, track, verify

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def latest_dps(cfg: dict) -> float:
    """Most recent full-year cash dividend per share (from the dividend history in the config)."""
    if cfg["fundamentals"].get("dps_annual") is not None:   # companies paying several interims a year
        return float(cfg["fundamentals"]["dps_annual"])
    h = sorted(cfg.get("dividend_history", []), key=lambda d: d["xd"])
    if not h:
        return 0.0
    # ignore stale dividends (no payment in the last ~2 years)
    return float(h[-1]["cash"]) if h[-1]["xd"] >= "2025-01-01" else 0.0


def sector_required_returns(stocks: dict) -> dict:
    """For sectors valued relative to peers: each member's market-implied required return (from its
    price, book, ROE and growth), and the sector median. Members marked valuation_confidence: low or
    with ROE at/below growth are excluded from the median."""
    out: dict = {}
    for cfg in stocks.values():
        f = cfg["fundamentals"]
        if f.get("cost_of_equity") != "sector":
            continue
        group = cfg.get("sector_group", "Banks")
        px = prices.load(cfg["symbol"])
        if not len(px) or f["roe"] <= f["long_run_growth"]:
            continue
        pb = float(px.iloc[-1]["close"]) / f["nav_per_share"]
        ic = model.implied_coe(f["roe"], f["long_run_growth"], pb, f.get("roe_incremental"))
        entry = out.setdefault(group, {"members": {}})
        entry["members"][cfg["symbol"]] = {"implied": round(ic, 4), "used": cfg.get("valuation_confidence") != "low"}
    for g, e in out.items():
        used = sorted(v["implied"] for v in e["members"].values() if v["used"])
        e["median"] = float(pd.Series(used).median()) if used else None
        e["n"] = len(used)
    return out


def sector_pb_fits(stocks: dict) -> dict:
    """For asset-heavy sectors priced on book (hotels): fit log(P/B) = a + b x ROE across the sector's
    profitable members, drop outliers (> 2.5 robust SDs), refit. A company's fair P/B is the fitted value
    at its own ROE: what peers with the same profitability trade at."""
    import numpy as np
    pts: dict = {}
    for cfg in stocks.values():
        f = cfg["fundamentals"]
        if f.get("cost_of_equity") != "sector_pb_roe" or cfg.get("valuation_confidence") == "low" or f["roe"] <= 0:
            continue
        px = prices.load(cfg["symbol"])
        if not len(px) or f["nav_per_share"] <= 0:
            continue
        pts.setdefault(cfg.get("sector_group", "Banks"), {})[cfg["symbol"]] = (f["roe"], float(px.iloc[-1]["close"]) / f["nav_per_share"])
    out = {}
    for g, d in pts.items():
        keys = list(d)
        x = np.array([d[k][0] for k in keys]); y = np.log([d[k][1] for k in keys])
        keep = np.ones(len(keys), bool)
        for _ in range(2):
            if keep.sum() < 6:
                break
            b, a = np.polyfit(x[keep], y[keep], 1)
            res = y - (a + b * x)
            mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826
            keep = np.abs(res) <= 2.5 * max(mad, 0.05)
        if keep.sum() < 6:
            continue
        b, a = np.polyfit(x[keep], y[keep], 1)
        b = max(b, 0.0)
        pred = a + b * x[keep]
        r2 = 1 - ((y[keep] - pred) ** 2).sum() / max(((y[keep] - y[keep].mean()) ** 2).sum(), 1e-9)
        out[g] = {"a": round(float(a), 4), "b": round(float(b), 3), "r2": round(float(r2), 2), "n": int(keep.sum()),
                  "excluded": [k for k, kp in zip(keys, keep) if not kp]}
    return out


def earnings_check(sym: str, eh: dict) -> dict | None:
    """Compare trailing-12-month profit with the average of the last three fiscal years. A big gap usually means a
    one-off gain or loss, or a cyclical peak or trough, which an ROE-based fair value would treat as permanent."""
    e = eh.get(sym)
    if not e or e.get("ttm") is None or len([x for x in e["fy"] if x is not None]) < 2:
        return None
    fy = [x for x in e["fy"] if x is not None]
    avg, ttm = sum(fy) / len(fy), e["ttm"]
    yrs = ", ".join(f"{x:,.0f}" for x in fy)
    out = {"ttm": ttm, "fy": fy, "latest_fy": e.get("latest_fy"), "avg3": round(avg, 2), "ratio": None, "flag": None, "text": None}
    if ttm <= 0:
        return out
    if avg <= 0:
        out.update(flag="turnaround", text=f"Profitable over the last 12 months (Rs {ttm:,.0f} mn) after losses on average in the "
                                           f"last three years (Rs mn: {yrs}); today's ROE may not last.")
        return out
    r = ttm / avg
    out["ratio"] = round(r, 2)
    if r >= 1.6 and ttm >= 1.3 * fy[0]:
        out.update(flag="spike", text=f"Last-12-month profit (Rs {ttm:,.0f} mn) jumped to {r:.1f}x the average of the last three "
                                      f"years (Rs mn: {yrs}) and is well above the latest full year. Check for one-off gains or a "
                                      f"cyclical peak before trusting the fair value.")
    elif r >= 2.0:
        out.update(flag="elevated", text=f"Profit has held at a much higher level for a full year (last 12 months Rs {ttm:,.0f} mn, "
                                         f"{r:.1f}x the three-year average; Rs mn: {yrs}). Likely a recovery from the 2022-23 "
                                         f"crisis, but the fair value assumes it lasts.")
    elif r <= 0.6:
        out.update(flag="slump", text=f"Last-12-month profit (Rs {ttm:,.0f} mn) is only {r:.0%} of the three-year average "
                                      f"(Rs mn: {yrs}); if profits recover, the fair value would be higher.")
    return out


def weekly(px: pd.DataFrame) -> list[dict]:
    """Friday-ending weekly closes for the full stored history (for the long-history chart)."""
    s = px.assign(date=pd.to_datetime(px["date"])).set_index("date")["close"].astype(float)
    w = s.resample("W-FRI").last().dropna()
    return [{"date": str(d.date()), "close": round(float(v), 2)} for d, v in w.items()]


def news_weekly(items: list[dict], weeks: int = 52) -> list[dict]:
    """Headlines per week with their average tone and importance-weighted tone, for the news timeline chart."""
    if not items:
        return []
    df = pd.DataFrame([{"date": i.get("date"), "tone": i.get("tone") or 0.0, "w": i.get("weight") or 0.0} for i in items if i.get("date")])
    if df.empty:
        return []
    df["wk"] = pd.to_datetime(df["date"]).dt.to_period("W").dt.start_time
    cut = pd.Timestamp.today().normalize() - pd.Timedelta(weeks=weeks)
    df = df[df["wk"] >= cut]
    out = []
    for wk, g in df.groupby("wk"):
        wsum = g["w"].sum()
        out.append({"week": str(wk.date()), "n": int(len(g)), "pos": int((g["tone"] > 0).sum()), "neg": int((g["tone"] < 0).sum()),
                    "tone": round(float((g["tone"] * g["w"]).sum() / wsum), 3) if wsum else 0.0})
    return out


def run(offline: bool = False) -> None:
    site = load_yaml(ROOT / "config" / "site.yaml")
    macro = macro_mod.load(load_yaml(ROOT / "config" / "macro.yaml"), offline=offline)
    stocks = {s: load_yaml(ROOT / "config" / "stocks" / f"{s}.yaml") for s in site["stocks"]}
    now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    OUT.mkdir(parents=True, exist_ok=True)

    symbols = [c["symbol"] for c in stocks.values()]
    status = {} if offline else prices.update(symbols)
    if not offline:
        news.backfill(stocks)               # one-off history pull for calibration; resumes until done
    try:                                    # data checks against the exchange's own figures (docs/data/checks.json)
        dq = verify.run(stocks, fetch=not offline)["stocks"]
    except Exception as e:
        print(f"data checks failed: {e}")
        dq = {}
    calib = calibrate.run(stocks)           # news-type weights from past price reactions
    news.CALIBRATED = calibrate.load_weights()

    bcf = ROOT / "data" / "band_calibration.json"
    band_cal = json.loads(bcf.read_text()) if bcf.exists() else {}
    ehf = ROOT / "data" / "earnings_history.json"
    eh = json.loads(ehf.read_text()).get("data", {}) if ehf.exists() else {}
    fhf = ROOT / "data" / "fundamentals_history.json"
    fh_all = json.loads(fhf.read_text()).get("data", {}) if fhf.exists() else {}
    try:                                    # ASPI (spliced onto a tracked-stock index before CSE's 1-year history)
        mkt = market.write(stocks, OUT)
    except Exception as e:
        print(f"market series failed: {e}")
        mkt = pd.DataFrame()
    mkt_regimes = history.regime_stats(mkt) if len(mkt) else []
    sector_coe = sector_required_returns(stocks)
    pb_fits = sector_pb_fits(stocks)
    try:
        sotp_res = sotp.run()                # look-through values for holding companies
    except Exception as e:                   # never let it break the daily run
        print(f"sotp failed: {e}")
        sotp_res = {"values": {}, "used": []}
    (OUT / "sotp.json").write_text(json.dumps(
        {k: v for k, v in sotp_res.items() if k != "values"} | {"values": {
            p: {k: x for k, x in v.items() if k != "history"} for p, v in sotp_res["values"].items()}}, indent=1, default=str))

    index, track_rows = [], []
    for name, cfg in stocks.items():
        sym = cfg["symbol"]
        px = history.drop_bad_prints(history.apply_splits(prices.load(sym), cfg.get("splits")))
        if offline:
            nws = json.loads((ROOT / "data" / "news" / f"{sym}.json").read_text()) \
                if (ROOT / "data" / "news" / f"{sym}.json").exists() else []
            nws = news.process(nws, cfg.get("news", {}).get("must_mention", []))
            news_out = {"items": nws, "sentiment": news.sentiment_index(nws), "new": 0}
        else:
            try:
                news_out = news.update(sym, cfg)
            except Exception as e:  # news must never break the price run
                print(f"news failed for {sym}: {e}")
                news_out = {"items": [], "sentiment": 0.0, "new": 0}

        if len(px) == 0:
            print(f"{sym}: no price data yet; skipping forecast")
            continue
        # data check: a one-day move beyond +-40% is usually a split or rights issue missing from the
        # history; list it so it can be added to the stock's `splits` config
        import numpy as np
        jumps = np.log(px["close"].astype(float)).diff().abs()
        for j in jumps[jumps > 0.4].index:
            print(f"DATA CHECK {sym}: {px['date'][j - 1]} {px['close'][j - 1]} -> {px['date'][j]} {px['close'][j]} "
                  "(split/rights not in config?)")
        last = px.iloc[-1]
        s0 = float(last["close"])
        start = datetime.strptime(last["date"], "%Y-%m-%d").date()

        mcfg, f = cfg["model"], dict(cfg["fundamentals"])
        group = cfg.get("sector_group", "Banks")
        coe_basis = "prior"
        if f["cost_of_equity"] == "sector":
            # relative valuation: the sector's market-implied required return + this stock's risk premium
            base = sector_coe.get(group, {}).get("median")
            f["cost_of_equity"] = round(max(f["long_run_growth"] + 0.02, (base if base else f["coe_fallback"]) + f.get("coe_premium", 0)), 4)
            coe_basis = (f"sector-relative: {group} median implied {base:.1%} + premium {f.get('coe_premium', 0):+.1%}"
                         if base else f"fallback {f['coe_fallback']:.1%} (sector median unavailable)")
            cfg = {**cfg, "fundamentals": f}
        pb_fit = None
        if f["cost_of_equity"] == "sector_pb_roe":
            fit = pb_fits.get(group)
            f["cost_of_equity"] = f["coe_fallback"]      # used only to scale the scenario sliders
            coe_basis = (f"{group} P/B-vs-ROE fit: log P/B = {fit['a']} + {fit['b']} x ROE (R2 {fit['r2']}, n {fit['n']})"
                         if fit else "sector fit unavailable")
            if fit and sym in fit["excluded"]:
                cfg = {**cfg, "valuation_confidence": "low",
                       "valuation_note": cfg.get("valuation_note") or
                       f"Priced far from what peers with the same ROE trade at (left out of the sector fit as an outlier); "
                       f"usually thin trading or a special situation, so no value call."}
            elif fit and f["roe"] > 0 and cfg.get("valuation_confidence") != "low":
                import math
                pb_fit = round(math.exp(fit["a"] + fit["b"] * f["roe"]), 4)
            cfg = {**cfg, "fundamentals": f}
        roe_inc = f.get("roe_incremental")
        vol = model.estimate_vol(px, mcfg["vol_prior_annual"])
        bs = band_cal.get(group, {}).get("scale", 1.0)
        if bs != 1.0:
            # backtest calibration: widen/narrow so past 26-week 80% bands for this sector held ~80% of outcomes
            vol = {**vol, "sigma": round(vol["sigma"] * bs, 4), "band_scale": bs,
                   "method": vol["method"] + f" x {bs:.2f} sector band calibration (backtest)"}
        divs = history.adjust_dividends(
            model.merge_dividends(cfg.get("dividend_history", []), history.load_dividends(sym)), cfg.get("splits"))
        study = model.event_study(px, divs, mcfg["dividend_runup_share"])
        rstudy = model.results_study(px, mcfg["results_week_vol_multiplier"])
        regimes = history.regime_stats(px)
        schedule = model.build_schedule(cfg, start)
        roe, coe = f["roe"], f["cost_of_equity"]
        pb = model.fair_pb(roe, coe, f["long_run_growth"], roe_inc)
        reference_fv = round(pb * f["nav_per_share"], 2)
        # Neutral mode: when ROE is below long-run growth the formula says the company is worth a fraction of
        # book, which the market clearly doesn't believe (it is pricing a turnaround). Anchor fair P/B to
        # today's P/B instead, so the forecast shows volatility and events without a spurious valuation call.
        # Also used when the research marks the valuation as unreliable (valuation_confidence: low), e.g. a
        # company whose earnings are about to change step-wise as large projects come on line.
        low_conf = cfg.get("valuation_confidence") == "low"
        neutral = roe <= f["long_run_growth"] or low_conf
        neutral_reason = (cfg.get("valuation_note") or "valuation marked unreliable in the research") if low_conf \
            else (f"ROE {roe:.1%} is at or below long-run growth, so a book-value fair value isn't meaningful; anchored to today's P/B" if neutral else None)
        if pb_fit is not None:                       # peer-relative P/B: valued, not neutral
            neutral, neutral_reason = False, None
        pb_override = round(s0 / f["nav_per_share"], 4) if neutral else pb_fit
        sv = sotp_res["values"].get(name)
        if sv and sv.get("used"):
            # holding company: fair value from the sum of its parts at the stock's own normal discount (sotp.py)
            pb_override = round(sv["fair_value"] / f["nav_per_share"], 4)
            neutral, neutral_reason = False, None
            coe_basis = (f"sum of the parts: look-through value Rs {sv['navps']:,.2f} a share "
                         f"({sv['listed_share']:.0%} from listed subsidiaries at market prices, rest at book) "
                         f"less its normal {sv['normal_discount']:.0%} holding-company discount")
        if pb_override is not None:
            pb = pb_override
        base = model.simulate(s0, f["nav_per_share"], roe, coe, f["long_run_growth"], vol["sigma"],
                              mcfg["mean_reversion_half_life_months"], schedule, study["runup_share"],
                              sentiment=news_out["sentiment"],
                              sent_drift=cfg["sensitivities"]["sentiment"]["drift_1m"],
                              vol_mult=rstudy["vol_multiplier"], results_runup=rstudy["runup"],
                              xd_drop_ratio=study.get("xd_drop_ratio", 1.0), pb_override=pb_override, roe_inc=roe_inc)

        echeck = earnings_check(sym.split(".")[0], eh)
        is_sotp = bool(sv and sv.get("used"))
        if echeck and echeck.get("ratio") and not neutral and f["roe"] > 0 and not is_sotp:
            # what the fair value would be on the 3-year average profit instead of the last 12 months
            nroe = roe / echeck["ratio"]
            if pb_fit is not None:
                fit = pb_fits[group]
                import math
                npb = math.exp(fit["a"] + fit["b"] * nroe)
            else:
                npb = model.fair_pb(nroe, coe, f["long_run_growth"], roe_inc)
            echeck["fair_value_avg_profit"] = round(npb * f["nav_per_share"], 2)
        payload = {
            "generated": now.strftime("%Y-%m-%d %H:%M") + " (Colombo)",
            "symbol": sym, "name": cfg["name"], "sector": cfg["sector"], "sector_group": group, "as_of": cfg["as_of"],
            "price": {"last": s0, "date": last["date"]},
            "history": px.tail(520)[["date", "close"]].to_dict("records"),
            "history_weekly": weekly(px),
            "regimes": regimes, "market_regimes": mkt_regimes,
            "fundamentals": f,
            "valuation": {
                "pe": (round(s0 / f.get("eps_normalised", f["eps_ttm"]), 2) if f.get("eps_normalised", f["eps_ttm"]) else None),
                "pe_basis": "normalised EPS (one-offs removed)" if "eps_normalised" in f else "reported TTM EPS", "pb": round(s0 / f["nav_per_share"], 2),
                "fair_pb": round(pb, 3), "fair_value": round(pb * f["nav_per_share"], 2),
                "implied_coe": (round(model.implied_coe(roe, f["long_run_growth"], s0 / f["nav_per_share"], roe_inc), 4)
                                if roe > f["long_run_growth"] and pb_fit is None and not is_sotp else None),
                "mode": "sotp" if is_sotp else ("neutral" if neutral else ("pb_roe_fit" if pb_fit is not None else "justified_pb")),
                "sotp": sv,
                "pb_override": pb_override, "neutral_reason": neutral_reason,
                "reference_fair_value": (reference_fv if low_conf and (roe_inc or roe > f["long_run_growth"]) and roe > 0
                                         and cfg["fundamentals"].get("coe_fallback") is None or (low_conf and coe_basis.startswith("sector-relative")) else None),
                "coe_basis": coe_basis, "earnings_check": echeck,
                "dividend_yield": round(latest_dps(cfg) / s0, 4),
            },
            "model": {"sigma": vol["sigma"], "vol_method": vol["method"],
                      "half_life_months": mcfg["mean_reversion_half_life_months"],
                      "runup_share": study["runup_share"], "event_study": study,
                      "xd_drop_ratio": study.get("xd_drop_ratio", 1.0),
                      "results_week_vol_multiplier": rstudy["vol_multiplier"],
                      "results_runup": rstudy["runup"], "results_study": rstudy},
            "sensitivities": cfg["sensitivities"],
            "schedule": schedule,
            "events": cfg.get("events", []),
            "bank_metrics": cfg.get("bank_metrics"), "sector_metrics": cfg.get("sector_metrics"),
            "sector_coe": sector_coe.get(group), "sector_pb_fit": pb_fits.get(group),
            "peer_metrics": cfg.get("peer_metrics"),
            "sources": cfg.get("sources"),
            "dossier": cfg.get("dossier", []), "debt_verdict": cfg.get("debt_verdict"),
            "news": news_out["items"][:40], "sentiment": news_out["sentiment"], "news_calibration": calib,
            "news_weekly": news_weekly(news_out["items"]),
            "fund_hist": fh_all.get(name), "earnings_hist": eh.get(name),
            "dividends": [{"xd": d["xd"], "cash": round(float(d.get("cash") or 0), 4)} for d in divs if d.get("xd")],
            "macro": macro,
            "baseline": base,
            "checks": dq.get(name),
            "data_status": status.get(sym, {"rows": int(len(px)), "first": px["date"].iloc[0], "last": last["date"]}),
        }
        (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, default=str))
        index.append({
            "name": name, "symbol": sym, "label": cfg["name"], "sector": cfg["sector"], "sector_group": group,
            "last": s0, "date": last["date"], "neutral_reason": neutral_reason,
            "pe": payload["valuation"]["pe"], "pb": payload["valuation"]["pb"], "roe": roe,
            "dividend_yield": payload["valuation"]["dividend_yield"],
            "fair_value": round(pb * f["nav_per_share"], 2), "mode": payload["valuation"]["mode"],
            "median_6m": round(base[-1]["p50"], 2), "p10_6m": round(base[-1]["p10"], 2), "p90_6m": round(base[-1]["p90"], 2),
            "sigma": vol["sigma"], "sentiment": news_out["sentiment"], "peer": cfg.get("peer_metrics") or {},
            "eflag": echeck.get("flag") if echeck else None, "etext": echeck.get("text") if echeck else None,
            "fv_avg_profit": echeck.get("fair_value_avg_profit") if echeck else None,
            "dq": {"worst": dq[name]["worst"], **dq[name]["n"]} if name in dq else None,
        })
        track_rows.append({"symbol": sym, "group": group, "price_date": last["date"], "s0": s0, "base": base,
                           "fair_value": round(pb * f["nav_per_share"], 2), "mode": payload["valuation"]["mode"]})
        print(f"{sym}: wrote forecast; median in 26w = {base[-1]['p50']:.2f}")

    if not offline:
        print(f"track record: logged {track.log(track_rows)} forecasts")
    tr = track.score(lambda s: history.drop_bad_prints(history.apply_splits(prices.load(s), stocks.get(s.split('.')[0], {}).get("splits"))),
                     max((r["price_date"] for r in track_rows), default=now.strftime("%Y-%m-%d")))
    track.write(tr, OUT)
    (OUT / "index.json").write_text(json.dumps({
        "generated": now.strftime("%Y-%m-%d %H:%M"), "stocks": index, "news_calibration": calib,
        "repo": site.get("github_repo"), "workflow": site.get("workflow_file")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    run(ap.parse_args().offline)
