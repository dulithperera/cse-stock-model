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

from . import calibrate, history, macro as macro_mod, model, news, prices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def latest_dps(cfg: dict) -> float:
    """Most recent full-year cash dividend per share (from the dividend history in the config)."""
    h = sorted(cfg.get("dividend_history", []), key=lambda d: d["xd"])
    if not h:
        return 0.0
    # ignore stale dividends (no payment in the last ~2 years)
    return float(h[-1]["cash"]) if h[-1]["xd"] >= "2025-01-01" else 0.0


def weekly(px: pd.DataFrame) -> list[dict]:
    """Friday-ending weekly closes for the full stored history (for the long-history chart)."""
    s = px.assign(date=pd.to_datetime(px["date"])).set_index("date")["close"].astype(float)
    w = s.resample("W-FRI").last().dropna()
    return [{"date": str(d.date()), "close": round(float(v), 2)} for d, v in w.items()]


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
    calib = calibrate.run(stocks)           # news-type weights from past price reactions
    news.CALIBRATED = calibrate.load_weights()

    index = []
    for name, cfg in stocks.items():
        sym = cfg["symbol"]
        px = prices.load(sym)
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
        last = px.iloc[-1]
        s0 = float(last["close"])
        start = datetime.strptime(last["date"], "%Y-%m-%d").date()

        mcfg, f = cfg["model"], cfg["fundamentals"]
        vol = model.estimate_vol(px, mcfg["vol_prior_annual"])
        divs = model.merge_dividends(cfg.get("dividend_history", []), history.load_dividends(sym))
        study = model.event_study(px, divs, mcfg["dividend_runup_share"])
        rstudy = model.results_study(px, mcfg["results_week_vol_multiplier"])
        regimes = history.regime_stats(px)
        mkt_file = ROOT / "data" / "market.csv"
        mkt = pd.read_csv(mkt_file).rename(columns={"aspi": "close"}) if mkt_file.exists() else pd.DataFrame()
        mkt_regimes = history.regime_stats(mkt) if len(mkt) else []
        schedule = model.build_schedule(cfg, start)
        roe, coe = f["roe"], f["cost_of_equity"]
        pb = model.fair_pb(roe, coe, f["long_run_growth"])
        # Neutral mode: when ROE is below long-run growth the formula says the bank is worth a fraction of
        # book, which the market clearly doesn't believe (it is pricing a turnaround). Anchor fair P/B to
        # today's P/B instead, so the forecast shows volatility and events without a spurious valuation call.
        neutral = roe <= f["long_run_growth"]
        pb_override = round(s0 / f["nav_per_share"], 4) if neutral else None
        if neutral:
            pb = pb_override
        base = model.simulate(s0, f["nav_per_share"], roe, coe, f["long_run_growth"], vol["sigma"],
                              mcfg["mean_reversion_half_life_months"], schedule, study["runup_share"],
                              sentiment=news_out["sentiment"],
                              sent_drift=cfg["sensitivities"]["sentiment"]["drift_1m"],
                              vol_mult=rstudy["vol_multiplier"], results_runup=rstudy["runup"],
                              xd_drop_ratio=study.get("xd_drop_ratio", 1.0), pb_override=pb_override)

        payload = {
            "generated": now.strftime("%Y-%m-%d %H:%M") + " (Colombo)",
            "symbol": sym, "name": cfg["name"], "sector": cfg["sector"], "as_of": cfg["as_of"],
            "price": {"last": s0, "date": last["date"]},
            "history": px.tail(520)[["date", "close"]].to_dict("records"),
            "history_weekly": weekly(px),
            "regimes": regimes, "market_regimes": mkt_regimes,
            "fundamentals": f,
            "valuation": {
                "pe": round(s0 / f["eps_ttm"], 2), "pb": round(s0 / f["nav_per_share"], 2),
                "fair_pb": round(pb, 3), "fair_value": round(pb * f["nav_per_share"], 2),
                "implied_coe": (round(f["long_run_growth"] + (roe - f["long_run_growth"]) / (s0 / f["nav_per_share"]), 4)
                                if not neutral else None),
                "mode": "neutral" if neutral else "justified_pb",
                "pb_override": pb_override,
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
            "bank_metrics": cfg.get("bank_metrics"),
            "peer_metrics": cfg.get("peer_metrics"),
            "sources": cfg.get("sources"),
            "dossier": cfg.get("dossier", []), "debt_verdict": cfg.get("debt_verdict"),
            "news": news_out["items"][:40], "sentiment": news_out["sentiment"], "news_calibration": calib,
            "macro": macro,
            "baseline": base,
            "data_status": status.get(sym, {"rows": int(len(px)), "first": px["date"].iloc[0], "last": last["date"]}),
        }
        (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, default=str))
        index.append({
            "name": name, "symbol": sym, "label": cfg["name"], "sector": cfg["sector"], "last": s0, "date": last["date"],
            "pe": payload["valuation"]["pe"], "pb": payload["valuation"]["pb"], "roe": roe,
            "dividend_yield": payload["valuation"]["dividend_yield"],
            "fair_value": round(pb * f["nav_per_share"], 2), "mode": payload["valuation"]["mode"],
            "median_6m": round(base[-1]["p50"], 2), "p10_6m": round(base[-1]["p10"], 2), "p90_6m": round(base[-1]["p90"], 2),
            "sigma": vol["sigma"], "sentiment": news_out["sentiment"], "peer": cfg.get("peer_metrics") or {},
        })
        print(f"{sym}: wrote forecast; median in 26w = {base[-1]['p50']:.2f}")

    (OUT / "index.json").write_text(json.dumps({
        "generated": now.strftime("%Y-%m-%d %H:%M"), "stocks": index, "news_calibration": calib,
        "repo": site.get("github_repo"), "workflow": site.get("workflow_file")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    run(ap.parse_args().offline)
