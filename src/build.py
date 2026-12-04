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

from . import model, news, prices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def run(offline: bool = False) -> None:
    site = load_yaml(ROOT / "config" / "site.yaml")
    macro = load_yaml(ROOT / "config" / "macro.yaml")
    stocks = {s: load_yaml(ROOT / "config" / "stocks" / f"{s}.yaml") for s in site["stocks"]}
    now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    OUT.mkdir(parents=True, exist_ok=True)

    symbols = [c["symbol"] for c in stocks.values()]
    status = {} if offline else prices.update(symbols)

    index = []
    for name, cfg in stocks.items():
        sym = cfg["symbol"]
        px = prices.load(sym)
        if offline:
            nws = json.loads((ROOT / "data" / "news" / f"{sym}.json").read_text()) \
                if (ROOT / "data" / "news" / f"{sym}.json").exists() else []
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
        study = model.event_study(px, cfg.get("dividend_history", []), mcfg["dividend_runup_share"])
        schedule = model.build_schedule(cfg, start)
        roe, coe = f["roe"], f["cost_of_equity"]
        pb = model.fair_pb(roe, coe, f["long_run_growth"])
        base = model.simulate(s0, f["nav_per_share"], roe, coe, f["long_run_growth"], vol["sigma"],
                              mcfg["mean_reversion_half_life_months"], schedule, study["runup_share"],
                              sentiment=news_out["sentiment"],
                              sent_drift=cfg["sensitivities"]["sentiment"]["drift_1m"],
                              vol_mult=mcfg["results_week_vol_multiplier"])

        payload = {
            "generated": now.strftime("%Y-%m-%d %H:%M") + " (Colombo)",
            "symbol": sym, "name": cfg["name"], "sector": cfg["sector"], "as_of": cfg["as_of"],
            "price": {"last": s0, "date": last["date"]},
            "history": px.tail(520)[["date", "close"]].to_dict("records"),
            "fundamentals": f,
            "valuation": {
                "pe": round(s0 / f["eps_ttm"], 2), "pb": round(s0 / f["nav_per_share"], 2),
                "fair_pb": round(pb, 3), "fair_value": round(pb * f["nav_per_share"], 2),
                "implied_coe": round(f["long_run_growth"] + (roe - f["long_run_growth"]) / (s0 / f["nav_per_share"]), 4),
            },
            "model": {"sigma": vol["sigma"], "vol_method": vol["method"],
                      "half_life_months": mcfg["mean_reversion_half_life_months"],
                      "runup_share": study["runup_share"], "event_study": study,
                      "results_week_vol_multiplier": mcfg["results_week_vol_multiplier"]},
            "sensitivities": cfg["sensitivities"],
            "schedule": schedule,
            "events": cfg.get("events", []),
            "bank_metrics": cfg.get("bank_metrics"),
            "dossier": cfg.get("dossier", []), "debt_verdict": cfg.get("debt_verdict"),
            "news": news_out["items"][:40], "sentiment": news_out["sentiment"],
            "macro": macro,
            "baseline": base,
            "data_status": status.get(sym, {"rows": int(len(px)), "first": px["date"].iloc[0], "last": last["date"]}),
        }
        (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, default=str))
        index.append({"name": name, "symbol": sym, "label": cfg["name"], "last": s0, "date": last["date"]})
        print(f"{sym}: wrote forecast; median in 26w = {base[-1]['p50']:.2f}")

    (OUT / "index.json").write_text(json.dumps({
        "generated": now.strftime("%Y-%m-%d %H:%M"), "stocks": index,
        "repo": site.get("github_repo"), "workflow": site.get("workflow_file")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    run(ap.parse_args().offline)
