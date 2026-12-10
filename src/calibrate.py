"""Calibrate the news-type weights from how CSE bank prices actually reacted.

Event study, pooled across all covered banks:
  1. Abnormal return each day = stock return − equal-weight return of the OTHER banks that day
     (a sector benchmark: it strips out market and rate moves that hit all banks at once).
  2. Each headline is an event. Day 0 = first trading day on/after its date. Reaction = sum of
     abnormal returns over days -1..+4 (6 trading days; a filing often comes out the evening before the headline).
  3. Scale each reaction by that stock's normal 5-day abnormal move (median absolute value over all
     windows), so a 3% move in a quiet stock counts like a 6% move in one twice as volatile.
  4. Impact of a type = mean scaled |reaction| − mean scaled |reaction| on ordinary days.
     Directional check = for headlines with a tone, share of reactions in the tone's direction.
  5. Clean-up: one event per stock, day and type; low-weight types are dropped when a results,
     rating or legal headline for the same stock falls within the window (it would take the credit);
     windows that contain an XD date are dropped (the dividend drop is not news).
  6. Weight: a type moves off its prior only if its excess move is clear (|t| >= 2, n >= 15).
     Clear positive impacts are rescaled so the strongest = 1.5; clearly-no-reaction types -> 0.
     Then blended with the prior: w = (n·measured + K·prior) / (n + K), K = 15.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import news

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "calibration.json"
WINDOW = 6                # trading days -1..+4: headlines are often dated the day after a filing
K = 15
MIN_N = 15
STRONG = {"results", "rating", "legal"}


def _primary(tags: list[str]) -> str:
    known = [t for t in tags if t in news.TAGS]
    return max(known, key=lambda t: news.TAGS[t][1]) if known else "general"


def run(stocks: dict, log=print) -> dict:
    closes = {}
    for cfg in stocks.values():
        f = ROOT / "data" / "prices" / f"{cfg['symbol']}.csv"
        if f.exists():
            from . import history
            raw = history.drop_bad_prints(history.apply_splits(pd.read_csv(f), cfg.get("splits")))
            px = raw.assign(date=pd.to_datetime(raw["date"])).drop_duplicates("date", keep="last").set_index("date")["close"]
            closes[cfg["symbol"]] = px.astype(float)
    if len(closes) < 3:
        return {}
    P = pd.DataFrame(closes).sort_index()
    R = np.log(P).diff()
    R = R.where(R.abs() < 0.35)                        # drop bad ticks / unadjusted corporate actions
    n_avail = R.notna().sum(axis=1)
    tot = R.sum(axis=1)
    AR = {}
    for s in R.columns:
        others = (tot - R[s].fillna(0)) / (n_avail - R[s].notna().astype(int))
        AR[s] = (R[s] - others).where(n_avail - R[s].notna().astype(int) >= 2)
    AR = pd.DataFrame(AR)
    CAR = AR.rolling(WINDOW, min_periods=WINDOW - 1).sum().shift(-(WINDOW - 1))   # CAR[t] = days t..t+4
    # "normal" 5-day move for each stock at each date: median |CAR| over the previous year (past data only),
    # so 2022 crisis volatility doesn't make 2025 reactions look small
    SCALE = CAR.abs().rolling(250, min_periods=120).median().shift(WINDOW)
    RATIO = CAR.abs() / SCALE

    dates = CAR.index
    events = []
    for cfg in stocks.values():
        s = cfg["symbol"]
        if s not in CAR or not (ROOT / "data" / "news" / f"{s}.json").exists():
            continue
        items = news.process(json.loads((ROOT / "data" / "news" / f"{s}.json").read_text()),
                             cfg.get("news", {}).get("must_mention", []))
        xd_list = [d["xd"] for d in cfg.get("dividend_history", [])]
        act = ROOT / "data" / "actions" / f"{s}_dividends.csv"
        if act.exists():
            xd_list += pd.read_csv(act).iloc[:, 0].astype(str).tolist()      # Yahoo ex-dates (incl. interims)
        xds = pd.DatetimeIndex(pd.to_datetime(xd_list, errors="coerce")).dropna()
        rows = {}
        for it in items:
            tg = _primary(it["tags"])
            if tg == "market_move":
                continue
            i = dates.searchsorted(pd.Timestamp(it["date"])) - 1      # window starts the day before
            if i >= len(dates) - WINDOW or i < 1:
                continue
            key = (i, tg)
            r = rows.setdefault(key, {"i": i, "tag": tg, "tones": []})
            r["tones"].append(it["tone"])
        strong_days = {k[0] for k in rows if k[1] in STRONG}
        for (i, tg), r in rows.items():
            car, sc = CAR[s].iloc[i], SCALE[s].iloc[i]
            if not (np.isfinite(car) and np.isfinite(sc)) or sc == 0:
                continue
            d0, d4 = dates[i], dates[min(i + WINDOW - 1, len(dates) - 1)]
            if ((xds >= d0) & (xds <= d4)).any():
                continue
            if tg not in STRONG and any(i - 2 <= j <= i + WINDOW - 1 for j in strong_days):
                continue
            tone = float(np.mean(r["tones"]))
            events.append({"sym": s, "date": str(d0.date()), "tag": tg, "tone": tone,
                           "ratio": abs(car) / sc, "signed": np.sign(tone) * car / sc})

    ev = pd.DataFrame(events)
    # ordinary-window benchmark over the same period as the events, all covered stocks
    first = pd.Timestamp(ev["date"].min()) if len(ev) else dates[0]
    base_ratio = float(RATIO[[c for c in RATIO.columns]].loc[first:].stack().replace([np.inf], np.nan).dropna().mean())
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "window_days": WINDOW, "shrink_k": K,
           "baseline_ratio": round(base_ratio, 3), "events": int(len(ev)),
           "first_event": ev["date"].min() if len(ev) else None, "types": {}}
    if ev.empty:
        OUT.write_text(json.dumps(out, indent=1))
        return out
    impacts = {}
    for tg, g in ev.groupby("tag"):
        imp = g["ratio"].mean() - base_ratio
        se = g["ratio"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else None
        toned = g[g["tone"] != 0]
        impacts[tg] = {"n": int(len(g)), "excess_move": round(float(imp), 3),
                       "se": round(float(se), 3) if se is not None and np.isfinite(se) else None,
                       "n_toned": int(len(toned)),
                       "hit_rate": round(float((toned["signed"] > 0).mean()), 3) if len(toned) else None,
                       "prior": news.TAGS.get(tg, (None, 0.5))[1]}
    # Only a clear result (|excess| at least 2 standard errors, and enough events) moves a weight
    # off the prior; otherwise the data can't tell the types apart yet and the prior stands.
    for v in impacts.values():
        v["t"] = round(v["excess_move"] / v["se"], 2) if v["se"] else None
        v["significant"] = bool(v["t"] is not None and abs(v["t"]) >= 2 and v["n"] >= MIN_N)
    pos = [v["excess_move"] for v in impacts.values() if v["significant"] and v["excess_move"] > 0]
    ref = max(pos) if pos else None
    for tg, v in impacts.items():
        if not v["significant"] or (v["excess_move"] > 0 and ref is None):
            v["measured"], v["weight"] = None, v["prior"]
            continue
        measured = 1.5 * v["excess_move"] / ref if v["excess_move"] > 0 else 0.0
        v["measured"] = round(min(measured, 2.0), 2)
        v["weight"] = round((v["n"] * v["measured"] + K * v["prior"]) / (v["n"] + K), 2)
    out["types"] = dict(sorted(impacts.items(), key=lambda kv: -kv[1]["weight"]))
    OUT.write_text(json.dumps(out, indent=1))
    log(f"calibration: {len(ev)} events from {out['first_event']}; "
        + ", ".join(f"{k} {v['weight']} (n={v['n']})" for k, v in out["types"].items()))
    return out


def load_weights() -> dict:
    if not OUT.exists():
        return {}
    return {k: v["weight"] for k, v in json.loads(OUT.read_text()).get("types", {}).items()}
