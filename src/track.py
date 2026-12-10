"""Live track record: log every run's forecast, score each one once its horizon has passed.

Each run appends, per stock and horizon (4, 13, 26 weeks), the starting price, the forecast percentiles and the
fair value to data/forecasts/YYYY-MM.csv (one row per stock/horizon/price date). Scoring looks up the first close
on or after the target date and records whether it landed inside the 50% and 80% bands. A well-calibrated model
has ~50% and ~80% of outcomes inside those bands; far fewer means the bands are too narrow (overconfident).
For stocks with a value call, it also checks whether the direction of the fair-value gap was right.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "forecasts"
HORIZONS = (4, 13, 26)
COLS = ["run_date", "symbol", "group", "s0", "horizon_w", "target_date", "p10", "p25", "p50", "p75", "p90",
        "fair_value", "mode"]


def log(rows: list[dict]) -> int:
    """rows: one dict per stock with symbol, group, price_date, s0, base (weekly percentiles), fair_value, mode."""
    out = []
    for r in rows:
        bands = {b["week"]: b for b in r["base"]}
        for h in HORIZONS:
            b = bands.get(h)
            if not b:
                continue
            t = (date.fromisoformat(r["price_date"]) + timedelta(days=7 * h)).isoformat()
            out.append({"run_date": r["price_date"], "symbol": r["symbol"], "group": r["group"], "s0": r["s0"],
                        "horizon_w": h, "target_date": t, **{k: round(b[k], 4) for k in ("p10", "p25", "p50", "p75", "p90")},
                        "fair_value": r["fair_value"], "mode": r["mode"]})
    if not out:
        return 0
    DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(out, columns=COLS)
    f = DIR / f"{new['run_date'].max()[:7]}.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=COLS)
    allr = pd.concat([old, new]).drop_duplicates(["run_date", "symbol", "horizon_w"], keep="last")
    allr.to_csv(f, index=False)
    return len(new)


def _load_all() -> pd.DataFrame:
    files = sorted(DIR.glob("*.csv")) if DIR.exists() else []
    return pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame(columns=COLS)


def score(price_loader, today: str) -> dict:
    """price_loader(symbol) -> DataFrame[date, close] (split-adjusted). Returns the track-record summary."""
    df = _load_all()
    df = df[df["target_date"] <= today] if len(df) else df
    scored = []
    cache: dict = {}
    for r in df.itertuples(index=False):
        px = cache.get(r.symbol)
        if px is None:
            px = cache[r.symbol] = price_loader(r.symbol)
        after = px[px["date"] >= r.target_date]
        if after.empty:
            continue
        a = float(after.iloc[0]["close"])
        gap = r.fair_value / r.s0 - 1
        called = r.mode != "neutral" and abs(gap) >= 0.10
        scored.append({"symbol": r.symbol, "group": r.group, "h": int(r.horizon_w), "run_date": r.run_date,
                       "actual": a, "in80": r.p10 <= a <= r.p90, "in50": r.p25 <= a <= r.p75,
                       "ret": a / r.s0 - 1, "med_err": a / r.p50 - 1,
                       "call": (1 if gap > 0 else -1) if called else 0})
    res = {"as_of": today, "logged": int(len(_load_all())), "matured": len(scored), "first_due": None, "by_horizon": [], "by_group": []}
    pending = _load_all()
    if len(pending):
        nxt = pending[pending["target_date"] > today]["target_date"]
        res["first_due"] = nxt.min() if len(nxt) else None
    if not scored:
        return res
    s = pd.DataFrame(scored)

    def summ(g: pd.DataFrame) -> dict:
        calls = g[g["call"] != 0]
        hit = ((calls["ret"] > 0) == (calls["call"] > 0)).mean() if len(calls) else None
        return {"n": int(len(g)), "in80": round(float(g["in80"].mean()), 3), "in50": round(float(g["in50"].mean()), 3),
                "median_abs_err": round(float(g["med_err"].abs().median()), 4),
                "calls": int(len(calls)), "call_hit_rate": round(float(hit), 3) if hit is not None else None,
                "cheap_minus_dear": (round(float(calls[calls["call"] > 0]["ret"].mean() - calls[calls["call"] < 0]["ret"].mean()), 4)
                                     if (calls["call"] > 0).any() and (calls["call"] < 0).any() else None)}
    res["by_horizon"] = [{"horizon_w": int(h), **summ(g)} for h, g in s.groupby("h")]
    res["by_group"] = [{"group": k, **summ(g)} for k, g in s[s["h"] == s["h"].max()].groupby("group")]
    return res


def write(summary: dict, out_dir: Path) -> None:
    (out_dir / "track_record.json").write_text(json.dumps(summary, indent=1, default=str))
