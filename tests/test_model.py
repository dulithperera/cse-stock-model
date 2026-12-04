"""Offline checks: python -m pytest tests  (uses synthetic prices, no network)."""
import math
import numpy as np
import pandas as pd
from src import model

def synthetic(n=600, s0=150.0, sigma=0.28, seed=1):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, sigma / math.sqrt(252), n)
    dates = pd.bdate_range("2024-08-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "close": s0 * np.exp(np.cumsum(r))})

def test_fair_pb():
    assert abs(model.fair_pb(0.173, 0.17, 0.075) - 1.0316) < 1e-3

def test_vol_recovers_sigma():
    v = model.estimate_vol(synthetic(sigma=0.30), 0.28)
    assert 0.24 < v["sigma"] < 0.36

def test_vol_prior_when_short():
    assert model.estimate_vol(synthetic(n=50), 0.28)["sigma"] == 0.28

def test_xd_drop_in_median():
    sched = [{"week": 10, "type": "xd", "dps_cash": 10.0, "dps_scrip": 0.0}]
    out = model.simulate(200, 200, 0.15, 0.15, 0.07, 1e-6, 18, sched, 0.0, n=200)
    m = {o["week"]: o["p50"] for o in out}
    assert m[10] < m[9] - 8        # price falls by about the dividend on XD week

def test_runup_then_fade():
    sched = [{"week": 3, "type": "results"}, {"week": 8, "type": "xd", "dps_cash": 10.0}]
    with_ru = model.simulate(200, 200, 0.15, 0.15, 0.07, 1e-6, 18, sched, 1.0, n=200)
    no_ru = model.simulate(200, 200, 0.15, 0.15, 0.07, 1e-6, 18, sched, 0.0, n=200)
    assert with_ru[6]["p50"] > no_ru[6]["p50"] + 5     # premium before XD
    assert abs(with_ru[12]["p50"] - no_ru[12]["p50"]) < 0.5  # gone after XD

def test_event_study_detects_runup():
    df = synthetic(sigma=0.0001)
    xd_i = 400
    px = df["close"].to_numpy().copy()
    px[xd_i - 25:xd_i] *= np.linspace(1, 1.03, 25)   # 3% run-up before XD
    px[xd_i:] *= 1.03 * (1 - 0.06)                   # 6% dividend drop
    df["close"] = px
    divs = [{"xd": df["date"][xd_i], "cash": 0.06 * px[xd_i - 1]}, {"xd": df["date"][xd_i], "cash": 0.06 * px[xd_i - 1]}]
    s = model.event_study(df, divs, 0.5)
    assert s["events_used"] == 2 and 0.3 < s["runup_share"] < 0.7
