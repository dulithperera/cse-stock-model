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
    assert abs(model.fair_pb(0.094, 0.18, 0.07) - 0.094 / 0.18) < 1e-9   # ROE < COE: no-growth form
    assert abs(model.fair_pb(0.17, 0.17, 0.075) - 1.0) < 1e-9           # continuous at ROE = COE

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


def test_results_study_finds_runup():
    df = synthetic(n=1300, sigma=0.0001)
    df["volume"] = 1000.0
    px = df["close"].to_numpy().copy()
    days = []
    dates = list(df["date"])
    for i, d in enumerate(dates):              # one spike per reporting window
        m, day = int(d[5:7]), int(d[8:10])
        key = d[:7]
        if i > 15 and m in (5, 8, 11) and 10 <= day <= 14 and key not in {x[:7] for x in days}:
            days.append(d)
            df.loc[i, "volume"] = 50000.0
            px[i - 10:i] *= np.linspace(1, 1.02, 10)   # 2% run-up into results
            px[i:] *= 1.02
    df["close"] = px
    s = model.results_study(df, 1.6)
    assert s["events_used"] >= 4
    assert 0.012 < s["runup"] < 0.028


def test_results_bump_shape():
    sched = [{"week": 6, "type": "results"}]
    b = [model.results_bump(k, sched, 0.02) for k in range(1, 12)]
    assert b[3] == 0.01 and b[4] == 0.02 and b[5] < 0.02 and b[10] < 0.005


def test_merge_dividends_prefers_config():
    cfg = [{"xd": "2026-04-02", "cash": 8.0, "scrip": 2.5}]
    yh = [{"xd": "2026-04-01", "cash": 8.0, "scrip": 0}, {"xd": "2019-03-28", "cash": 6.5, "scrip": 0}]
    m = model.merge_dividends(cfg, yh)
    assert len(m) == 2 and m[1]["scrip"] == 2.5


def test_value_driver_form_and_implied_return_are_inverses():
    from src import model
    roe, coe, g, ri = 0.20, 0.11, 0.04, 0.16
    pb = model.fair_pb(roe, coe, g, ri)
    assert abs(pb - roe * (1 - g / ri) / (coe - g)) < 1e-12
    assert abs(model.implied_coe(roe, g, pb, ri) - coe) < 1e-9
    # with ROE_inc = ROE it reduces to the bank formula
    assert abs(model.fair_pb(0.2, 0.15, 0.05, 0.2) - model.fair_pb(0.2, 0.15, 0.05)) < 1e-12


def test_split_adjustment():
    import pandas as pd
    from src import history
    px = pd.DataFrame({"date": ["2025-12-30", "2025-12-31"], "close": [46.8, 9.36]})
    adj = history.apply_splits(px, [{"date": "2025-12-31", "ratio": 5}])
    assert abs(adj.close.iloc[0] - 9.36) < 1e-9 and adj.close.iloc[1] == 9.36
    d = history.adjust_dividends([{"xd": "2025-08-19", "cash": 0.15, "scrip": 0.0}], [{"date": "2025-12-31", "ratio": 5}])
    assert abs(d[0]["cash"] - 0.03) < 1e-12


def test_drop_bad_prints_removes_snapback_only():
    import pandas as pd
    from src import history
    px = pd.DataFrame({"date": ["d1", "d2", "d3", "d4", "d5"], "close": [2272.0, 842.0, 2460.0, 2470.0, 494.0]})
    out = history.drop_bad_prints(px)
    assert list(out["close"]) == [2272.0, 2460.0, 2470.0, 494.0]   # bad print gone, final real drop kept
