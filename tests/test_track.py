import pandas as pd

from src import track


def test_log_and_score(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "DIR", tmp_path)
    base = [{"week": w, "p10": 90, "p25": 95, "p50": 100, "p75": 105, "p90": 110} for w in range(1, 27)]
    n = track.log([{"symbol": "X.N0000", "group": "G", "price_date": "2026-01-02", "s0": 100.0, "base": base,
                    "fair_value": 130.0, "mode": "justified_pb"}])
    assert n == 3
    px = pd.DataFrame({"date": ["2026-01-30", "2026-04-03", "2026-07-03"], "close": [103.0, 112.0, 120.0]})
    r = track.score(lambda s: px, "2026-07-10")
    h = {x["horizon_w"]: x for x in r["by_horizon"]}
    assert r["matured"] == 3
    assert h[4]["in50"] == 1.0 and h[13]["in80"] == 0.0     # 103 inside 50% band; 112 outside 80% band
    assert h[26]["call_hit_rate"] == 1.0                     # fair value 30% above, price rose
