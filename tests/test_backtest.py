import numpy as np
import pandas as pd

from src import backtest


def test_value_spread_detects_a_working_signal():
    rng = np.random.default_rng(1)
    rows = []
    for t in pd.date_range("2023-01-31", periods=24, freq="BME"):
        for i in range(12):
            gap = rng.normal(0, 0.3)
            rows.append({"t": t, "sym": f"S{i}", "group": "G", "gap": gap, "pb": 1, "roe": .1,
                         "r1": 0.01 + 0.02 * gap, "r3": 0.03 + 0.05 * gap, "r6": 0.05 + 0.1 * gap + rng.normal(0, 0.01)})
    out = backtest.summarise_value(pd.DataFrame(rows), "2023-01", "2024-12")
    assert out["overall"]["6m"]["spread"] > 0.03 and out["overall"]["6m"]["spread_positive_share"] > 0.9


def test_band_scale_widens_narrow_bands():
    s = backtest.band_scales({"by_group": [{"group": "A", "n": 500, "in80": 0.70}, {"group": "B", "n": 500, "in80": 0.90}]})
    assert s["A"]["scale"] > 1 > s["B"]["scale"]
