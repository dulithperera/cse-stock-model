import json

import numpy as np
import pandas as pd

from src import calibrate


def test_calibration_finds_the_type_that_moves_prices(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", periods=900)
    (tmp_path / "data" / "prices").mkdir(parents=True)
    (tmp_path / "data" / "news").mkdir(parents=True)
    stocks = {}
    for k in range(4):
        sym = f"B{k}.N0000"
        r = rng.normal(0, 0.012, len(dates))
        items = []
        for j, i in enumerate(range(300 + 3 * k, 880, 12)):  # results news: big, bank-specific moves
            r[i] += 0.06 * (1 if j % 2 else -1)
            items.append({"date": str(dates[i].date()), "title": f"Bank{k} quarter results number {j}",
                          "source": "x", "url": ""})
        for j, i in enumerate(range(306 + 3 * k, 880, 12)):  # CSR news: nothing happens
            items.append({"date": str(dates[i].date()), "title": f"Bank{k} donates to school number {j}",
                          "source": "x", "url": ""})
        px = 100 * np.exp(np.cumsum(r))
        pd.DataFrame({"date": dates, "close": px}).to_csv(tmp_path / "data" / "prices" / f"{sym}.csv", index=False)
        (tmp_path / "data" / "news" / f"{sym}.json").write_text(json.dumps(items))
        stocks[sym] = {"symbol": sym, "news": {"must_mention": [f"Bank{k}"]}, "dividend_history": []}
    monkeypatch.setattr(calibrate, "ROOT", tmp_path)
    monkeypatch.setattr(calibrate, "OUT", tmp_path / "data" / "calibration.json")
    out = calibrate.run(stocks, log=lambda *_: None)
    t = out["types"]
    assert t["results"]["significant"] and t["results"]["excess_move"] > 0
    assert t["results"]["weight"] > t["csr"]["weight"]
