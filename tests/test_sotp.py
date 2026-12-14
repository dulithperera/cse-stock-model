import pandas as pd

from src import sotp


def _px(vals, start="2022-01-03"):
    idx = pd.bdate_range(start, periods=len(vals))
    return pd.Series(vals, index=idx, dtype=float)


def _cfg():
    return {"parents": {"P": {"stakes": {"S": 0.5}}}, "shares_mn": {"P": 100, "S": 200}}


def test_look_through_arithmetic():
    # sub: 200m shares at Rs 10 = 2,000m; 50% stake = 1,000m market value, book 50% x 200 x 4 = 400m
    # parent book 100 x 20 = 2,000m -> rest = 1,600m; total 2,600m -> 26 a share
    fh = {"P": [["2021-09-30", None, 20.0, 1.0]], "S": [["2021-09-30", None, 4.0, 1.0]]}
    px = {"P": _px([19.5] * 300), "S": _px([10.0] * 300)}
    r = sotp.look_through("P", _cfg(), fh, px, None)
    assert abs(r["navps"] - 26.0) < 1e-9
    assert abs(r["discount"] - (1 - 19.5 / 26)) < 1e-9
    assert abs(r["listed_share"] - 1000 / 2600) < 1e-9
    assert r["parts"][0]["per_share"] == 10.0


def test_sub_not_yet_listed_stays_at_book():
    fh = {"P": [["2021-09-30", None, 20.0, 1.0]], "S": [["2021-09-30", None, 4.0, 1.0]]}
    px = {"P": _px([19.5] * 300), "S": _px([10.0] * 50, start="2023-01-02")}
    r = sotp.look_through("P", _cfg(), fh, px, pd.Timestamp("2022-06-30"))
    assert r["listed_share"] == 0 and abs(r["navps"] - 20.0) < 1e-9


def test_point_in_time_book_lag():
    rows = [["2022-03-31", None, 30.0, 1], ["2021-03-31", None, 20.0, 1]]
    assert sotp.bvps_at(rows, pd.Timestamp("2022-05-31")) == 20.0     # FY22 not public until end-June
    assert sotp.bvps_at(rows, pd.Timestamp("2022-07-29")) == 30.0
    assert sotp.bvps_at(rows, None) == 30.0


def test_normal_discount_uses_only_the_past():
    h = pd.Series([0.1] * 20 + [0.5] * 5, index=pd.date_range("2022-01-31", periods=25, freq="ME"))
    assert sotp.normal_discount(h, h.index[20]) == 0.1
    assert sotp.normal_discount(h.head(5)) is None          # too short
