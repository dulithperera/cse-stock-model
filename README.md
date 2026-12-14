# CSE Price Path Model

**Live dashboard: https://dulithperera.github.io/cse-stock-model/** · [How it works](https://dulithperera.github.io/cse-stock-model/methods.html)

A daily-updated model of **198 Colombo Stock Exchange stocks in 12 sectors**. For each stock it estimates a fair
value using a method suited to its sector, then forecasts a **6-month weekly price path with 50% and 80% probability
bands**. The path takes in dividends, results dates, macro conditions (policy rate, inflation, LKR) and the tone of
the company's news. Everything rebuilds every trading day on GitHub Actions; the dashboard is a static GitHub Pages
site with a Monte Carlo engine that re-runs in the browser when you move the scenario sliders.

> Research and learning project. Forecasts are probability ranges, not investment advice.

## Does it work? (backtest)

Both tests are point-in-time: only information available on each past date is used
([`src/backtest.py`](src/backtest.py), re-run every Monday).

**1. Are the forecast ranges honest?** 17,351 past forecasts per horizon (every stock, every month-end, 2018-2026):

| Horizon | Inside the 80% band (target 80%) | Inside the 50% band (target 50%) |
|---|---|---|
| 4 weeks | 87% | 66% |
| 13 weeks | 82% | 57% |
| 26 weeks | 79% | 56% |

Each sector's volatility is then scaled so its past 26-week band would have held 80% (Banks ×1.25 … Hotels ×0.80).

**2. Did "cheap" beat "dear"?** Each month-end from June 2022, fair values were rebuilt from the last annual report
public at the time (90-day lag) and stocks ranked within their sector:

| Next 6 months | Cheapest third | Dearest third | Spread | Months with a positive spread |
|---|---|---|---|---|
| All sectors (48 monthly formations) | +16.6% | +10.2% | **+6.4%** | 90% (t = 3.9, non-overlapping) |
| Banks | +30.9% | +14.8% | +16.1% | 94% |
| Hotels | +19.9% | +6.8% | +13.1% | 79% |
| Finance companies | +24.6% | +12.0% | +12.5% | 77% |
| Manufacturing | +17.5% | +10.2% | +7.3% | 73% |
| Consumer / Diversified / Plantations | | | ≈ 0 | ~50% |

The signal works in asset- and balance-sheet-driven sectors and does not in consumer, diversified holding companies
or plantations; the dashboard says so under each sector's peer table. For the holding companies the model therefore
switched to a **sum-of-the-parts** value (below): since mid-2023, the 9 holding companies trading at an unusually wide
discount to their parts beat the rest by about +10% over 6 months, in 75% of months (small sample).

**4. Data checks.** Every run compares each stock's inputs with the Colombo Stock Exchange's own figures (shares in
issue incl. non-voting shares, last close, 52-week range) and checks them against each other (EPS vs profit ÷ shares,
ROE vs profit ÷ equity, assumed vs paid dividends, age of financials): [`src/verify.py`](src/verify.py), shown on the
dashboard's Data check tab and the [Data quality page](https://dulithperera.github.io/cse-stock-model/checks.html). Limits: today's listed companies only
(survivorship), ~4 years of fundamentals, price returns only.

**3. Live track record.** Since 10 Dec 2026 every forecast is logged and scored when its horizon passes
([`src/track.py`](src/track.py)), so the out-of-sample record builds up on the dashboard.

## Pages

| Page | What it does |
|---|---|
| [Dashboard](https://dulithperera.github.io/cse-stock-model/) | One stock: fair value, 6-month price path, scenario sliders, your own fair value calculator, price history vs ASPI with zoom, data checks |
| [Screener](https://dulithperera.github.io/cse-stock-model/screener.html) | Filter and sort all stocks (sector, upside, P/E, P/B, ROE, yield, volatility, backtest-proven sectors, data quality); shareable links; CSV |
| [Compare](https://dulithperera.github.io/cse-stock-model/compare.html) | Up to 4 stocks: rebased performance vs ASPI, 6-month ranges, side-by-side table |
| [My stocks](https://dulithperera.github.io/cse-stock-model/portfolio.html) | Watchlist and holdings kept in your browser only (export/import to move devices) |
| [Data quality](https://dulithperera.github.io/cse-stock-model/checks.html) | Every input checked against CSE and against each other |

## How the forecast works

Price is modelled as **fair value × a gap that closes over time**:

```
S_t = FV_t × exp(x_t + bump_t)
```

| Piece | What it is | Source |
|---|---|---|
| `FV_t` fair value | Fair P/B × book value per share, by sector (below) | Latest results, `config/stocks/*.yaml` |
| Book value path | Grows with retained profit; drops by the dividend on the XD date | Event calendar |
| `x_t` gap | Log gap to fair value; closes with a half-life (Ornstein-Uhlenbeck) plus random shocks | Volatility: 50% EWMA + 50% last 3 years, × sector band calibration |
| Dividend run-up / results reaction | Temporary bumps around XD and results dates, wider bands in results weeks | Event study on each stock's own past events |
| News sentiment | Recency-weighted tone of the last 30 days of headlines, weighted by news type | Google News; type weights calibrated on past price reactions |
| Macro sliders | Policy rate, inflation, LKR and a sector driver shift the required return and ROE | Per-stock sensitivities |

### Fair value by sector

| Sector | Method |
|---|---|
| Banks | Justified P/B = (ROE − g) / (COE − g) |
| Finance companies | Same formula; COE = peers' median market-implied return + a size premium |
| Power, Consumer, Manufacturing, Insurance, Healthcare, Diversified, Telecom | Value-driver P/B = ROE × (1 − g / ROE on new investment) / (COE − g), COE peer-relative |
| Hotels, Plantations | Peer fit of log(P/B) on ROE (asset-heavy, revalued books) |
| Real estate | Value-driver with a fixed 14% COE (too few profitable peers) |
| Holding companies (JKH, Hayleys, Vallibel One, LOLC, C T Holdings, Melstacorp, Carsons, Bukit Darah, Ceylon Beverage) | Sum of the parts: stakes in listed subsidiaries at market prices + everything else at book, less the stock's own 3-year median discount ([`src/sotp.py`](src/sotp.py), stakes in [`config/sotp.yaml`](config/sotp.yaml)) |

**No call when it would mislead.** A stock gets no fair value (the forecast is anchored to today's P/B) when ROE is at
or barely above long-run growth, the free float is too thin, profits come from bond trading or property revaluation,
or the research flags a special situation. A separate check flags last-12-month profit that has jumped well above
the 3-year history (e.g. Dialog in the Airtel-deal year) and shows the fair value on average profit instead.

## Daily run

`.github/workflows/daily.yml` runs at 5:15 PM Colombo time, Monday-Friday:
1. prices: CSE trade summary each day; history from Yahoo Finance and CSE charts; split adjustments and bad-print
   filtering;
2. news: fetch, de-duplicate, tag by type, score tone;
3. macro: USD/LKR and CCPI;
4. per stock: sector valuation, volatility, event studies, Monte Carlo bands → `docs/data/*.json`;
5. track record: log today's forecasts, score matured ones; backtest on Mondays;
6. tests (Python + a JS/Python parity test of the simulator), commit, deploy to Pages.

**Manual run:** Actions → *Daily model run* → **Run workflow** (or the dashboard's **Run now** button).

## Repository

```
config/site.yaml            stock list         config/stocks/*.yaml  research inputs per stock
config/macro.yaml           macro baseline     data/                 prices, news, forecasts log, fundamentals history
src/build.py                daily build        src/model.py          valuation + Monte Carlo (mirrored in docs/model.js)
src/news.py, calibrate.py   news scoring       src/backtest.py       point-in-time backtest
src/track.py                live track record  src/sotp.py           holding-company sum of the parts
src/verify.py               data checks        data/cse_info.json    CSE shares, prices, 52-week range
docs/                       dashboard (index.html, methods.html)
```

## Local use

```bash
pip install -r requirements.txt
python -m src.build --offline   # rebuild from stored data
python -m src.backtest          # ~2 minutes
python -m pytest -q tests && node tests/parity.js
python -m http.server -d docs   # http://localhost:8000
```

## Known limits

- CSE's API is unofficial; older history comes from Yahoo Finance and needed split corrections for 19 stocks.
- Fundamentals are refreshed by hand from public sources (StockAnalysis / S&P Global, company releases).
- Holding companies are valued on group earnings; a sum-of-the-parts valuation is the next planned step.
