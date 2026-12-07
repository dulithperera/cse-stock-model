# CSE Price Path Model

An interactive dashboard that forecasts a **6-month price path** (weekly, with 50% and 80% probability bands) for Colombo Stock Exchange stocks. It combines company fundamentals, corporate events, macro conditions and daily news, and refreshes every trading day through GitHub Actions.

> Research and learning project. Forecasts are probability ranges, not investment advice.

## How the forecast works

Price is modelled as **fair value × a gap that closes over time**:

```
S_t = FV_t × exp(x_t + bump_t)
```

| Piece | What it is | Where it comes from |
|---|---|---|
| `FV_t` fair value | Fair P/B × NAV per share. Fair P/B = (ROE − g) ÷ (required return − g) when ROE ≥ required return, else ROE ÷ required return. Banks with ROE below long-run growth use today's P/B ("neutral": no valuation call) | Latest results (`config/stocks/*.yaml`) |
| NAV path | Grows with ROE; falls by the dividend (cash + scrip) on the XD date → the XD price drop | Event calendar |
| `x_t` gap | Log gap between price and fair value; closes with a half-life (Ornstein–Uhlenbeck) and carries random shocks | Volatility from stored daily prices (EWMA + sample) |
| Dividend run-up | Temporary premium from the dividend announcement to XD, gone after XD | Event study on the stock's own past XD dates (prior until ≥2 events) |
| Results reaction | Run-up into results that fades after, plus wider bands that week | Past results days found as volume spikes in each reporting window (median of past events) |
| Volatility regime | Replay the bands with a past period's volatility (pre-COVID, COVID, 2022 crisis, recovery) | 10-year history |
| News sentiment | Recency-weighted tone of the last 30 days of headlines; pushes price for ~1 month, then fades | Google News RSS, word-list or FinBERT scoring |
| Macro sliders | OPR, CCPI and LKR moves shift the required return and ROE using per-stock sensitivities | `sensitivities` in the stock config |

**Sector rules.** Each stock is judged on the metrics that matter for its industry. Banks, for example, are assessed on capital ratios, impaired loans, NIM and CASA. Operating cash flow and debt/equity are ignored for banks, because lending is an outflow and deposits are not leverage.

**Company dossier.** Each stock config records expansion plans, capital raises and the purpose of its debt, so high borrowing taken on for growth isn't read as distress.

## Daily run

`.github/workflows/daily.yml` runs at **5:15 PM Colombo time, Monday–Friday**. It:
1. on first run, pulls ~10 years of prices and dividends from Yahoo Finance (`COMB-N0000.CM`) and ~1 year from CSE's chart endpoints (CSE wins on shared dates), then appends each day's close from the CSE trade summary;
2. fetches company news, removes syndicated duplicates and quote/chart pages, tags each item (results, rating, legal, capital raise, expansion, award, CSR...) and weights the sentiment by importance;
3. recalibrates volatility and the dividend event study;
4. writes `docs/data/*.json`, runs the tests, commits, and deploys the dashboard to GitHub Pages.

**Manual run:** Actions → *Daily model run* → **Run workflow**. This also works from the GitHub mobile app, and the dashboard's **Run now** button opens that page. Tick *FinBERT* for model-based news scoring.

## Coverage

All 13 CSE-listed banks: COMB, HNB, SAMP, NTB, SEYB, DFCC, NDB, PABC, ABL, UBC, CBNK, SDB, HDFC. The dashboard's peer table compares valuation, forecast and bank ratios side by side.

## Adding a stock

1. Copy `config/stocks/COMB.yaml` to `config/stocks/<NAME>.yaml` and fill in its fundamentals, sector metrics, events, dividend history, dossier and news queries.
2. Add `<NAME>` to `stocks:` in `config/site.yaml`.

## Setup (once)

1. Create a **public** repo named `cse-stock-model` and push this folder to it.
2. Go to Settings → Pages → Source: **GitHub Actions**.
3. Go to Settings → Actions → General → Workflow permissions: **Read and write**.
4. Run the workflow once by hand. The dashboard will then be at `https://<user>.github.io/cse-stock-model/`.

## Local use

```bash
pip install -r requirements.txt
python -m src.build            # fetch + build
python -m src.build --offline  # rebuild from stored data
python -m pytest -q tests && node tests/parity.js
python -m http.server -d docs  # open http://localhost:8000
```

## Known limits / roadmap

- CSE's API is unofficial and undocumented; it serves about one year of chart history. Older years come from Yahoo Finance (split-adjusted closes) and should be spot-checked against CSE records.
- Sensitivities and the gap-closing half-life are starting estimates. A walk-forward backtest needs historical fundamentals as well as prices, which is planned next.
- Macro inputs (`config/macro.yaml`) are updated by hand for now. Automating CBSL/DCS fetches is planned.
