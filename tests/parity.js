// node tests/parity.js : JS model vs Python baseline for every stock (same inputs, different RNG)
const fs = require('fs'), path = require('path');
const dir = path.join(__dirname, '../docs/data'), idxFile = path.join(dir, 'index.json');
if (!fs.existsSync(idxFile)) { console.log('no index.json yet; skipping parity'); process.exit(0); }
const M = require('../docs/model.js');
let failed = false;
for (const s of JSON.parse(fs.readFileSync(idxFile)).stocks) {
  const d = JSON.parse(fs.readFileSync(path.join(dir, s.name + '.json')));
  const f = d.fundamentals, sc = M.scenario(f, d.sensitivities, {opr: 0, ccpi: 0, lkr: 0});
  const r = M.simulate({s0: d.price.last, nav0: f.nav_per_share, roe: sc.roe, coe: sc.coe, g: f.long_run_growth,
    sigma: d.model.sigma, halfLifeM: d.model.half_life_months, schedule: d.schedule, runupShare: d.model.runup_share,
    sentiment: d.sentiment, sentDrift: d.sensitivities.sentiment.drift_1m, volMult: d.model.results_week_vol_multiplier,
    resultsRunup: d.model.results_runup || 0, xdDropRatio: d.model.xd_drop_ratio, pbOverride: d.valuation.pb_override, roeInc: f.roe_incremental, n: 5000});
  let worst = 0;
  r.bands.forEach((b, i) => { const py = d.baseline[i]; worst = Math.max(worst, Math.abs(b.p50 / py.p50 - 1), Math.abs(b.p90 / py.p90 - 1)); });
  // The two sides use different random numbers, so their percentiles differ by Monte Carlo noise, which
  // grows with volatility (p90 of 5,000 paths over 6 months: ~3 standard errors = ~0.07 x sigma).
  // A real logic mismatch shows up as a gap well above that.
  const tol = Math.max(0.02, 0.07 * d.model.sigma);
  const ok = worst < tol;
  console.log(`${s.name.padEnd(5)} max gap JS vs Python (p50/p90): ${(worst * 100).toFixed(2)}%  (allowed ${(tol * 100).toFixed(1)}%, sigma ${(d.model.sigma * 100).toFixed(0)}%)${ok ? '' : '  <-- FAIL'}`);
  if (!ok) failed = true;
}
process.exit(failed ? 1 : 0);
