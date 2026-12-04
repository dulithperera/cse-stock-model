// node tests/parity.js : JS model median vs Python baseline (same inputs, different RNG)
const fs = require('fs'), path = require('path');
const file = path.join(__dirname, '../docs/data/COMB.json');
if (!fs.existsSync(file)) { console.log('no COMB.json yet; skipping parity'); process.exit(0); }
const M = require('../docs/model.js'), d = require(file);
const f = d.fundamentals, sc = M.scenario(f, d.sensitivities, {opr: 0, ccpi: 0, lkr: 0});
const r = M.simulate({s0: d.price.last, nav0: f.nav_per_share, roe: sc.roe, coe: sc.coe, g: f.long_run_growth,
  sigma: d.model.sigma, halfLifeM: d.model.half_life_months, schedule: d.schedule, runupShare: d.model.runup_share,
  sentiment: d.sentiment, sentDrift: d.sensitivities.sentiment.drift_1m, volMult: d.model.results_week_vol_multiplier, resultsRunup: d.model.results_runup || 0, xdDropRatio: d.model.xd_drop_ratio, n: 5000});
let worst = 0;
r.bands.forEach((b, i) => { const py = d.baseline[i]; worst = Math.max(worst, Math.abs(b.p50 / py.p50 - 1), Math.abs(b.p90 / py.p90 - 1)); });
console.log('max relative gap JS vs Python (p50/p90):', (worst * 100).toFixed(2) + '%');
process.exit(worst < 0.02 ? 0 : 1);
