// Browser copy of src/model.py simulate(); keep the two in step.
// S_t = FV_t * exp(x_t + bump_t). See src/model.py for the full explanation.
(function (root) {
  const WEEKS = 26, DT = 1 / 52;

  function rng(seed) {                       // mulberry32 + Box-Muller -> N(0,1)
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u1 = u(); while (u1 === 0) u1 = u();
      const r = Math.sqrt(-2 * Math.log(u1)), th = 2 * Math.PI * u();
      spare = r * Math.sin(th); return r * Math.cos(th);
    };
  }

  // mirrors fair_pb() in src/model.py: value-driver form when roeInc is given; otherwise
  // no-growth form ROE / COE when ROE < COE
  const fairPB = (roe, coe, g, roeInc) => roeInc
    ? Math.max(0.05, roe * (1 - g / roeInc) / Math.max(coe - g, 0.01))
    : roe < coe ? Math.max(0.05, roe / coe) : Math.max(0.1, (roe - g) / Math.max(coe - g, 0.01));

  function scenario(f, s, d) {               // d = {opr, ccpi, lkr, sector}
    const sf = s.sector_factor || {}, ds = d.sector || 0;
    const roe = f.roe + s.opr_pp.roe * d.opr + s.ccpi_pp.roe * d.ccpi + s.lkr_depr_pct.roe * d.lkr + (sf.roe || 0) * ds;
    const coe = f.cost_of_equity + s.opr_pp.cost_of_equity * d.opr
      + s.ccpi_pp.cost_of_equity * d.ccpi + s.lkr_depr_pct.cost_of_equity * d.lkr + (sf.cost_of_equity || 0) * ds;
    return { roe, coe };
  }

  function pct(sorted, q) {
    const i = (sorted.length - 1) * q / 100, lo = Math.floor(i), hi = Math.ceil(i);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
  }

  function resultsBump(k, schedule, runup) {   // mirrors results_bump() in src/model.py
    let b = 0;
    schedule.forEach(e => {
      if (e.type !== 'results') return;
      const R = e.week;
      if (k === R - 2) b += runup / 2;
      else if (k === R - 1) b += runup;
      else if (k >= R) b += runup * Math.pow(0.5, (k - R + 1) / 2);
    });
    return b;
  }

  function simulate(p) {
    // p: s0, nav0, roe, coe, g, sigma, halfLifeM, schedule, runupShare, sentiment, sentDrift, volMult, resultsRunup, n, seed
    const n = p.n || 4000, z = rng(p.seed || 7);
    const pb = p.pbOverride || fairPB(p.roe, p.coe, p.g, p.roeInc), kappa = Math.log(2) / (p.halfLifeM / 12);
    const x = new Float64Array(n).fill(Math.log(p.s0 / (pb * p.nav0)));
    let nav = p.nav0;
    const xd = p.schedule.find(e => e.type === 'xd');
    let ann = null;
    if (xd) {
      const res = p.schedule.filter(e => e.type === 'results' && e.week < xd.week).map(e => e.week);
      ann = res.length ? res[res.length - 1] : Math.max(0, xd.week - 5);
    }
    const decay = Math.exp(-kappa * DT), out = [], px = new Float64Array(n);
    for (let k = 1; k <= WEEKS; k++) {
      nav *= Math.exp(p.roe * DT);
      const vm = p.schedule.some(e => e.week === k && e.type === 'results') ? p.volMult : 1;
      const sd = p.sigma * vm * Math.sqrt(DT);
      let bump = 0;
      if (xd && k === xd.week) {
        const div = (xd.dps_cash || 0) + (xd.dps_scrip || 0);
        nav -= div;
        const keep = (1 - Math.min(1, Math.max(0.3, p.xdDropRatio == null ? 1 : p.xdDropRatio))) * div / (pb * nav);
        for (let i = 0; i < n; i++) x[i] += keep;   // mirrors the XD adjustment in src/model.py
      }
      if (xd && ann !== null && k >= ann && k < xd.week) {
        const div = (xd.dps_cash || 0) + (xd.dps_scrip || 0);
        bump += p.runupShare * div / (pb * nav) * (k - ann + 1) / (xd.week - ann);
      }
      bump += p.sentiment * p.sentDrift * Math.min(1, k / 2) * Math.pow(0.5, Math.max(0, k - 2) / 4);
      bump += resultsBump(k, p.schedule, p.resultsRunup || 0);
      for (let i = 0; i < n; i++) { x[i] = x[i] * decay + sd * z(); px[i] = pb * nav * Math.exp(x[i] + bump); }
      const s = Array.from(px).sort((a, b) => a - b);
      out.push({ week: k, p10: pct(s, 10), p25: pct(s, 25), p50: pct(s, 50), p75: pct(s, 75), p90: pct(s, 90),
                 fair_value: pb * nav });
    }
    return { bands: out, fairPB: pb };
  }

  root.CSEModel = { simulate, scenario, fairPB };
  if (typeof module !== 'undefined') module.exports = root.CSEModel;
})(typeof window !== 'undefined' ? window : globalThis);
