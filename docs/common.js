// Shared helpers for every page: formatting, the navigation bar, and the watchlist / holdings kept in this browser.
(function (root) {
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const fmt = (v, d = 2) => v == null || isNaN(v) ? '–' : Number(v).toLocaleString('en-LK', {minimumFractionDigits: d, maximumFractionDigits: d});
  const pct = (v, d = 1, sign = false) => v == null || isNaN(v) ? '–' : (sign && v > 0 ? '+' : '') + (v * 100).toFixed(d) + '%';
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const PALETTE = ['#1f5fbf', '#c2410c', '#15803d', '#7e22ce', '#be123c', '#0e7490'];

  // ---- browser storage (only on this device; nothing is sent anywhere)
  const KEY_W = 'cse_watch', KEY_H = 'cse_holdings';
  const read = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } };
  const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} };
  const Store = {
    watch: () => read(KEY_W, []),
    isWatched: n => read(KEY_W, []).includes(n),
    toggle(n) { const w = read(KEY_W, []); const i = w.indexOf(n); i >= 0 ? w.splice(i, 1) : w.push(n); write(KEY_W, w); return i < 0; },
    holdings: () => read(KEY_H, {}),
    setHolding(n, qty, cost) { const h = read(KEY_H, {}); if (qty > 0) h[n] = {qty: +qty, cost: +cost || 0}; else delete h[n]; write(KEY_H, h); },
    exportAll: () => JSON.stringify({watch: read(KEY_W, []), holdings: read(KEY_H, {}), exported: new Date().toISOString()}, null, 1),
    importAll(txt) { const j = JSON.parse(txt); if (Array.isArray(j.watch)) write(KEY_W, j.watch); if (j.holdings && typeof j.holdings === 'object') write(KEY_H, j.holdings); },
  };

  // ---- navigation bar shared by all pages
  const PAGES = [['./', 'Dashboard'], ['screener.html', 'Screener'], ['compare.html', 'Compare'], ['portfolio.html', 'My stocks'],
                 ['checks.html', 'Data quality'], ['methods.html', 'How it works']];
  function nav(active) {
    const el = document.getElementById('nav');
    if (!el) return;
    el.innerHTML = PAGES.map(([h, l]) => `<a class="btn${l === active ? ' on' : ''}" href="${h}">${l}</a>`).join('');
  }

  // ---- data
  let IDX = null;
  async function index() { if (!IDX) IDX = await (await fetch('data/index.json?ts=' + Date.now())).json(); return IDX; }
  const cache = {};
  async function stock(name) { if (!cache[name]) cache[name] = (await fetch(`data/${name}.json?ts=${Date.now()}`)).json(); return cache[name]; }
  let MKT = null;
  async function market() { if (!MKT) { try { MKT = await (await fetch('data/market.json?ts=' + Date.now())).json(); } catch (e) { MKT = {daily: [], weekly: []}; } } return MKT; }

  // upside to fair value (null when the model makes no value call)
  const upside = s => s.mode === 'neutral' || !s.fair_value ? null : s.fair_value / s.last - 1;

  // pick daily or weekly closes for a date range; range = '1M' | '6M' | '1Y' | '3Y' | '5Y' | 'All'
  const RANGES = {'1M': 31, '6M': 183, '1Y': 365, '3Y': 1096, '5Y': 1827, 'All': 99999};
  function slice(daily, weekly, range, endDate) {
    const days = RANGES[range] || 365;
    const end = new Date((endDate || (daily.length ? daily[daily.length - 1].date : weekly[weekly.length - 1].date)) + 'T00:00:00');
    const from = new Date(end); from.setDate(from.getDate() - days);
    const f = from.toISOString().slice(0, 10);
    const d = daily.filter(p => p.date >= f);
    // daily data covers ~2 years; use it when it reaches back far enough, otherwise weekly
    return (days <= 730 && daily.length && daily[0].date <= f) ? d : weekly.filter(p => p.date >= f);
  }
  // value of `series` on or before each date in `dates` (for aligning the market line with a stock)
  function align(dates, series) {
    const out = []; let j = 0;
    for (const d of dates) { while (j + 1 < series.length && series[j + 1].date <= d) j++; out.push(series.length && series[j].date <= d ? series[j].close : null); }
    return out;
  }

  root.UI = {$, esc, fmt, pct, css, PALETTE, Store, nav, index, stock, market, upside, slice, align, RANGES};
})(window);
