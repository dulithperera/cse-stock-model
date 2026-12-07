"""Daily company news: fetch, tag by type, score tone, and keep a rolling archive.

Source: Google News RSS search per company (covers Daily FT, EconomyNext, Daily Mirror,
Sunday Times, Ada Derana, etc.). Archive: data/news/<SYMBOL>.json (newest first).

Tone scoring:
  - default: a finance word-list scorer (fast, no downloads)
  - set USE_FINBERT=1 to score with ProsusAI/finbert (needs `transformers` + `torch`)
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus

import feedparser

ROOT = Path(__file__).resolve().parents[1]
NEWS_DIR = ROOT / "data" / "news"
KEEP_DAYS = 3700          # ~10 years: old headlines are needed to calibrate the type weights

# tag -> (keywords, weight in the sentiment index). An item takes the largest weight of its tags,
# so a profit announcement counts far more than an award or a CSR event.
TAGS = {
    "results": (["profit", "results", "earnings", "quarter", "nine months", "9-month", "6-month", "half year",
                 "topline", "net interest income", "deposits past", "pat", "pbt", "9m", "1h", "q3", "q4"], 1.5),
    "rating": (["fitch", "icra", "lra ", "rating", "upgrade", "downgrade"], 1.5),
    "legal": (["sues", "lawsuit", "probe", "investigation", "fraud", "cid ", "court", "alleged", "accused"], 1.5),
    "dividend": (["dividend", "xd", "ex-dividend", "scrip", "payout"], 1.2),
    "capital_raise": (["rights issue", "debenture", "bond issue", "tier ii", "tier 2", "capital raise", "esop",
                       "private placement", "new shares"], 1.0),
    "expansion": (["expansion", "expand", "new branch", "open branch", "opens", "rep office", "acquisition",
                   "acquire", "subsidiary", "overseas", "port city", "islamic banking", "shariah", "extends operations"], 1.0),
    "regulatory": (["central bank", "cbsl", "regulator", "directive", "penalty", "policy rate", "srr", "opr"], 1.0),
    "management": (["ceo", "chairman", "appoint", "resign", "executive director", "coo", "cfo"], 0.8),
    "index": (["s&p sri lanka 20", "s&p sl20", "index"], 0.8),
    "market_move": (["stocks open", "stocks close", "shares close", "shares open", "shares slide", "shares slides",
                     "stocks close down", "stocks end", "shares end", "drag", "dragged", "aspi", "bourse"], 0.0),
    "product": (["launch", "unveils", "partners", "partnership", "google pay", "paypal", "card", "digital", "loan scheme"], 0.4),
    "award": (["award", "awards", "best bank", "crowned", "named", "ranking", "ranked", "most loved", "strongest",
               "top 1000", "top corporates", "brand"], 0.2),
    "csr": (["donates", "donation", "competition", "it lab", "scholarship", "hospital", "children", "childrens",
             "csr", "school", "art", "talent", "stakeholders", "el niño", "awareness session"], 0.2),
}

# titles from these are quote/chart/data pages, not news
JUNK_SOURCES = ["yahoo", "tradingview", "revelio", "magzter", "global brands magazine", "marketscreener"]
JUNK_TITLES = ["seasonal returns", "revenue breakdown", "number of employees", "share price", "stock price",
               "complete & trusted", "price chart"]
PREFIXES = ["Sri Lanka Latest Breaking News and Headlines - Print Edition "]

# Single words whose direction is clear in a bank/company headline. Words that flip with context
# ("lower", "higher", "up", "down", "cut", "risk", "profit", "first", "past") are NOT here; they are
# handled by the phrase rules below, which look at what is going up or down.
POS = {"growth", "grows", "grew", "record", "strong", "stronger", "improve", "improved", "improves",
       "upgrade", "upgrades", "upgraded", "oversubscribed", "beats", "surges", "surged",
       "robust", "resilient", "boosts", "solid", "jumps", "jumped", "soars",
       "milestone", "tops", "highest-rated", "outperform", "outperforms", "turnaround", "rebound", "rebounds"}
NEG = {"decline", "declined", "declines", "loss", "losses", "weak", "weaker", "downgrade", "downgraded",
       "downgrades", "default", "defaults", "fraud", "penalty", "penalised", "penalized", "slump", "slumps",
       "probe", "investigation", "dilution", "delay", "delayed", "sues", "accused", "alleged", "plunge",
       "plunges", "plunged", "warning", "suspended", "suspends", "restated", "restatement", "misconduct"}

UP = r"(?:up|rises?|rose|grows?|grew|increases?|increased|jumps?|jumped|surges?|surged|climbs?|higher|soars?)"
DOWN = r"(?:down|falls?|fell|drops?|dropped|declines?|declined|slips?|slipped|lower|dips?|dipped|shrinks?)"
GOOD_THING = r"(?:profit|profits|pat|pbt|earnings|eps|income|revenue|topline|nii|deposits|loans|assets|dividend|margin|nim|capital)"
BAD_THING = r"(?:impairment|impairments|provisions?|npl|npls|stage 3|non-performing|costs?|expenses|losses)"
PHRASES = [  # (regex, +1/-1)
    (rf"\b{GOOD_THING}\b[^.,;]{{0,25}}\b{UP}\b", 1), (rf"\b{UP}\b[^.,;]{{0,10}}\b{GOOD_THING}\b", 1),
    (rf"\b{GOOD_THING}\b[^.,;]{{0,25}}\b{DOWN}\b", -1), (rf"\b{DOWN}\b[^.,;]{{0,10}}\b{GOOD_THING}\b", -1),
    (rf"\b{BAD_THING}\b[^.,;]{{0,25}}\b{DOWN}\b", 1), (rf"\b{DOWN}\b[^.,;]{{0,10}}\b{BAD_THING}\b", 1),
    (rf"\b{BAD_THING}\b[^.,;]{{0,25}}\b{UP}\b", -1), (rf"\b{UP}\b[^.,;]{{0,10}}\b{BAD_THING}\b", -1),
    (r"\b(?:outlook|watch)\s+positive\b|\bpositive\s+(?:outlook|watch)\b", 1),
    (r"\b(?:outlook|watch)\s+negative\b|\bnegative\s+(?:outlook|watch)\b", -1),
    (r"\bno\.?\s*1\b|\bnumber one\b", 1),
    (r"\b(?:dividend cut|cuts? dividend|skips? dividend|no dividend)\b", -1),
    (r"\b(?:higher|record|bumper|increased)\s+dividend\b", 1),
]


def _score_wordlist(text: str) -> float:
    """Headline tone in [-1, 1]: (positive hits - negative hits) / all hits. 0 when nothing clear is said."""
    t = text.lower()
    words = re.findall(r"[a-z0-9\-]+", t)
    p = sum(w in POS for w in words)
    n = sum(w in NEG for w in words)
    for rx, sign in PHRASES:
        k = len(re.findall(rx, t))
        if sign > 0:
            p += k
        else:
            n += k
    return 0.0 if p + n == 0 else round((p - n) / (p + n), 3)


_finbert = None


def _score_finbert(text: str) -> float:
    global _finbert
    if _finbert is None:
        from transformers import pipeline
        _finbert = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
    scores = {d["label"]: d["score"] for d in _finbert(text[:512])[0]}
    return round(scores.get("positive", 0) - scores.get("negative", 0), 3)


def score(text: str) -> float:
    if os.environ.get("USE_FINBERT") == "1":
        try:
            return _score_finbert(text)
        except Exception:
            pass
    return _score_wordlist(text)


def _has(text: str, phrase: str) -> bool:
    """Whole-word phrase match ('coo' must not match 'coolest', 'art' must not match 'partner')."""
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase.strip())}(?![a-z0-9])", text) is not None


def tag(text: str) -> list[str]:
    t = text.lower()
    return [k for k, (words, _) in TAGS.items() if any(_has(t, w) for w in words)] or ["general"]


CALIBRATED: dict[str, float] = {}     # filled from data/calibration.json by the daily build


def weight(tags: list[str]) -> float:
    """Importance of an item in the sentiment index. Market-wrap headlines ("stocks close down, dragged by X")
    only describe yesterday's price move, which the model already has, so they get zero weight."""
    if "market_move" in tags:
        return 0.0
    w = {t: CALIBRATED.get(t, TAGS[t][1]) for t in tags if t in TAGS}
    return max(w.values(), default=CALIBRATED.get("general", 0.5))


def clean_title(title: str, source: str) -> str:
    for p in PREFIXES:
        if title.startswith(p):
            title = title[len(p):]
    if source and title.endswith(" - " + source):
        title = title[: -len(source) - 3]
    elif " - " in title:  # drop a trailing " - Outlet" even when the source name differs slightly
        head, tail = title.rsplit(" - ", 1)
        if len(tail) < 40:
            title = head
    return title.strip(" \u2018\u2019'\"")


def is_junk(item: dict) -> bool:
    src, t = item.get("source", "").lower(), item["title"].lower()
    return any(j in src for j in JUNK_SOURCES) or any(j in t for j in JUNK_TITLES)


def mentions(title: str, aliases: list[str]) -> bool:
    """Case-sensitive whole-word match, so 'a leading commercial bank' or 'commercial banks' don't count."""
    return any(re.search(rf"(?<![A-Za-z]){re.escape(a)}(?![A-Za-z])", title) for a in aliases)


def _tokens(t: str) -> set:
    return set(re.findall(r"[a-z0-9]+", t.lower())) - {"the", "a", "an", "of", "to", "in", "for", "and", "with", "s", "by", "at", "its"}


def dedupe(items: list[dict], days: int = 4, threshold: float = 0.6) -> list[dict]:
    """Collapse the same story carried by several outlets; keep the first, count the others."""
    items = sorted(items, key=lambda a: (a["date"], a.get("source", "")))
    kept: list[dict] = []
    for it in items:
        tk, d = _tokens(it["title"]), datetime.strptime(it["date"], "%Y-%m-%d").toordinal()
        dup = None
        for k in kept[-60:]:
            if abs(datetime.strptime(k["date"], "%Y-%m-%d").toordinal() - d) <= days:
                kt = _tokens(k["title"])
                # same story if titles overlap a lot, or one (shortened) title sits inside the other
                if tk and kt and (len(tk & kt) / len(tk | kt) >= threshold
                                  or (min(len(tk), len(kt)) >= 3 and len(tk & kt) / min(len(tk), len(kt)) >= 0.85)):
                    dup = k
                    break
        if dup:
            if len(it["title"]) > len(dup["title"]):      # keep the fuller headline
                dup["title"], dup["url"] = it["title"], it.get("url", dup.get("url"))
            dup["also_in"] = sorted(set(dup.get("also_in", [])) | {it.get("source", "")} - {dup.get("source", "")})
        else:
            kept.append(it)
    return kept


def process(items: list[dict], aliases: list[str]) -> list[dict]:
    """Clean, filter, dedupe, tag and score. Runs over the whole archive every day so rule changes apply to old items."""
    out = []
    for it in items:
        it = {k: v for k, v in it.items() if k not in ("also_in",)}
        it["title"] = clean_title(it["title"], it.get("source", ""))
        if is_junk(it) or (aliases and not mentions(it["title"], aliases)):
            continue
        it["tags"] = tag(it["title"])
        it["weight"] = weight(it["tags"])
        it["tone"] = score(it["title"])
        out.append(it)
    out = dedupe(out)
    out.sort(key=lambda a: a["date"], reverse=True)
    return out


def fetch(queries: list[str], must_mention: list[str], window: tuple[str, str] | None = None) -> list[dict]:
    items = []
    for q in queries:
        if window:
            q = f"{q} after:{window[0]} before:{window[1]}"
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-LK&gl=LK&ceid=LK:en"
        feed = feedparser.parse(url)
        for e in feed.entries:
            title = e.get("title", "")
            try:
                dt = parsedate_to_datetime(e.get("published")).astimezone(timezone.utc)
            except Exception:
                dt = datetime.now(timezone.utc)
            source = (e.get("source") or {}).get("title", "")
            items.append({
                "date": dt.strftime("%Y-%m-%d"),
                "title": title,
                "source": source,
                "url": e.get("link", ""),
            })
    return items


def update(symbol: str, cfg: dict, log=print) -> dict:
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    f = NEWS_DIR / f"{symbol}.json"
    archive = json.loads(f.read_text()) if f.exists() else []
    seen = {a["title"] for a in archive}

    news_cfg = cfg.get("news", {})
    raw_new = fetch(news_cfg.get("queries", []), news_cfg.get("must_mention", []))
    cutoff = datetime.now(timezone.utc).toordinal() - KEEP_DAYS
    archive = [a for a in archive + raw_new
               if datetime.strptime(a["date"], "%Y-%m-%d").toordinal() >= cutoff]
    archive = process(archive, news_cfg.get("must_mention", []))
    new = [a for a in archive if a["title"] not in seen]
    f.write_text(json.dumps(archive, indent=1, ensure_ascii=False))
    log(f"{symbol}: {len(new)} new articles, {len(archive)} in archive")
    return {"new": len(new), "total": len(archive), "items": archive, "sentiment": sentiment_index(archive)}


def sentiment_index(archive: list[dict], half_life_days: float = 7.0, window_days: int = 30,
                    prior_weight: float = 1.5) -> float:
    """Recency- and importance-weighted average tone over the last `window_days`, in [-1, 1].
    `prior_weight` acts like one neutral, important headline published today, so a single
    stray headline cannot push the index to +-1 on its own; it takes several items to get there."""
    today = datetime.now(timezone.utc).toordinal()
    num = den = 0.0
    for a in archive:
        age = today - datetime.strptime(a["date"], "%Y-%m-%d").toordinal()
        if age > window_days:
            continue
        w = math.exp(-math.log(2) * age / half_life_days) * a.get("weight", 0.5)
        num += w * a["tone"]
        den += w
    return round(num / (den + prior_weight), 3) if den else 0.0


BACKFILL_STATE = ROOT / "data" / "news_backfill_state.json"


def history_windows(start_year: int = 2016) -> list[tuple[str, str]]:
    """Half-year windows from start_year to the current half (Google News returns ~100 items per query)."""
    now = datetime.now(timezone.utc)
    out = []
    for y in range(start_year, now.year + 1):
        for a, b in (("01-01", "07-01"), ("07-01", "01-01")):
            end_y = y + 1 if b == "01-01" else y
            if f"{y}-{a}" <= now.strftime("%Y-%m-%d"):
                out.append((f"{y}-{a}", f"{end_y}-{b}"))
    return out


def backfill(stocks: dict, budget_s: float = 1500, log=print) -> None:
    """One-off: pull past headlines window by window, resuming where the last run stopped.
    The current half-year is skipped (the daily fetch covers it)."""
    import time
    state = json.loads(BACKFILL_STATE.read_text()) if BACKFILL_STATE.exists() else {}
    windows = history_windows()[:-1]
    t0 = time.time()
    for name, cfg in stocks.items():
        sym = cfg["symbol"]
        done = set(state.get(sym, []))
        todo = [w for w in windows if f"{w[0]}" not in done]
        if not todo:
            continue
        f = NEWS_DIR / f"{sym}.json"
        archive = json.loads(f.read_text()) if f.exists() else []
        news_cfg = cfg.get("news", {})
        added = 0
        for w in todo:
            if time.time() - t0 > budget_s:
                break
            try:
                got = fetch(news_cfg.get("queries", []), news_cfg.get("must_mention", []), window=w)
            except Exception as e:
                log(f"{sym}: backfill {w[0]} failed ({e})")
                continue
            got = [g for g in got if w[0] <= g["date"] < w[1]]   # drop anything outside the window
            archive += got
            added += len(got)
            done.add(w[0])
            time.sleep(1.0)
        archive = process(archive, news_cfg.get("must_mention", []))
        f.write_text(json.dumps(archive, indent=1, ensure_ascii=False))
        state[sym] = sorted(done)
        BACKFILL_STATE.write_text(json.dumps(state, indent=1))
        log(f"{sym}: news backfill +{added} raw headlines, {len(archive)} in archive, "
            f"{len(done)}/{len(windows)} windows done")
        if time.time() - t0 > budget_s:
            log("news backfill: time budget used, will resume next run")
            break
