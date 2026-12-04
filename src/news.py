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
KEEP_DAYS = 730

TAGS = {
    "results": ["profit", "results", "earnings", "quarter", "nine months", "9m", "half year", "revenue", "income"],
    "dividend": ["dividend", "xd", "ex-dividend", "scrip", "payout"],
    "capital_raise": ["rights issue", "debenture", "bond issue", "tier ii", "tier 2", "capital raise", "esop", "private placement"],
    "expansion": ["expansion", "expand", "new branch", "opens", "launch", "acquisition", "acquire", "subsidiary", "overseas", "capacity", "invest"],
    "rating": ["fitch", "icra", "lra", "rating", "upgrade", "downgrade", "outlook"],
    "regulatory": ["central bank", "cbsl", "regulator", "directive", "sec ", "penalty", "policy rate", "srr", "opr"],
    "management": ["ceo", "chairman", "appoint", "resign", "director", "board"],
}

POS = {"growth", "grow", "grows", "rise", "rises", "rose", "increase", "increased", "record", "strong", "stronger",
       "improve", "improved", "upgrade", "upgraded", "oversubscribed", "gain", "gains", "profit", "beat", "surge",
       "expand", "expansion", "milestone", "award", "best", "higher", "robust", "resilient", "positive", "boost"}
NEG = {"fall", "falls", "fell", "decline", "declined", "drop", "drops", "loss", "losses", "weak", "weaker",
       "downgrade", "downgraded", "impairment", "default", "fraud", "penalty", "fine", "lower", "cut", "risk",
       "concern", "pressure", "slump", "negative", "probe", "investigation", "dilution", "delay", "delayed"}


def _score_wordlist(text: str) -> float:
    words = re.findall(r"[a-z\-]+", text.lower())
    p = sum(w in POS for w in words)
    n = sum(w in NEG for w in words)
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


def tag(text: str) -> list[str]:
    t = text.lower()
    return [k for k, words in TAGS.items() if any(w in t for w in words)] or ["general"]


def fetch(queries: list[str], must_mention: list[str]) -> list[dict]:
    items = []
    for q in queries:
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-LK&gl=LK&ceid=LK:en"
        feed = feedparser.parse(url)
        for e in feed.entries:
            title = e.get("title", "")
            if must_mention and not any(m.lower() in title.lower() for m in must_mention):
                continue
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
    new = []
    for it in fetch(news_cfg.get("queries", []), news_cfg.get("must_mention", [])):
        if it["title"] in seen:
            continue
        seen.add(it["title"])
        it["tags"] = tag(it["title"])
        it["tone"] = score(it["title"])
        new.append(it)

    cutoff = datetime.now(timezone.utc).toordinal() - KEEP_DAYS
    archive = [a for a in archive + new
               if datetime.strptime(a["date"], "%Y-%m-%d").toordinal() >= cutoff]
    archive.sort(key=lambda a: a["date"], reverse=True)
    f.write_text(json.dumps(archive, indent=1, ensure_ascii=False))
    log(f"{symbol}: {len(new)} new articles, {len(archive)} in archive")
    return {"new": len(new), "total": len(archive), "items": archive, "sentiment": sentiment_index(archive)}


def sentiment_index(archive: list[dict], half_life_days: float = 7.0, window_days: int = 30) -> float:
    """Recency-weighted average tone over the last `window_days`, in [-1, 1]."""
    today = datetime.now(timezone.utc).toordinal()
    num = den = 0.0
    for a in archive:
        age = today - datetime.strptime(a["date"], "%Y-%m-%d").toordinal()
        if age > window_days:
            continue
        w = math.exp(-math.log(2) * age / half_life_days)
        num += w * a["tone"]
        den += w
    return round(num / den, 3) if den else 0.0
