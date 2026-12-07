from src import news

ALIASES = ["Commercial Bank", "ComBank", "COMB"]


def item(title, source="Daily FT", date="2026-11-10"):
    return {"title": title, "source": source, "date": date, "url": "https://x"}


def test_filters_generic_and_junk():
    out = news.process([
        item("Regional Manager of leading commercial bank accused of bribe - Sri Lanka Mirror", "Sri Lanka Mirror"),
        item("Commercial Bank of Ceylon PLC (COMB-X0000.CM) Seasonal Returns Chart - Yahoo Finance", "Yahoo Finance UK"),
        item("Sri Lanka commercial banks exhaust MSME loan quotas - EconomyNext", "EconomyNext"),
        item("Fitch upgrades ComBank to AA(lka) - Island.lk", "Island.lk"),
    ], ALIASES)
    assert [o["title"] for o in out] == ["Fitch upgrades ComBank to AA(lka)"]
    assert out[0]["tags"] == ["rating"] and out[0]["tone"] > 0


def test_dedupe_syndicated():
    out = news.process([
        item("ComBank unveils 'Prestige' banking to empower clients - Island.lk", "Island.lk", "2026-10-08"),
        item("ComBank unveils Prestige banking to empower clients - Daily FT", "Daily FT", "2026-10-09"),
    ], ALIASES)
    assert len(out) == 1 and out[0]["also_in"]


def test_whole_word_tags():
    assert "management" not in news.tag("ComBank powers young talent through Coolest Projects")
    assert "csr" not in news.tag("CSE and Commercial Bank partner to accelerate growth")


def test_phrase_rules_read_what_moves():
    from src import news
    assert news.score("HNB records lower impairment, PAT grows 25%") > 0
    assert news.score("NDB profit falls 40% on fraud loss") < 0
    assert news.score("ComBank Group posts 9-month topline of Rs.318.8 Bn") == 0
    assert news.score("Surge signs agreement with HNB") == 0          # company name, not a verb


def test_market_recaps_ignored_and_single_item_shrunk():
    from datetime import datetime, timezone
    from src import news
    assert news.weight(news.tag("Sri Lanka shares close lower, dragged by Commercial Bank")) == 0
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    one = [{"date": today, "tone": 1.0, "weight": 1.5}]
    assert 0 < news.sentiment_index(one) <= 0.5


def test_ccpi_headline_parser():
    from datetime import datetime, timezone
    from src import macro
    pub = datetime(2026, 11, 30, tzinfo=timezone.utc)
    assert macro.parse_ccpi("Colombo inflation surges to 9.4% in November", pub)["ccpi_month"] == "2026-11"
    assert macro.parse_ccpi("Food inflation increased to 11.4% in November 2026", pub) is None
