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
