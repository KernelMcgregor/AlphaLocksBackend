"""Write-side coverage: The Odds API lists Yair Rodriguez vs "Steve Garcia Jr." (2027-01-16,
6 books) but our DB has the fighter as "Steve Garcia", so odds_scraper never matched the bout
and ufc_fight_odds has 0 rows for it. These tests fail until name matching tolerates suffixes."""
import pytest

from app.services.ufc.odds_scraper import _names_match, match_odds_to_fights


@pytest.mark.parametrize("api,db", [
    ("Steve Garcia Jr.", "Steve Garcia"),
    ("Steve Garcia", "Steve Garcia Jr."),
    ("Ronaldo Rodriguez Jr", "Ronaldo Rodriguez"),
])
def test_suffix_does_not_break_name_match(api, db):
    assert _names_match(api, db)


def test_rodriguez_vs_garcia_jr_is_matched():
    fighters = {1: "Yair Rodriguez", 2: "Steve Garcia", 3: "Daniel Rodriguez", 4: "Roberto Soldic"}
    fights = [(100, 1, 2), (101, 3, 4)]
    event = {
        "home_team": "Yair Rodriguez", "away_team": "Steve Garcia Jr.",
        "bookmakers": [{"key": "draftkings", "title": "DraftKings", "markets": [
            {"key": "h2h", "outcomes": [
                {"name": "Yair Rodriguez", "price": -300},
                {"name": "Steve Garcia Jr.", "price": 240}]}]}],
    }
    matched = match_odds_to_fights([event], fights, fighters)
    assert [m["fight_id"] for m in matched] == [100]
