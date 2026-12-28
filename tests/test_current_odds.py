"""/ufc/upcoming and the fight page price a fight from every odds source the picks use.

Run:  DATABASE_URL=sqlite:///<scratch>/t.db venv/bin/python -m pytest -q tests/test_current_odds.py
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from app.config import settings

pytestmark = pytest.mark.skipif(not settings.DATABASE_URL.startswith("sqlite"),
                                reason="needs a scratch SQLite DATABASE_URL")

NOW = datetime(2026, 12, 1, 12, 0)
_ids = iter(range(1, 10_000))   # BigInteger primary keys do not autoincrement on SQLite


@pytest.fixture()
def db():
    from app.database import Base, SessionLocal, engine
    from app.models.ufc import UFCEvent, UFCFight, UFCFighter

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    s = SessionLocal()
    for i in range(1, 9):
        s.add(UFCFighter(id=i, ufcstats_id=f"f{i}", first_name="F", last_name=str(i)))
    s.add(UFCEvent(id=1, ufcstats_id="e1", name="UFC X", date=date.today() + timedelta(days=10)))
    for fid in (10, 11, 12, 13):
        a = 2 * (fid - 10) + 1
        s.add(UFCFight(id=fid, ufcstats_id=f"x{fid}", event_id=1, date=date.today() + timedelta(days=10),
                       card_position=fid, red_fighter_id=a, blue_fighter_id=a + 1))
    s.commit()
    yield s
    s.close()


def _hist(s, fid, book, red, blue, at=NOW):
    from app.models.ufc import UFCFightOddsHistory
    s.add(UFCFightOddsHistory(id=next(_ids), fight_id=fid, bookmaker=book, red_odds=red, blue_odds=blue,
                              red_implied_prob=0.5, blue_implied_prob=0.5, captured_at=at))


def _direct(s, fid, book, key, american, at=NOW):
    from app.models.ufc import UFCBookMarketHistory
    s.add(UFCBookMarketHistory(id=next(_ids), fight_id=fid, book=book, external_event_id="e", external_market_id=f"m{key}",
                               external_selection_id=f"s{key}", market_type="ml", market_name="ML",
                               selection="x", market_key=key, american=american, captured_at=at))


def _odds(db, fid=10):
    from app.routers.ufc import _build_upcoming
    fights = [f for ev in _build_upcoming(db) for f in ev["fights"]]
    return {o["bookmaker"]: o for o in next(f for f in fights if f["id"] == str(fid))["odds"]}


def test_upcoming_prices_a_fight_only_the_line_watcher_has(db):
    _hist(db, 10, "BFO:BetMGM", -150, 130)
    _hist(db, 10, "BFO:BetMGM", -160, 140, NOW + timedelta(hours=1))
    db.commit()
    o = _odds(db)
    assert (o["BetMGM"]["red_odds"], o["BetMGM"]["blue_odds"]) == (-160, 140)


def test_upcoming_prices_a_fight_only_the_direct_books_have(db):
    _direct(db, 10, "FanDuel", "moneyline_red", -200)
    _direct(db, 10, "FanDuel", "moneyline_blue", 170)
    _direct(db, 10, "Bovada", "moneyline_red", -190)           # one side only: not a price
    db.commit()
    o = _odds(db)
    assert set(o) == {"FanDuel"}
    assert (o["FanDuel"]["red_odds"], o["FanDuel"]["blue_odds"]) == (-200, 170)


def test_freshest_source_wins_per_book_and_exchanges_are_skipped(db):
    from app.models.ufc import UFCFightOdds
    db.add(UFCFightOdds(id=next(_ids), fight_id=10, bookmaker="BetMGM", red_odds=-120, blue_odds=100,
                        red_implied_prob=0.5, blue_implied_prob=0.5, updated_at=NOW - timedelta(days=1)))
    db.add(UFCFightOdds(id=next(_ids), fight_id=11, bookmaker="DraftKings", red_odds=-110, blue_odds=-110,
                        red_implied_prob=0.5, blue_implied_prob=0.5, updated_at=NOW))
    _hist(db, 10, "BFO:BetMGM", -150, 130)
    _hist(db, 10, "BFO:Kalshi", -300, 280)
    db.commit()
    o = _odds(db)
    assert set(o) == {"BetMGM"} and o["BetMGM"]["red_odds"] == -150
    assert _odds(db, 11)["DraftKings"]["red_odds"] == -110      # table-only fights are unchanged
    assert _odds(db, 12) == {}
