"""Cross-check our upcoming cards against ESPN, so a broken ufcstats scrape cannot hide.

ufcstats is the only writer of ufc_events / ufc_fights. When it silently stopped parsing
(Nov 2026: changed browser challenge, then a site rebuild) the jobs stayed green for three
weeks while cards filled up everywhere else. ESPN's public scoreboard API (no key, no bot
check) lists every booked bout, so comparing bout counts per upcoming card is a cheap alarm.
It writes nothing.

    https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard
        leagues[0].calendar  -> upcoming cards: label, startDate (UTC)
        ?dates=YYYYMMDD-YYYYMMDD -> events[].competitions = the bouts on that card

Cards are matched by date: ESPN's startDate is the main card in UTC, so a Saturday-night
card in Las Vegas shows up on Sunday; anything within a day of our event date matches.

    python -m app.services.ufc.espn_schedule     # exit 1 if a card is short
"""

from __future__ import annotations

import datetime as dt
import logging
import sys

import httpx

from app.database import SessionLocal
from app.models.ufc import UFCEvent, UFCFight

log = logging.getLogger(__name__)

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
HORIZON_DAYS = 21  # cards further out are booked at different paces on each site
MAX_SHORTFALL = 1  # bouts ESPN may list beyond ours before it counts as a miss


def espn_cards(client: httpx.Client, horizon_days: int = HORIZON_DAYS) -> list[dict]:
    """[{name, date, bouts}] for every ESPN card starting within the horizon."""
    cal = client.get(SCOREBOARD).raise_for_status().json()["leagues"][0].get("calendar", [])
    today = dt.datetime.now(dt.timezone.utc).date()
    cards = []
    for entry in cal:
        start = dt.datetime.fromisoformat(entry["startDate"].replace("Z", "+00:00")).date()
        if not today <= start <= today + dt.timedelta(days=horizon_days):
            continue
        lo, hi = start - dt.timedelta(days=1), start + dt.timedelta(days=1)
        data = client.get(SCOREBOARD, params={"dates": f"{lo:%Y%m%d}-{hi:%Y%m%d}"}).raise_for_status().json()
        for ev in data.get("events", []):
            if ev.get("name") == entry.get("label"):
                cards.append({"name": ev["name"], "date": start, "bouts": len(ev.get("competitions", []))})
    return cards


def short_cards(db, cards: list[dict]) -> list[str]:
    """Problems found: ESPN cards we don't have, or that hold more bouts than ours."""
    problems = []
    for card in cards:
        ours = (
            db.query(UFCEvent)
            .filter(UFCEvent.date.between(card["date"] - dt.timedelta(days=1), card["date"]))
            .all()
        )
        if not ours:
            problems.append(f"{card['name']} ({card['date']}): not in ufc_events, ESPN has {card['bouts']} bouts")
            continue
        n = db.query(UFCFight).filter(UFCFight.event_id.in_([e.id for e in ours])).count()
        if card["bouts"] - n > MAX_SHORTFALL:
            problems.append(f"{card['name']} ({card['date']}): {n} bouts stored, ESPN has {card['bouts']}")
    return problems


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with httpx.Client(timeout=30.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
        cards = espn_cards(client)
    db = SessionLocal()
    try:
        problems = short_cards(db, cards)
    finally:
        db.close()
    log.info(f"Checked {len(cards)} ESPN cards in the next {HORIZON_DAYS} days")
    for p in problems:
        log.error(f"  {p}")
    if problems:
        log.error("Upcoming cards are behind ESPN: the ufcstats scrape is likely failing")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
