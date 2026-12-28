"""Current moneylines per fight, from every source the picks price a fight from.

`ufc_fight_odds` (The Odds API) is only one of them: the line watcher writes `BFO:<book>` rows to
`ufc_fight_odds_history` and the direct scrapers (FanDuel, Bovada, BetRivers, Pinnacle) write
`moneyline_red` / `moneyline_blue` rows to `ufc_book_market_history`. A fight only those two have
priced still has a line, so the pages read it here rather than from `ufc_fight_odds` alone.
"""
from __future__ import annotations

from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from app.services.ufc.picks_v2 import _DIRECT_COLS, EXCHANGE_BOOKS, _has_table


def _is_exchange(book: str | None) -> bool:
    return any(x in (book or "").lower() for x in EXCHANGE_BOOKS)


def _naive(t):
    return t.replace(tzinfo=None) if t is not None and t.tzinfo else t


def current_moneylines(db: Session, fight_ids) -> dict[int, list[dict]]:
    """{fight_id: [{bookmaker, red_odds, blue_odds, updated_at, red_implied_prob, blue_implied_prob}]}.

    One entry per sportsbook, from whichever source priced it most recently. Exchanges and
    rows missing either corner are skipped. The implied probs are the stored ones where the
    price came from `ufc_fight_odds`, else None. Three queries however many fights.
    """
    from app.models.ufc import UFCBookMarketHistory as D
    from app.models.ufc import UFCFightOdds, UFCFightOddsHistory as H

    ids = list(fight_ids)
    if not ids:
        return {}
    # (fight_id, book.lower()) -> (captured, entry)
    best: dict = {}

    def offer(fid, book, red, blue, at, red_p=None, blue_p=None):
        if not book or _is_exchange(book) or not (red and blue):
            return
        at = _naive(at)
        key = (fid, book.lower())
        cur = best.get(key)
        if cur is None or (at is not None and (cur[0] is None or at > cur[0])):
            best[key] = (at, {"bookmaker": book, "red_odds": red, "blue_odds": blue,
                              "updated_at": at, "red_implied_prob": red_p, "blue_implied_prob": blue_p})

    for o in db.query(UFCFightOdds).filter(UFCFightOdds.fight_id.in_(ids)).all():
        offer(o.fight_id, o.bookmaker, o.red_odds, o.blue_odds, o.updated_at,
              o.red_implied_prob, o.blue_implied_prob)

    # Latest snapshot per (fight, book): the history is append-only and long.
    newest = (db.query(H.fight_id.label("f"), H.bookmaker.label("b"), func.max(H.captured_at).label("t"))
              .filter(H.fight_id.in_(ids), H.bookmaker.like("BFO:%"))
              .group_by(H.fight_id, H.bookmaker).subquery())
    for h in (db.query(H).join(newest, and_(H.fight_id == newest.c.f, H.bookmaker == newest.c.b,
                                            H.captured_at == newest.c.t)).all()):
        offer(h.fight_id, h.bookmaker.removeprefix("BFO:"), h.red_odds, h.blue_odds, h.captured_at)

    # Direct books: latest price of each corner; a book counts once both are live.
    if _has_table(D):
        sel = (D.fight_id, D.book, D.external_market_id, D.external_selection_id, D.market_key)
        newest = (db.query(*sel, func.max(D.captured_at).label("t"))
                  .filter(D.fight_id.in_(ids), D.market_key.in_(("moneyline_red", "moneyline_blue")))
                  .group_by(*sel).subquery())
        cols = _DIRECT_COLS(D)
        rows = (db.query(*cols).join(newest, and_(
            D.fight_id == newest.c.fight_id, D.book == newest.c.book,
            D.external_market_id == newest.c.external_market_id,
            D.external_selection_id == newest.c.external_selection_id,
            D.market_key == newest.c.market_key, D.captured_at == newest.c.t))
            .order_by(D.captured_at).all())
        sides: dict = {}
        for r in rows:
            if r.american is not None:
                sides.setdefault((r.fight_id, r.book), {})[r.market_key] = (r.american, r.captured_at)
        for (fid, book), s in sides.items():
            if "moneyline_red" in s and "moneyline_blue" in s:
                offer(fid, book, s["moneyline_red"][0], s["moneyline_blue"][0],
                      max(s["moneyline_red"][1], s["moneyline_blue"][1]))

    out: dict[int, list] = {}
    for (fid, _), (_, entry) in sorted(best.items(), key=lambda kv: kv[0][1]):
        out.setdefault(fid, []).append(entry)
    return out
