import json

import datetime as dt

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse, Response
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session, aliased, joinedload

from app.database import get_db
from app.services import response_cache
from app.services.response_cache import with_session
from app.services.ufc.style_habits import STYLE_FEATURES
from app.models.ufc import (
    UFCEvent, UFCFight, UFCFighter, UFCFighterCareerStats, UFCFighterSimilarity, UFCFighterStyle,
    UFCStyleFamily,
    UFCFightOdds, UFCMethodOdds,
    UFCFightPrediction, UFCFightPreview, UFCMethodPrediction, UFCFightShapValue, UFCFightStats,
    UFCRankingHistory, METHOD_JOINT_COLS,
)
from app.schemas.ufc import (
    UFCEventDetailResponse,
    UFCRankHistoryPoint,
    UFCEventResponse,
    UFCFighterCareerStatsResponse,
    UFCFightDetailResponse,
    UFCFightResponse,
    UFCFighterResponse,
    UFCFightStatsResponse,
    UFCSimilarFighterResponse,
)

from app.services.ufc.current_odds import current_moneylines  # noqa: E402

router = APIRouter(prefix="/ufc", tags=["ufc"])


def _method_payload(mp) -> dict:
    """Method prediction for the API: marginals plus the winner x method grid (method_v2;
    the grid keys are None for rows written by the legacy model)."""
    return {
        "predicted_method": mp.predicted_method,
        "confidence": mp.confidence,
        "ko_prob": mp.ko_prob,
        "sub_prob": mp.sub_prob,
        "dec_prob": mp.dec_prob,
        **{c: getattr(mp, c, None) for c in METHOD_JOINT_COLS},
    }

# Server-side cache lifetimes (seconds) for the views that are slow to build — see
# app/services/response_cache.py. Past the TTL the old answer is still served while a
# background refresh runs, so these bound staleness, not latency.
UPCOMING_TTL = 5 * 60
RANKINGS_TTL = 10 * 60
PREVIEWS_TTL = 10 * 60
FIGHT_TTL = 5 * 60


# --- Fighters ---

@router.get("/fighters", response_model=list[UFCFighterResponse])
def list_fighters(
    weight_class: str | None = None,
    search: str | None = None,
    limit: int = Query(default=50, le=500),
    offset: int = 0,
    db: Session = Depends(get_db),
):
    query = db.query(UFCFighter)
    if search:
        query = query.filter(
            (UFCFighter.first_name.ilike(f"%{search}%"))
            | (UFCFighter.last_name.ilike(f"%{search}%"))
            | (UFCFighter.nickname.ilike(f"%{search}%"))
        )
    return query.order_by(UFCFighter.last_name).offset(offset).limit(limit).all()


@router.get("/fighters/{fighter_id}", response_model=UFCFighterResponse)
def get_fighter(fighter_id: int, db: Session = Depends(get_db)):
    fighter = db.get(UFCFighter, fighter_id)
    if not fighter:
        raise HTTPException(status_code=404, detail="Fighter not found")
    return fighter


@router.get("/article-media/{media_id}")
def get_article_media(media_id: int, db: Session = Depends(get_db)):
    """A picture embedded in an article body (```chin-image``` block)."""
    from app.models.ufc import UFCArticleMedia

    row = db.query(UFCArticleMedia.image, UFCArticleMedia.content_type).filter(UFCArticleMedia.id == media_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="No such picture")
    return Response(content=row[0], media_type=row[1] or "image/jpeg",
                    headers={"Cache-Control": "public, max-age=604800"})


@router.get("/fights/{fight_id}/article-media")
def get_fight_article_media(fight_id: int, db: Session = Depends(get_db)):
    """Framing for every picture an article embeds, keyed by id."""
    from app.models.ufc import UFCArticleMedia

    return {str(m.id): {"focal_x": m.focal_x, "focal_y": m.focal_y, "width": m.width, "height": m.height}
            for m in db.query(UFCArticleMedia).filter(UFCArticleMedia.fight_id == fight_id)}


@router.get("/fights/{fight_id}/article-image")
def get_article_image(fight_id: int, db: Session = Depends(get_db)):
    """A fight article's artwork (ufc_article_images, services/ufc/article_images.py).
    The URL carries ?v=<fetched_at> from the payloads that link it, so a re-pick is a
    new URL and the long cache is safe."""
    from app.models.ufc import UFCArticleImage

    row = (db.query(UFCArticleImage.image, UFCArticleImage.content_type)
           .filter(UFCArticleImage.fight_id == fight_id).first())
    if not row:
        raise HTTPException(status_code=404, detail="No article image")
    return Response(content=row[0], media_type=row[1] or "image/jpeg",
                    headers={"Cache-Control": "public, max-age=604800"})


@router.get("/fighters/{fighter_id}/image")
def get_fighter_image(fighter_id: int, pose: str | None = None, db: Session = Depends(get_db)):
    """Serve a fighter's headshot.

    Cached bytes when scripts/cache_fighter_images.py has stored them, otherwise a
    redirect to the source URL. One URL works either way, so callers do not have to know
    whether the cache has been populated — and when a UFC.com `?itok=` signature
    eventually expires, the cached copy is what keeps the portrait alive.

    `?pose=right` serves the right-facing portrait (services/ufc/fighter_poses.py) when
    one is stored, and otherwise falls back to exactly the default portrait.
    """
    if pose == "right":
        right = (
            db.query(UFCFighter.image_right_data, UFCFighter.image_right_mime)
            .filter(UFCFighter.id == fighter_id)
            .first()
        )
        if right and right[0]:
            return Response(
                content=right[0],
                media_type=right[1] or "image/png",
                headers={
                    "Cache-Control": "public, max-age=604800",
                    "ETag": f'W/"{fighter_id}-right-{len(right[0])}"',
                },
            )
    row = (
        db.query(UFCFighter.image_data, UFCFighter.image_mime, UFCFighter.image_url)
        .filter(UFCFighter.id == fighter_id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Fighter not found")

    image_data, image_mime, image_url = row
    if image_data:
        return Response(
            content=image_data,
            media_type=image_mime or "image/png",
            headers={
                # Immutable in practice: a new portrait arrives as a new URL, and the
                # cache is refreshed by an explicit script run.
                "Cache-Control": "public, max-age=604800",
                "ETag": f'W/"{fighter_id}-{len(image_data)}"',
            },
        )
    if image_url:
        return RedirectResponse(image_url, status_code=302)
    raise HTTPException(status_code=404, detail="No image for fighter")


@router.get("/fighters/{fighter_id}/fights", response_model=list[UFCFightResponse])
def get_fighter_fights(fighter_id: int, db: Session = Depends(get_db)):
    return (
        db.query(UFCFight)
        .filter((UFCFight.red_fighter_id == fighter_id) | (UFCFight.blue_fighter_id == fighter_id))
        .order_by(UFCFight.id.desc())
        .all()
    )


@router.get("/fighters/{fighter_id}/stats", response_model=list[UFCFightStatsResponse])
def get_fighter_stats(fighter_id: int, db: Session = Depends(get_db)):
    return db.query(UFCFightStats).filter(UFCFightStats.fighter_id == fighter_id).all()


@router.get("/fighters/{fighter_id}/external-fights")
def get_fighter_external_fights(fighter_id: int):
    """Pro bouts outside the UFC (Sherdog), newest first; [] for an unlinked fighter."""
    from app.services.ufc.pro_record import external_fights
    return response_cache.cached(
        f"external-fights:{fighter_id}", with_session(external_fights, fighter_id), RANKINGS_TTL,
    )


@router.get("/fighters/{fighter_id}/decision-luck")
def get_fighter_decision_luck(fighter_id: int):
    """Decisions deserved (deserve to win) against decisions won, per fight and in total."""
    from app.services.ufc.decision_luck import decision_luck
    return response_cache.cached(
        f"decision-luck:{fighter_id}", with_session(decision_luck, fighter_id), RANKINGS_TTL,
    )


@router.get("/fighters/{fighter_id}/rank-history", response_model=list[UFCRankHistoryPoint])
def get_fighter_rank_history(fighter_id: int, db: Session = Depends(get_db)):
    """Divisional rank after each of this fighter's bouts.

    Reads the precomputed `ufc_ranking_history` table — see
    `app.services.ufc.rank_history_backfill` for why this cannot be computed per
    request. Returns [] if the backfill has not been run.

    Each of the fighter's bout dates is matched to the ranking published on or
    immediately after it, which is the standing that bout produced.
    """
    history = (
        db.query(UFCRankingHistory)
        .filter(UFCRankingHistory.fighter_id == fighter_id)
        .order_by(UFCRankingHistory.as_of)
        .all()
    )
    if not history:
        return []

    fights = (
        db.query(UFCFight)
        .filter(
            (UFCFight.red_fighter_id == fighter_id) | (UFCFight.blue_fighter_id == fighter_id)
        )
        .filter(UFCFight.date.isnot(None))
        # Completed bouts only. A scheduled fight has no winner and no method, and the
        # backfill covers announced future event dates, so without this an upcoming
        # bout would plot a rank the fighter has not earned yet. Draws and no-contests
        # are kept — they happened, they just have no winner.
        .filter(UFCFight.date <= dt.date.today())
        .filter(UFCFight.winner_id.isnot(None) | UFCFight.method.isnot(None))
        .order_by(UFCFight.date)
        .all()
    )

    # A bout on date D produces the ranking stamped D (the publish for that event).
    # A fighter is ranked in their division AND in p4p on the same date; the
    # divisional row is the one meant by "their rank", so p4p only acts as a
    # fallback for someone who somehow has no divisional row.
    by_date: dict = {}
    for h in history:
        is_p4p = h.weight_class.startswith("p4p")
        existing = by_date.get(h.as_of)
        if existing is None or (existing.weight_class.startswith("p4p") and not is_p4p):
            by_date[h.as_of] = h
    out: list[UFCRankHistoryPoint] = []
    for f in fights:
        h = by_date.get(f.date)
        if h is None:
            continue
        opponent = f.blue_fighter_id if f.red_fighter_id == fighter_id else f.red_fighter_id
        out.append(UFCRankHistoryPoint(
            as_of=h.as_of,
            weight_class=h.weight_class,
            rank=h.rank,
            score=h.score,
            total_ranked=h.total_ranked,
            fight_id=str(f.id),
            opponent_id=str(opponent) if opponent else None,
            won=(f.winner_id == fighter_id) if f.winner_id else None,
        ))
    return out


@router.get("/fighters/{fighter_id}/career-stats", response_model=UFCFighterCareerStatsResponse)
def get_fighter_career_stats(fighter_id: int, db: Session = Depends(get_db)):
    stats = db.query(UFCFighterCareerStats).filter(
        UFCFighterCareerStats.fighter_id == fighter_id
    ).first()
    if not stats:
        raise HTTPException(status_code=404, detail="Career stats not found for this fighter")
    return stats


@router.get("/fighters/{fighter_id}/similar", response_model=list[UFCSimilarFighterResponse])
def get_similar_fighters(
    fighter_id: int,
    limit: int = Query(default=10, le=20),
    same_division_only: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """Stylistic comparables, nearest first.

    Cross-division by default: the features are within-division percentiles, so a
    flyweight and a heavyweight are directly comparable and the cross-division analogue
    is usually the more interesting answer. `same_division_only` narrows it without a
    second round trip because `same_division` is denormalised onto the row.

    Empty list rather than 404 when a fighter has no comparables — that is the normal
    state for anyone below the eligibility floor (3 decided fights / 10 rounds), not an
    error, and the panel just does not render.
    """
    rows = (
        db.query(UFCFighterSimilarity, UFCFighter)
        .join(UFCFighter, UFCFighter.id == UFCFighterSimilarity.similar_fighter_id)
        .filter(UFCFighterSimilarity.fighter_id == fighter_id)
    )
    if same_division_only:
        rows = rows.filter(UFCFighterSimilarity.same_division.is_(True))

    out = []
    for sim, fighter in rows.order_by(UFCFighterSimilarity.rank).limit(limit).all():
        try:
            drivers = json.loads(sim.top_drivers or "[]")
        except (TypeError, ValueError):
            drivers = []
        out.append(UFCSimilarFighterResponse(
            id=fighter.id,
            first_name=fighter.first_name,
            last_name=fighter.last_name,
            nickname=fighter.nickname,
            image_url=fighter.image_url,
            country_code=fighter.country_code,
            wins=fighter.wins,
            losses=fighter.losses,
            draws=fighter.draws,
            rank=sim.rank,
            similarity=sim.similarity,
            same_division=sim.same_division,
            top_drivers=drivers,
            previous_rank=sim.previous_rank,
        ))
    return out


# --- Fighter Styles page ---
# Families, map, lineage and trait profiles from ufc_fighter_style / ufc_style_families,
# written by style_page_service after every event. Ids are strings: JS loses precision
# past 2**53 and some fighter ids are larger.

#: Comps returned with a fighter's style detail (the similarity table stores 20).
STYLE_COMPS = 12
#: Comps shipped inline with every fighter in the /styles overview, so the map can switch
#: fighters with no request (ids + scores only; names and photos are in the same payload).
STYLE_OVERVIEW_COMPS = 5
#: The habit columns the style vector is built from, as shipped in the overview.
STYLE_HABIT_KEYS = STYLE_FEATURES


def _style_row(style, fighter, with_profile: bool = False) -> dict:
    row = {
        "id": str(fighter.id),
        "name": f"{fighter.first_name} {fighter.last_name}".strip(),
        "nickname": fighter.nickname,
        "image_url": fighter.image_url,
        "country_code": fighter.country_code,
        "record": f"{fighter.wins or 0}-{fighter.losses or 0}-{fighter.draws or 0}",
        # Bio for the Style Map's fighter card, as on the profile page.
        "height": fighter.height, "weight": fighter.weight, "reach": fighter.reach,
        "leg_reach": fighter.leg_reach, "stance": fighter.stance, "fighting_style": fighter.fighting_style,
        "dob": fighter.dob.isoformat() if fighter.dob else None,
        "octagon_debut": fighter.octagon_debut.isoformat() if fighter.octagon_debut else None,
        "birthplace": fighter.birthplace, "trains_at": fighter.trains_at,
        "division": style.division,
        "family": style.family,
        "x": style.x,
        "y": style.y,
        "first_year": style.first_year,
        "last_year": style.last_year,
        "prime_year": style.prime_year,
        "active": style.active,
        "quality": style.quality,
        "notable": style.notable,
        "ancestors": [{**a, "id": str(a["id"])} for a in json.loads(style.ancestors or "[]")],
        "notable_ancestors": [{**a, "id": str(a["id"])} for a in json.loads(style.notable_ancestors or "[]")],
    }
    profile = json.loads(style.profile or "{}")
    # The family blend is stored inside the profile JSON (style_page_service); lift it out.
    # Rows written before v5 have none: a blend of one, the family itself.
    row["blend"] = profile.pop("_blend", None) or [{"family": style.family, "share": 1.0}]
    if with_profile:
        row["profile"] = profile
    else:
        # Habit percentiles only, in STYLE_HABIT_KEYS order: enough for the map's area lens
        # to average whatever region it covers, without shipping every full profile.
        row["habits"] = [None if profile.get(k) is None else round(profile[k]) for k in STYLE_HABIT_KEYS]
    return row


def _families(db: Session, with_profile: bool = True) -> list[dict]:
    out = []
    for f in db.query(UFCStyleFamily).order_by(UFCStyleFamily.id):
        row = {"id": f.id, "name": f.name, "blurb": f.blurb, "traits": json.loads(f.traits),
               "n_fighters": f.n_fighters}
        if with_profile:
            row["profile"] = json.loads(f.profile)
        out.append(row)
    return out


def _build_styles(db: Session) -> dict:
    families = db.query(UFCStyleFamily).order_by(UFCStyleFamily.id).all()
    rows = (
        db.query(UFCFighterStyle, UFCFighter)
        .join(UFCFighter, UFCFighter.id == UFCFighterStyle.fighter_id)
        .all()
    )
    computed = max((s.computed_at for s, _ in rows if s.computed_at), default=None)
    comps: dict[int, list[dict]] = {}
    for sim in (db.query(UFCFighterSimilarity)
                .filter(UFCFighterSimilarity.rank <= STYLE_OVERVIEW_COMPS)
                .order_by(UFCFighterSimilarity.fighter_id, UFCFighterSimilarity.rank)):
        comps.setdefault(sim.fighter_id, []).append(
            {"id": str(sim.similar_fighter_id), "similarity": sim.similarity})
    # Completed UFC bouts and the latest one per fighter, for the bio card.
    n_fights: dict[int, int] = {}
    last_fight: dict[int, dt.date] = {}
    first_fight: dict[int, dt.date] = {}
    for red, blue, day in (db.query(UFCFight.red_fighter_id, UFCFight.blue_fighter_id, UFCFight.date)
                           .filter(UFCFight.method.isnot(None))):
        for fid in (red, blue):
            if fid is None:
                continue
            n_fights[fid] = n_fights.get(fid, 0) + 1
            if day and (fid not in last_fight or day > last_fight[fid]):
                last_fight[fid] = day
            if day and (fid not in first_fight or day < first_fight[fid]):
                first_fight[fid] = day
    return {
        "version": families[0].map_version if families else None,
        "computed_at": computed.isoformat() if computed else None,
        "habit_keys": STYLE_HABIT_KEYS,
        "families": _families(db),
        "fighters": [{**_style_row(s, f), "comps": comps.get(f.id, []), "ufc_fights": n_fights.get(f.id),
                      "last_fight": last_fight[f.id].isoformat() if f.id in last_fight else None,
                      "first_fight": first_fight[f.id].isoformat() if f.id in first_fight else None}
                     for s, f in rows],
    }


@router.get("/styles")
def get_styles():
    """Every style-eligible fighter's family, map position and lineage, plus the families.

    Profiles are left off (37 numbers x ~1,500 fighters); the per-fighter route has them.
    """
    return response_cache.cached("styles", with_session(_build_styles), RANKINGS_TTL)


#: Generations of ancestors resolved for a fighter's lineage (as LineageView draws).
LINEAGE_GENERATIONS = 2
#: Heirs returned: later fighters who list this one among their ancestors.
N_HEIRS = 8


def _lineage(db: Session, fighter_id: int) -> dict:
    """A fighter's ancestors two generations up and their heirs, with names resolved.

    Ancestors are stored per fighter (style_page_service.ancestors); heirs are not, so they
    come from scanning every fighter's ancestor lists for this id.
    """
    links: dict[int, dict[str, list[dict]]] = {}
    for fid, anc, notable in db.query(UFCFighterStyle.fighter_id, UFCFighterStyle.ancestors,
                                      UFCFighterStyle.notable_ancestors):
        links[fid] = {"ancestors": json.loads(anc or "[]"), "notable_ancestors": json.loads(notable or "[]")}
    if fighter_id not in links:
        return {"nodes": [], "heirs": [], "notable_heirs": []}

    wanted: set[int] = set()
    for key in ("ancestors", "notable_ancestors"):
        frontier = [fighter_id]
        for _ in range(LINEAGE_GENERATIONS):
            nxt = [int(a["id"]) for f in frontier for a in links.get(f, {}).get(key, [])]
            wanted.update(nxt)
            frontier = nxt

    def heirs(key: str) -> list[dict]:
        hits = [{"id": fid, "sim": a["sim"]} for fid, l in links.items() for a in l[key]
                if int(a["id"]) == fighter_id]
        return sorted(hits, key=lambda h: -h["sim"])[:N_HEIRS]

    out_heirs, out_notable = heirs("ancestors"), heirs("notable_ancestors")
    wanted.update(h["id"] for h in out_heirs + out_notable)
    wanted.discard(fighter_id)
    rows = (db.query(UFCFighterStyle, UFCFighter)
            .join(UFCFighter, UFCFighter.id == UFCFighterStyle.fighter_id)
            .filter(UFCFighterStyle.fighter_id.in_(wanted)).all()) if wanted else []
    as_ids = lambda hs: [{"id": str(h["id"]), "sim": h["sim"]} for h in hs]  # noqa: E731
    return {
        "nodes": [_style_row(s, f) for s, f in rows],
        "heirs": as_ids(out_heirs),
        "notable_heirs": as_ids(out_notable),
    }


def _build_style_detail(db: Session, fighter_id: int) -> dict:
    hit = (
        db.query(UFCFighterStyle, UFCFighter)
        .join(UFCFighter, UFCFighter.id == UFCFighterStyle.fighter_id)
        .filter(UFCFighterStyle.fighter_id == fighter_id)
        .first()
    )
    if hit is None:
        raise HTTPException(status_code=404, detail="No style profile for this fighter")
    comps = (
        db.query(UFCFighterSimilarity, UFCFighterStyle, UFCFighter)
        .join(UFCFighterStyle, UFCFighterStyle.fighter_id == UFCFighterSimilarity.similar_fighter_id)
        .join(UFCFighter, UFCFighter.id == UFCFighterSimilarity.similar_fighter_id)
        .filter(UFCFighterSimilarity.fighter_id == fighter_id)
        .order_by(UFCFighterSimilarity.rank)
        .limit(STYLE_COMPS)
        .all()
    )
    return {
        "fighter": _style_row(*hit, with_profile=True),
        "families": _families(db, with_profile=False),
        "lineage": _lineage(db, fighter_id),
        # Comps come from the similarity table — the same list the profile page serves —
        # so the two pages never disagree about who a fighter's comparables are.
        "comps": [
            {**_style_row(style, fighter, with_profile=True),
             "similarity": sim.similarity,
             "top_drivers": json.loads(sim.top_drivers or "[]")}
            for sim, style, fighter in comps
        ],
    }


@router.get("/styles/fighters/{fighter_id}")
def get_style_detail(fighter_id: int):
    """One fighter's trait profile and their comps with profiles, for the explorer."""
    return response_cache.cached(
        f"styles:{fighter_id}", with_session(_build_style_detail, fighter_id), RANKINGS_TTL,
    )


@router.get("/career-stats", response_model=list[UFCFighterCareerStatsResponse])
def list_career_stats(
    limit: int = Query(default=500, le=2000),
    offset: int = 0,
    fighter_ids: str | None = Query(default=None, description="Comma-separated fighter ids"),
    db: Session = Depends(get_db),
):
    q = db.query(UFCFighterCareerStats)
    if fighter_ids:
        # One query for a whole division, so the Fighter Stats page needs a single
        # request instead of two per fighter.
        try:
            ids = [int(x) for x in fighter_ids.split(",") if x.strip()]
        except ValueError:
            raise HTTPException(status_code=422, detail="fighter_ids must be comma-separated integers")
        q = q.filter(UFCFighterCareerStats.fighter_id.in_(ids))
    return (
        q.order_by(UFCFighterCareerStats.fighter_id)
        .offset(offset)
        .limit(limit)
        .all()
    )


# --- Events ---

# A bout has been fought once it has a winner or a method: ufcstats leaves winner_id null
# on draws and no-contests, so winner_id alone kept those on Upcoming forever.
_FOUGHT = or_(UFCFight.winner_id.isnot(None), func.coalesce(UFCFight.method, "") != "")
_UNFOUGHT = and_(UFCFight.winner_id.is_(None), func.coalesce(UFCFight.method, "") == "")

@router.get("/events", response_model=list[UFCEventResponse])
def list_events(
    # 2000 covers the whole UFC history (~1,300 cards) in one request, which is what the
    # Events page lists and searches client-side.
    limit: int = Query(default=50, le=2000),
    offset: int = 0,
    ufc_only: bool = Query(default=True),
    # Only cards with results in: the Events page, so a card moves there from Upcoming
    # once it is scored rather than at midnight on fight day.
    completed: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    from sqlalchemy import exists
    query = db.query(UFCEvent)
    if completed:
        query = query.filter(exists().where(UFCFight.event_id == UFCEvent.id, _FOUGHT))
    elif ufc_only:
        # Filter to events that have fights (excludes stub events from fighter profile scraping)
        query = query.filter(
            exists().where(UFCFight.event_id == UFCEvent.id)
        )
    return query.order_by(UFCEvent.date.desc()).offset(offset).limit(limit).all()


@router.get("/events/{event_id}", response_model=UFCEventResponse)
def get_event(event_id: int, db: Session = Depends(get_db)):
    event = db.get(UFCEvent, event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.get("/events/{event_id}/fights", response_model=list[UFCFightResponse])
def get_event_fights(event_id: int, db: Session = Depends(get_db)):
    return db.query(UFCFight).filter(UFCFight.event_id == event_id).all()


#: Whether ufc_deserve_to_win exists, checked once per process: the catalog lookup is a
#: remote round trip (~1s added to every card load when it ran per request).
_DTW_TABLE: bool | None = None


def _deserve_to_win_by_fight(db: Session, fight_ids: list[int]) -> dict[int, dict]:
    """Card-level deserve-to-win: the headline split per fight, newest model version
    first. One query for the card, where the fight page's full payload is one per fight.
    Absent table (a scratch DB the scorer never ran on) means no meter, not an error."""
    global _DTW_TABLE
    from sqlalchemy import inspect as sa_inspect

    from app.models.ufc import UFCDeserveToWin

    t = UFCDeserveToWin.__table__
    if _DTW_TABLE is None:
        _DTW_TABLE = sa_inspect(db.get_bind()).has_table(t.name, schema=t.schema)
    if not fight_ids or not _DTW_TABLE:
        return {}
    out: dict[int, dict] = {}
    for r in (
        db.query(UFCDeserveToWin)
        .filter(UFCDeserveToWin.fight_id.in_(fight_ids))
        .order_by(UFCDeserveToWin.created_at.desc())
        .all()
    ):
        if r.fight_id in out:
            continue
        out[r.fight_id] = {
            "p_red": r.p_red, "p_draw": r.p_draw, "p_blue": r.p_blue,
            "n_sims": r.n_sims, "extrapolated": r.extrapolated,
            "rounds_observed": r.rounds_observed, "rounds_scheduled": r.rounds_scheduled,
            "official_outcome": r.official_outcome, "robbery_score": r.robbery_score,
        }
    return out


@router.get("/events/{event_id}/detail", response_model=UFCEventDetailResponse)
def get_event_detail(event_id: int, db: Session = Depends(get_db)):
    event = (
        db.query(UFCEvent)
        .filter(UFCEvent.id == event_id)
        .first()
    )
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    fights = (
        db.query(UFCFight)
        .options(
            joinedload(UFCFight.red_fighter),
            joinedload(UFCFight.blue_fighter),
            joinedload(UFCFight.winner),
        )
        .filter(UFCFight.event_id == event_id)
        .order_by(UFCFight.card_position.is_(None), UFCFight.card_position, UFCFight.id)
        .all()
    )
    fight_ids = [f.id for f in fights]
    # Whole-fight totals only (round_number 0). Joining every round's row onto the
    # fights query multiplied a ~200-column result to ~570 rows a card (~10s against
    # the remote DB, ~1MB of JSON), and no caller reads the per-round rows.
    totals: dict[int, list] = {}
    if fight_ids:
        for s in (
            db.query(UFCFightStats)
            .filter(UFCFightStats.fight_id.in_(fight_ids), UFCFightStats.round_number == 0)
            .all()
        ):
            totals.setdefault(s.fight_id, []).append(s)
    deserve = _deserve_to_win_by_fight(db, fight_ids)
    from app.routers.ufc_highlights import excitement_by_fight
    excite = excitement_by_fight(db, fight_ids)
    # Attach consensus odds (first bookmaker found) to each fight
    odds_rows = db.query(UFCFightOdds).filter(UFCFightOdds.fight_id.in_(fight_ids)).all() if fight_ids else []
    odds_map = {}
    for o in odds_rows:
        if o.fight_id not in odds_map:  # keep first (consensus/primary)
            odds_map[o.fight_id] = o

    fight_dicts = []
    for f in fights:
        fd = {
            "id": f.id, "ufcstats_id": f.ufcstats_id, "date": f.date,
            "event_id": f.event_id, "red_fighter_id": f.red_fighter_id,
            "blue_fighter_id": f.blue_fighter_id, "winner_id": f.winner_id,
            "red_result": f.red_result, "blue_result": f.blue_result,
            "weight_class": f.weight_class, "method": f.method,
            "finish_round": f.finish_round, "finish_time": f.finish_time,
            "details": f.details, "referee": f.referee,
            "created_at": f.created_at, "updated_at": f.updated_at,
            "red_fighter": f.red_fighter, "blue_fighter": f.blue_fighter,
            "winner": f.winner, "stats": totals.get(f.id, []),
            "deserve_to_win": deserve.get(f.id),
            "excitement": excite.get(f.id),
        }
        o = odds_map.get(f.id)
        if o:
            fd["red_odds"] = o.red_odds
            fd["blue_odds"] = o.blue_odds
        fight_dicts.append(fd)

    return {"id": event.id, "ufcstats_id": event.ufcstats_id, "name": event.name,
            "date": event.date, "location": event.location,
            "created_at": event.created_at, "fights": fight_dicts}


# --- Fights ---

@router.get("/fights", response_model=list[UFCFightResponse])
def list_fights(
    limit: int = Query(default=50, le=500),
    offset: int = 0,
    db: Session = Depends(get_db),
):
    return db.query(UFCFight).order_by(UFCFight.id.desc()).offset(offset).limit(limit).all()


@router.get("/fights/search")
def search_fights(
    q: str = Query(min_length=2, max_length=80),
    limit: int = Query(default=25, le=50),
    db: Session = Depends(get_db),
):
    """Completed fights whose two fighters match every word of `q`, newest first.

    Word-wise and order-free, so "holloway mcgregor" finds McGregor vs. Holloway. Every
    meeting is its own row: `meeting`/`meetings` number the pair's bouts by date, so a
    rematch reads as "2nd of 2" next to its event and date instead of a duplicate.
    Declared before /fights/{fight_id}, which would otherwise claim the path.
    """
    import re
    from datetime import date as _date

    tokens = [t for t in re.split(r"\s+", q.lower().replace(".", " ")) if t and t not in ("vs", "v")][:6]
    if not tokens:
        return []
    Red, Blue = aliased(UFCFighter), aliased(UFCFighter)
    query = (
        db.query(UFCFight, UFCEvent, Red, Blue)
        .join(UFCEvent, UFCFight.event_id == UFCEvent.id)
        .join(Red, UFCFight.red_fighter_id == Red.id)
        .join(Blue, UFCFight.blue_fighter_id == Blue.id)
        .filter(UFCEvent.date <= _date.today())
    )
    for t in tokens:
        like = f"%{t}%"
        query = query.filter(or_(
            Red.first_name.ilike(like), Red.last_name.ilike(like),
            Blue.first_name.ilike(like), Blue.last_name.ilike(like),
        ))
    rows = query.order_by(UFCEvent.date.desc(), UFCFight.id.desc()).limit(limit).all()
    if not rows:
        return []

    # Number each pair's meetings across ALL their bouts, not just the rows returned.
    pairs = {frozenset((f.red_fighter_id, f.blue_fighter_id)) for f, *_ in rows}
    ids = {i for p in pairs for i in p}
    history: dict[frozenset, list] = {}
    for fid, r, b, d in (
        db.query(UFCFight.id, UFCFight.red_fighter_id, UFCFight.blue_fighter_id, UFCFight.date)
        .filter(UFCFight.red_fighter_id.in_(ids), UFCFight.blue_fighter_id.in_(ids))
        .all()
    ):
        key = frozenset((r, b))
        if key in pairs:
            history.setdefault(key, []).append((d, fid))
    for v in history.values():
        v.sort()

    def side(f):
        return {"id": str(f.id), "first_name": f.first_name, "last_name": f.last_name,
                "country_code": f.country_code}

    out = []
    for f, e, red, blue in rows:
        bouts = history.get(frozenset((f.red_fighter_id, f.blue_fighter_id)), [(f.date, f.id)])
        order = [fid for _, fid in bouts]
        out.append({
            "id": str(f.id), "date": e.date.isoformat() if e.date else None,
            "event_id": str(e.id), "event_name": e.name,
            "weight_class": f.weight_class, "method": f.method, "finish_round": f.finish_round,
            "winner": "red" if f.winner_id == f.red_fighter_id else "blue" if f.winner_id == f.blue_fighter_id else None,
            "red": side(red), "blue": side(blue),
            "meeting": order.index(f.id) + 1 if f.id in order else 1, "meetings": len(order),
        })
    return out


@router.get("/fights/{fight_id}")
def get_fight(fight_id: int):
    # ~1.8s cold (odds, SHAP, stats, markets — a dozen remote round trips), and every
    # fight page and preview page opens with it.
    return response_cache.cached(
        f"fight:{fight_id}", with_session(_build_fight, fight_id), FIGHT_TTL,
    )


def _build_fight(db: Session, fight_id: int):
    fight = (
        db.query(UFCFight)
        .options(
            joinedload(UFCFight.red_fighter),
            joinedload(UFCFight.blue_fighter),
            joinedload(UFCFight.winner),
            joinedload(UFCFight.stats),
        )
        .filter(UFCFight.id == fight_id)
        .first()
    )
    if not fight:
        raise HTTPException(status_code=404, detail="Fight not found")

    # Add prediction
    pred = db.query(UFCFightPrediction).filter(UFCFightPrediction.fight_id == fight_id).first()
    # Add method prediction
    method_pred = db.query(UFCMethodPrediction).filter(UFCMethodPrediction.fight_id == fight_id).first()
    # Add odds (all bookmakers)
    odds_rows = current_moneylines(db, [fight_id]).get(fight_id, [])
    # Add SHAP values
    shap_rows = db.query(UFCFightShapValue).filter(UFCFightShapValue.fight_id == fight_id).order_by(UFCFightShapValue.abs_value.desc()).all()

    # Add event info
    event = db.query(UFCEvent).filter(UFCEvent.id == fight.event_id).first()

    result = UFCFightDetailResponse.model_validate(fight).model_dump()
    result["event"] = {
        "name": event.name,
        "date": str(event.date),
        "location": event.location,
        # Segment start times (ufc.com), for the article page's countdown.
        "main_card_at": _utc_iso(event.main_card_at),
        "prelims_at": _utc_iso(event.prelims_at),
    } if event else None
    result["prediction"] = {
        "predicted_winner": pred.predicted_winner,
        "confidence": pred.confidence,
        "red_prob": pred.red_prob,
        # The model's own probability with no odds in its inputs; red_prob is the market blend.
        "model_prob": pred.model_prob,
        # Venn-Abers calibration bounds. Stored since the model was calibrated but
        # never serialized, so the UI had no way to show how wide the interval is.
        "va_prob_low": pred.va_prob_low,
        "va_prob_high": pred.va_prob_high,
    } if pred else None
    result["method_prediction"] = _method_payload(method_pred) if method_pred else None
    result["odds"] = [{
        "bookmaker": o["bookmaker"],
        "red_odds": o["red_odds"],
        "blue_odds": o["blue_odds"],
        # Vig-inclusive implied probabilities, as scraped. The frontend used to
        # re-derive these from the American odds; they are stored, so serve them.
        # Null for a price read from the line watcher or a direct book (not stored there).
        "red_implied_prob": o["red_implied_prob"],
        "blue_implied_prob": o["blue_implied_prob"],
        "updated_at": o["updated_at"].isoformat() if o["updated_at"] else None,
    } for o in odds_rows]
    result["shap_values"] = [{
        "feature_name": s.feature_name,
        "shap_value": s.shap_value,
        "abs_value": s.abs_value,
        "feature_value": s.feature_value,
    } for s in shap_rows]

    # Add method odds (Bovada)
    method_odds_row = db.query(UFCMethodOdds).filter(UFCMethodOdds.fight_id == fight_id).first()
    result["method_odds"] = {
        "bookmaker": method_odds_row.bookmaker,
        "ko_odds": method_odds_row.ko_odds,
        "sub_odds": method_odds_row.sub_odds,
        "dec_odds": method_odds_row.dec_odds,
        "ko_prob": method_odds_row.ko_prob,
        "sub_prob": method_odds_row.sub_prob,
        "dec_prob": method_odds_row.dec_prob,
        "red_ko_odds": method_odds_row.red_ko_odds,
        "red_sub_odds": method_odds_row.red_sub_odds,
        "red_dec_odds": method_odds_row.red_dec_odds,
        "blue_ko_odds": method_odds_row.blue_ko_odds,
        "blue_sub_odds": method_odds_row.blue_sub_odds,
        "blue_dec_odds": method_odds_row.blue_dec_odds,
    } if method_odds_row else None

    # Add preview
    preview = db.query(UFCFightPreview).filter(UFCFightPreview.fight_id == fight_id).first()
    # Card order (0 = main event): the article page picks its layout from it.
    result["card_position"] = fight.card_position
    try:
        from app.models.ufc import UFCArticleImage
        img = (db.query(UFCArticleImage.focal_x, UFCArticleImage.focal_y, UFCArticleImage.fetched_at)
               .filter(UFCArticleImage.fight_id == fight.id).first())
        result["article_image"] = None if img is None else {
            "focal_x": img[0], "focal_y": img[1], "v": int(img[2].timestamp()) if img[2] else 0}
    except Exception:
        result["article_image"] = None
    result["preview"] = {
        "content": preview.content,
        "model_used": preview.model_used,
        # When this version was written: a rewrite keeps the row, so not created_at.
        "generated_at": (preview.updated_at or preview.created_at).isoformat()
        if (preview.updated_at or preview.created_at) else None,
    } if preview else None
    # Reigning undisputed champions among the two (services/ufc/champions), so the article
    # header can mark them "C" rather than with a rank.
    try:
        from app.services.ufc.champions import current_champions
        champs = set(current_champions(db).values())
        result["champions"] = {"red": fight.red_fighter_id in champs, "blue": fight.blue_fighter_id in champs}
    except Exception:
        result["champions"] = {"red": False, "blue": False}
    # Each fighter's style family (the Fighter Styles map), for the article's tale of the
    # tape. Either may be missing: not every fighter has enough bouts to be placed.
    try:
        rows = (db.query(UFCFighterStyle.fighter_id, UFCStyleFamily.name)
                .join(UFCStyleFamily, UFCStyleFamily.id == UFCFighterStyle.family)
                .filter(UFCFighterStyle.fighter_id.in_([fight.red_fighter_id, fight.blue_fighter_id])).all())
        fam = dict(rows)
        result["styles"] = {"red": fam.get(fight.red_fighter_id), "blue": fam.get(fight.blue_fighter_id)}
    except Exception:
        db.rollback()
        result["styles"] = {"red": None, "blue": None}
    if preview:
        # The newsroom's layout for the article page, and earlier meetings for its
        # "last time" block (services/ufc/newsroom).
        from app.services.ufc.newsroom import serving as newsroom
        result["preview"]["layout"] = newsroom.layouts(db, [fight.id]).get(fight.id)
        result["preview"]["meetings"] = newsroom.meetings(db, fight)

    # Prediction-market quotes (Kalshi, Polymarket). Served from the same call as the odds board
    # because the page already renders both side by side; a second request would only add a
    # render pass where the exchange rows pop in after the sportsbook ones.
    from app.services.ufc.prediction_markets.serving import consensus_prob, fight_payload
    result["prediction_markets"] = fight_payload(db, fight_id) or None
    result["market_consensus"] = consensus_prob(db, fight_id)

    # BestFightOdds prop markets (method, decision, rounds): latest de-vigged consensus with
    # the best / median real price, plus the line-watcher history for the movement chart.
    from app.services.ufc.prop_serving import prop_history, prop_markets
    result["prop_markets"] = prop_markets(db, fight_id) or None
    result["prop_history"] = prop_history(db, fight_id) or None

    # Fight-duration survival curve (rounds_v1), if served for this fight.
    from app.services.ufc.rounds_v1 import round_payload
    result["round_prediction"] = round_payload(db, fight_id)

    # Expected stats per corner (expected_stats_serving), if generated.
    from app.services.ufc.expected_stats_serving import expected_stats_payload
    result["expected_stats"] = expected_stats_payload(db, fight_id)

    # Post-fight review (grade, deserve-to-win, judges, line move) once the bout has a
    # result. `method` rather than winner_id so draws and no contests get one too.
    if fight.method or fight.winner_id:
        from app.services.ufc.fight_review import review_payload
        result["review"] = review_payload(db, fight, pred, method_pred)
    else:
        result["review"] = None

    from app.routers.ufc_highlights import excitement_by_fight
    result["excitement"] = excitement_by_fight(db, [fight.id]).get(fight.id)

    return result


@router.get("/news")
def list_news(limit: int = Query(default=30, le=100)):
    """Published news-desk stories, newest first (services/ufc/newsroom/desk)."""
    from app.services.ufc.newsroom.desk.serving import news_list
    return response_cache.cached(f"news:{limit}", with_session(news_list, limit), PREVIEWS_TTL)


@router.get("/news/{slug}")
def get_news_story(slug: str):
    from app.services.ufc.newsroom.desk.serving import news_story
    story = response_cache.cached(f"news-story:{slug}", with_session(news_story, slug), PREVIEWS_TTL)
    if story is None:
        raise HTTPException(status_code=404, detail="No such story")
    return story


@router.get("/news/{slug}/image")
def get_news_image(slug: str, db: Session = Depends(get_db)):
    from fastapi.responses import Response
    from app.services.ufc.newsroom.desk.serving import news_image
    data = news_image(db, slug)
    if not data:
        raise HTTPException(status_code=404, detail="No image")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@router.get("/previews")
def list_previews(
    limit: int = Query(default=60, le=200),
    offset: int = 0,
):
    """Every written preview as an index row — the list behind "See All Articles".

    Deliberately not the full article: the index only needs a headline and an
    opening line, and the bodies run to a few thousand words each. The reader
    follows the row to `/ufc/fights/{id}/preview`, which serves the whole piece
    from the fight payload that page already fetches.
    """
    return response_cache.cached(
        f"previews:{limit}:{offset}", with_session(_build_previews, limit, offset), PREVIEWS_TTL,
    )


def _build_previews(db: Session, limit: int, offset: int):
    red_f = aliased(UFCFighter)
    blue_f = aliased(UFCFighter)
    rows = (
        db.query(UFCFightPreview, UFCFight, UFCEvent, red_f, blue_f)
        .join(UFCFight, UFCFight.id == UFCFightPreview.fight_id)
        .outerjoin(UFCEvent, UFCEvent.id == UFCFight.event_id)
        .outerjoin(red_f, red_f.id == UFCFight.red_fighter_id)
        .outerjoin(blue_f, blue_f.id == UFCFight.blue_fighter_id)
        # Newest card first, and within a card the most recently written piece.
        .order_by(UFCFight.date.desc(), UFCFightPreview.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    def _headline_and_lede(content: str) -> tuple[str | None, str | None]:
        """First markdown heading, and the first paragraph that follows it."""
        headline = None
        lede = None
        for line in (content or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                if headline is None:
                    headline = stripped.lstrip("#").strip()
                continue
            if headline is not None or lede is None:
                # Skip table rows and list markers — they read as noise in a card.
                if stripped.startswith(("|", "-", "*", ">")):
                    continue
                lede = stripped
                break
        return headline, lede

    from app.models.ufc import UFCArticleImage

    images = {fid: (fx, fy, at) for fid, fx, fy, at in db.query(
        UFCArticleImage.fight_id, UFCArticleImage.focal_x, UFCArticleImage.focal_y, UFCArticleImage.fetched_at)
        .filter(UFCArticleImage.fight_id.in_([f.id for _, f, *_ in rows]))} if rows else {}

    from app.services.ufc.newsroom.serving import layouts as _layouts
    layouts = _layouts(db, [f.id for _, f, *_ in rows])

    def _side(f):
        return None if f is None else {"id": str(f.id), "first_name": f.first_name, "last_name": f.last_name,
                                        "image_url": f.image_url, "country_code": f.country_code}

    out = []
    for preview, fight, event, red, blue in rows:
        headline, lede = _headline_and_lede(preview.content)
        img = images.get(fight.id)
        out.append({
            # For the news-style index: card order (0 = main event), artwork with its
            # crop point, both fighters for a portrait fallback, and a read time.
            "card_position": fight.card_position,
            "layout": layouts.get(fight.id),
            "image": None if img is None else {"focal_x": img[0], "focal_y": img[1],
                                               "v": int(img[2].timestamp()) if img[2] else 0},
            "red": _side(red), "blue": _side(blue),
            "read_minutes": max(1, round(len((preview.content or "").split()) / 230)),
            "fight_id": str(fight.id),
            "headline": headline,
            "lede": lede,
            "weight_class": fight.weight_class,
            "fight_date": fight.date.isoformat() if fight.date else None,
            "is_upcoming": fight.winner_id is None,
            "event_name": event.name if event else None,
            "event_date": event.date.isoformat() if event and event.date else None,
            "event_location": event.location if event else None,
            "red_name": f"{red.first_name} {red.last_name}".strip() if red else None,
            "blue_name": f"{blue.first_name} {blue.last_name}".strip() if blue else None,
            "model_used": preview.model_used,
            "generated_at": (preview.updated_at or preview.created_at).isoformat()
            if (preview.updated_at or preview.created_at) else None,
        })
    return out


@router.get("/fights/{fight_id}/context")
def get_fight_context(fight_id: int):
    """Matchup context: per-corner Glicko skills, skill edges, and shared opponents.

    Complements `GET /fights/{id}` rather than replacing it — see
    `app/services/ufc/fight_context_service.py` for what is deliberately left out.
    """
    return response_cache.cached(
        f"fight-context:{fight_id}", with_session(_build_fight_context, fight_id), FIGHT_TTL,
    )


def _build_fight_context(db: Session, fight_id: int):
    from app.services.ufc.fight_context_service import gather_matchup_context

    context = gather_matchup_context(fight_id, db)
    if not context:
        raise HTTPException(status_code=404, detail="Fight not found")
    return context


# --- Hypothetical bouts ---
# Any two fighters, scored on request by the served models (services/ufc/hypothetical.py).

HYPOTHETICAL_TTL = 60 * 60


@router.get("/hypothetical/fighters")
def hypothetical_fighters():
    """Everyone with a completed UFC bout, for the matchup picker: identity, record,
    current division, divisional rank, status."""
    from app.services.ufc.hypothetical import fighter_index
    return response_cache.cached("hypothetical:fighters", with_session(fighter_index), RANKINGS_TTL)


@router.get("/hypothetical/status")
def hypothetical_status():
    from app.services.ufc.hypothetical import status
    return status()


@router.get("/hypothetical/predict")
def hypothetical_predict(
    red: int,
    blue: int,
    division: str | None = None,
    title: bool = False,
    rounds: int | None = Query(default=None, ge=3, le=5),
):
    """A bout that is not booked: both fighters, the model's winner / method / length
    predictions, and the matchup context, in the shapes the fight page already reads.

    `division` defaults to the heavier fighter's. 503 while the feature cache builds."""
    from app.services.ufc.hypothetical import NotReady

    if red == blue:
        raise HTTPException(status_code=400, detail="Pick two different fighters")
    key = f"hypothetical:{red}:{blue}:{division}:{int(title)}:{rounds}"
    try:
        return response_cache.cached(
            key, with_session(_build_hypothetical, red, blue, division, title, rounds),
            HYPOTHETICAL_TTL,
        )
    except NotReady as e:
        raise HTTPException(status_code=503, detail=f"Model features are warming up ({e}). "
                                                    "It reloads on its own when ready.")


def _build_hypothetical(db: Session, red_id: int, blue_id: int, division: str | None,
                        title: bool, rounds: int | None):
    from app.services.ufc import hypothetical as hyp
    from app.services.ufc.fight_context_service import gather_pair_context

    fighters = {f.id: f for f in db.query(UFCFighter).filter(UFCFighter.id.in_([red_id, blue_id]))}
    if red_id not in fighters or blue_id not in fighters:
        raise HTTPException(status_code=404, detail="Fighter not found")

    index = {f["id"]: f for f in hyp.fighter_index_cached(db)}
    red_i, blue_i = index.get(str(red_id)), index.get(str(blue_id))
    if not red_i or not blue_i:
        raise HTTPException(status_code=404, detail="No UFC history to build features from")
    # Men's and women's divisions are separate ladders; the model has never seen a bout
    # across them and has nothing sensible to say about one.
    if red_i["sex"] != blue_i["sex"]:
        raise HTTPException(status_code=400, detail="Men's and women's fighters can't be matched")
    division = division or hyp.default_division(red_i["division"], blue_i["division"])
    if division not in hyp.DIVISIONS:
        raise HTTPException(status_code=400, detail=f"Unknown division {division}")
    if division != "catchweight" and hyp.is_womens(division) != (red_i["sex"] == "F"):
        raise HTTPException(status_code=400, detail="That division is on the other ladder")
    rounds = rounds or (5 if title else 3)
    if rounds not in (3, 5):
        raise HTTPException(status_code=400, detail="Rounds must be 3 or 5")

    try:
        pred = hyp.predict(red_id, blue_id, division, title, rounds)
    except hyp.UnknownFighter:
        raise HTTPException(status_code=404, detail="No UFC history to build features from")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def fighter_payload(f):
        out = UFCFighterResponse.model_validate(f).model_dump()
        out["has_image"] = bool(f.image_url) or index.get(str(f.id), {}).get("has_image", False)
        return out

    return {
        "fight": {
            "id": f"hypothetical-{red_id}-{blue_id}",
            "hypothetical": True,
            "weight_class": pred["weight_class"],
            "division": division,
            "time_format": "5-5-5-5-5" if rounds == 5 else "5-5-5",
            "red_fighter": fighter_payload(fighters[red_id]),
            "blue_fighter": fighter_payload(fighters[blue_id]),
            "prediction": pred["prediction"],
            "method_prediction": pred["method_prediction"],
            "round_prediction": pred["round_prediction"],
            "shap_values": pred["shap_values"],
            "expected_stats": None,
            "odds": [], "method_odds": None, "preview": None,
            "prediction_markets": None, "market_consensus": None, "prop_markets": None,
            "notes": pred["notes"],
            "weight_lbs": pred["weight_lbs"],
            "as_of": pred["as_of"],
        },
        "context": gather_pair_context(red_id, blue_id, pred["weight_class"], rounds, db),
    }


@router.get("/fights/{fight_id}/market-history")
def get_fight_market_history(
    fight_id: int,
    market_type: str = Query(default="moneyline"),
    db: Session = Depends(get_db),
):
    """Prediction-market price curves for a fight, one series per venue.

    Kept off the main fight payload deliberately: a curve is hundreds of points per venue, the
    fight page is already a large single response, and only the movement chart needs it.

    Points are red-corner probabilities. Both venues publish their own price history, so this is
    real historical data rather than a record of when we happened to poll — which is why curves
    exist for fights that settled long before any of this was built.
    """
    from app.services.ufc.prediction_markets.serving import market_history

    fight = db.query(UFCFight.id).filter(UFCFight.id == fight_id).first()
    if not fight:
        raise HTTPException(status_code=404, detail="Fight not found")
    return {"fight_id": fight_id, "market_type": market_type,
            "series": market_history(db, fight_id, market_type)}


# --- Predictions ---

@router.get("/model/metrics")
def get_model_metrics(db: Session = Depends(get_db)):
    """Get model performance metrics with pick-based and edge-based P/L."""
    from collections import defaultdict
    from sqlalchemy import and_

    def _american_to_decimal(odds):
        if odds > 0:
            return 1 + odds / 100
        return 1 + 100 / abs(odds)

    def _implied_prob(american_odds):
        if american_odds > 0:
            return 100 / (american_odds + 100)
        return abs(american_odds) / (abs(american_odds) + 100)

    # Get all predictions for decided fights
    preds = (
        db.query(UFCFightPrediction, UFCFight.winner_id, UFCFight.red_fighter_id, UFCFight.id)
        .join(UFCFight, UFCFightPrediction.fight_id == UFCFight.id)
        .filter(and_(UFCFight.winner_id.isnot(None), UFCFight.date >= "2015-01-01"))
        .all()
    )
    if not preds:
        return {"total": 0, "correct": 0, "accuracy": 0, "confidence_splits": [], "edge_splits": [], "fights": []}

    # Get all odds grouped by fight_id
    all_fight_ids = [fight_id for _, _, _, fight_id in preds]
    all_odds = db.query(UFCFightOdds).filter(UFCFightOdds.fight_id.in_(all_fight_ids)).all()
    odds_by_fight = defaultdict(list)
    for o in all_odds:
        odds_by_fight[o.fight_id].append(o)

    # Process each fight
    fight_data = []
    for pred, winner_id, red_fighter_id, fight_id in preds:
        red_won = winner_id == red_fighter_id
        pick_won = (pred.predicted_winner == "red") == red_won
        odds_rows = odds_by_fight.get(fight_id, [])

        # Pick P/L (using first available bookmaker odds)
        pick_pl = None
        pick_odds = None
        if odds_rows:
            o = odds_rows[0]
            picked_red = pred.predicted_winner == "red"
            pick_odds = o.red_odds if picked_red else o.blue_odds
            dec = _american_to_decimal(pick_odds)
            pick_pl = round((dec - 1) * 100 if pick_won else -100, 2)

        # Edge calculation
        edge = None
        edge_side = None
        edge_won = None
        edge_pl = None
        edge_odds_val = None
        if odds_rows:
            avg_red_ip = sum(_implied_prob(o.red_odds) for o in odds_rows) / len(odds_rows)
            avg_blue_ip = sum(_implied_prob(o.blue_odds) for o in odds_rows) / len(odds_rows)

            # Remove the vig before comparing to model probabilities. Raw implied
            # probabilities sum to >1, so edges measured against them are inflated by
            # roughly the book's margin on every fight.
            ip_total = avg_red_ip + avg_blue_ip
            if ip_total > 0:
                avg_red_ip, avg_blue_ip = avg_red_ip / ip_total, avg_blue_ip / ip_total

            model_red = pred.red_prob
            model_blue = 1 - pred.red_prob
            red_edge = model_red - avg_red_ip
            blue_edge = model_blue - avg_blue_ip

            # Price the bet at the SAME book used for the pick P/L. Taking the best
            # line across every book is a price no one could actually have gotten on a
            # historical slate, and it made edge P/L look better than pick P/L for
            # reasons unrelated to the model.
            o = odds_rows[0]
            if red_edge > blue_edge:
                edge_side = "red"
                edge = round(red_edge * 100, 1)
                edge_odds_val = o.red_odds
            else:
                edge_side = "blue"
                edge = round(blue_edge * 100, 1)
                edge_odds_val = o.blue_odds

            edge_won = (edge_side == "red") == red_won
            dec = _american_to_decimal(edge_odds_val)
            edge_pl = round((dec - 1) * 100 if edge_won else -100, 2)

        fight_data.append({
            "conf": round(pred.confidence, 4),
            "edge": edge,
            "pick_won": pick_won,
            "edge_won": edge_won,
            "pick_pl": pick_pl,
            "edge_pl": edge_pl,
        })

    total = len(fight_data)
    correct = sum(1 for f in fight_data if f["pick_won"])

    # Confidence-based splits
    conf_buckets = [
        (0.00, 0.05, "50-55%"),
        (0.05, 0.10, "55-60%"),
        (0.10, 0.15, "60-65%"),
        (0.15, 0.20, "65-70%"),
        (0.20, 0.30, "70-80%"),
        (0.30, 0.50, "80%+"),
    ]
    conf_splits = []
    for lo, hi, label in conf_buckets:
        bucket = [f for f in fight_data if lo <= f["conf"] < hi]
        if not bucket:
            continue
        c = sum(1 for f in bucket if f["pick_won"])
        with_odds = [f for f in bucket if f["pick_pl"] is not None]
        pl = sum(f["pick_pl"] for f in with_odds)
        c_odds = sum(1 for f in with_odds if f["pick_won"])
        # Edge P/L for same confidence bucket
        edge_with_odds = [f for f in bucket if f["edge_pl"] is not None]
        edge_pl = sum(f["edge_pl"] for f in edge_with_odds)
        edge_c = sum(1 for f in edge_with_odds if f["edge_won"])

        conf_splits.append({
            "label": label,
            "fights": len(bucket),
            "correct": c,
            "accuracy": round(c / len(bucket), 4),
            "fights_with_odds": len(with_odds),
            "correct_with_odds": c_odds,
            "accuracy_with_odds": round(c_odds / len(with_odds), 4) if with_odds else 0,
            "pl": round(pl, 2),
            "roi": round(pl / (len(with_odds) * 100) * 100, 2) if with_odds else 0,
            # Edge data for same bucket. The edge-bet count can differ from the pick
            # count, so it is exposed separately rather than reusing fights_with_odds
            # as the ROI denominator.
            "edge_fights_with_odds": len(edge_with_odds),
            "edge_correct": edge_c,
            "edge_accuracy": round(edge_c / len(edge_with_odds), 4) if edge_with_odds else 0,
            "edge_pl": round(edge_pl, 2),
            "edge_roi": round(edge_pl / (len(edge_with_odds) * 100) * 100, 2) if edge_with_odds else 0,
        })

    # Edge-based splits (bucketed by edge percentage)
    edge_buckets = [
        (None, 0, "Negative"),
        (0, 5, "0-5%"),
        (5, 10, "5-10%"),
        (10, 15, "10-15%"),
        (15, 20, "15-20%"),
        (20, 100, "20%+"),
    ]
    edge_splits = []
    for lo, hi, label in edge_buckets:
        if lo is None:
            bucket = [f for f in fight_data if f["edge"] is not None and f["edge"] < 0]
        else:
            bucket = [f for f in fight_data if f["edge"] is not None and lo <= f["edge"] < hi]
        if not bucket:
            continue
        with_odds = [f for f in bucket if f["edge_pl"] is not None]
        edge_c = sum(1 for f in with_odds if f["edge_won"])
        edge_pl = sum(f["edge_pl"] for f in with_odds)
        pick_c = sum(1 for f in with_odds if f["pick_won"])
        pick_pl = sum(f["pick_pl"] for f in with_odds)

        edge_splits.append({
            "label": label,
            "fights": len(bucket),
            "fights_with_odds": len(with_odds),
            "edge_correct": edge_c,
            "edge_accuracy": round(edge_c / len(with_odds), 4) if with_odds else 0,
            "edge_pl": round(edge_pl, 2),
            "edge_roi": round(edge_pl / (len(with_odds) * 100) * 100, 2) if with_odds else 0,
            "pick_correct": pick_c,
            "pick_accuracy": round(pick_c / len(with_odds), 4) if with_odds else 0,
            "pick_pl": round(pick_pl, 2),
            "pick_roi": round(pick_pl / (len(with_odds) * 100) * 100, 2) if with_odds else 0,
        })

    total_with_odds = sum(1 for f in fight_data if f["pick_pl"] is not None)
    total_pl = sum(f["pick_pl"] for f in fight_data if f["pick_pl"] is not None)
    # Count edge bets separately. Dividing edge P/L by the PICK count understates the
    # denominator whenever the two differ, inflating edge ROI.
    edge_bets = [f["edge_pl"] for f in fight_data if f["edge_pl"] is not None]
    total_edge_pl = sum(edge_bets)

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "total_with_odds": total_with_odds,
        "total_pl": round(total_pl, 2),
        "total_roi": round(total_pl / (total_with_odds * 100) * 100, 2) if total_with_odds else 0,
        "total_edge_bets": len(edge_bets),
        "total_edge_pl": round(total_edge_pl, 2),
        "total_edge_roi": round(total_edge_pl / (len(edge_bets) * 100) * 100, 2) if edge_bets else 0,
        "confidence_splits": conf_splits,
        "edge_splits": edge_splits,
        # These metrics are computed over ALL decided fights since 2015, most of which
        # the model trained on, so they are substantially IN-SAMPLE and run far
        # optimistic. The out-of-sample numbers are in models/ufc/h2h/eval_results.json
        # (see `python -m app.services.ufc.model --walk-forward --fresh-glicko`).
        "in_sample": True,
        "out_of_sample_reference": "models/ufc/h2h/eval_results.json",
        "fights": fight_data,
    }


@router.get("/events/{event_id}/predictions")
def get_event_predictions(event_id: int, db: Session = Depends(get_db)):
    """Get model predictions for all fights in an event."""
    fight_ids = [f.id for f in db.query(UFCFight.id).filter(UFCFight.event_id == event_id).all()]
    if not fight_ids:
        return {}
    preds = db.query(UFCFightPrediction).filter(UFCFightPrediction.fight_id.in_(fight_ids)).all()
    return {
        str(p.fight_id): {
            "predicted_winner": p.predicted_winner,
            "confidence": p.confidence,
            "red_prob": p.red_prob,
            "model_prob": p.model_prob,
        }
        for p in preds
    }


@router.get("/events/{event_id}/method-predictions")
def get_event_method_predictions(event_id: int, db: Session = Depends(get_db)):
    """Get method-of-victory predictions for all fights in an event."""
    fight_ids = [f.id for f in db.query(UFCFight.id).filter(UFCFight.event_id == event_id).all()]
    if not fight_ids:
        return {}
    preds = db.query(UFCMethodPrediction).filter(UFCMethodPrediction.fight_id.in_(fight_ids)).all()
    return {
        str(p.fight_id): _method_payload(p)
        for p in preds
    }


# --- Past model results (walk-forward backtest ledger) ---

RESULTS_TTL = 10 * 60  # the ledger only changes when the post-event job commits a new one


def _results_filters(start: str | None, end: str | None, basis: str, price: str, min_ev: float,
                     markets: str | None, props_at_open: bool, top_only: bool, rule: str = "ev"):
    from app.services.ufc.model_results import GROUP_ORDER, Filters
    if basis not in ("open", "close") or price not in ("typical", "best") or rule not in ("ev", "pick"):
        raise HTTPException(status_code=400, detail="basis must be open|close, price typical|best, rule ev|pick")
    groups = [g for g in (markets.split(",") if markets else GROUP_ORDER) if g in GROUP_ORDER]
    return Filters(start=start, end=end, basis=basis, price=price, min_ev=max(0.0, min_ev),
                   groups=groups, props_at_open=props_at_open, top_only=top_only, rule=rule)


def _ledger_or_503():
    """The ledger frame; it is re-read when the file changes, so id(df) in a cache key
    retires every cached answer built from the previous ledger."""
    from app.services.ufc.model_results import load_ledger
    df = load_ledger()
    if df is None:
        raise HTTPException(status_code=503, detail="backtest ledger not built")
    return df


@router.get("/model/results/events")
def get_model_results_events(start: str | None = None, end: str | None = None, basis: str = "close",
                             price: str = "typical", min_ev: float = 0.0, markets: str | None = None,
                             props_at_open: bool = True, top_only: bool = False, rule: str = "ev"):
    """Profit of every backtested pick per event over a date range (Past Model Results page).
    See app/services/ufc/model_results.py."""
    from app.services.ufc.model_results import events_summary
    f = _results_filters(start, end, basis, price, min_ev, markets, props_at_open, top_only, rule)
    df = _ledger_or_503()
    return response_cache.cached(f"results-events:{id(df)}:{f.key()}", lambda: events_summary(df, f), RESULTS_TTL)


@router.get("/model/results/events/{event_id}")
def get_model_results_event(event_id: str, basis: str = "close", price: str = "typical", min_ev: float = 0.0,
                            markets: str | None = None, props_at_open: bool = True, top_only: bool = False, rule: str = "ev"):
    """Every market on every fight of one past event: the model's number, the price, the bet
    (if any) and its profit."""
    from app.services.ufc.model_results import event_detail
    f = _results_filters(None, None, basis, price, min_ev, markets, props_at_open, top_only, rule)
    df = _ledger_or_503()
    out = response_cache.cached(f"results-event:{id(df)}:{event_id}:{f.key()}", lambda: event_detail(df, event_id, f),
                                RESULTS_TTL)
    if out is None:
        raise HTTPException(status_code=404, detail="event not in the backtest")
    return out


@router.get("/model/results/splits")
def get_model_results_splits(start: str | None = None, end: str | None = None, basis: str = "close",
                             price: str = "typical", min_ev: float = 0.0, markets: str | None = None,
                             props_at_open: bool = True, top_only: bool = False, rule: str = "ev"):
    """Backtest ROI by edge band, market, price, card section, division, year...; calibration
    and Brier vs the market; closing line value of opening moneyline bets."""
    from app.services.ufc.model_results import splits
    f = _results_filters(start, end, basis, price, min_ev, markets, props_at_open, top_only, rule)
    df = _ledger_or_503()
    return response_cache.cached(f"results-splits:{id(df)}:{f.key()}", lambda: splits(df, f), RESULTS_TTL)


@router.get("/method/metrics")
def get_method_model_metrics(db: Session = Depends(get_db)):
    """Get method prediction model performance metrics."""
    from sqlalchemy import and_

    rows = (
        db.query(UFCMethodPrediction, UFCFight.method)
        .join(UFCFight, UFCMethodPrediction.fight_id == UFCFight.id)
        .filter(and_(UFCFight.method.isnot(None), UFCFight.date >= "2015-01-01"))
        .all()
    )
    if not rows:
        return {"total": 0, "correct": 0, "accuracy": 0, "per_class": []}

    method_map = {
        "KO/TKO": "KO/TKO", "TKO - Doctor's Stoppage": "KO/TKO", "DQ": "KO/TKO",
        "Submission": "Submission",
        "Decision - Unanimous": "Decision", "Decision - Split": "Decision",
        "Decision - Majority": "Decision", "Decision": "Decision",
    }

    total, correct = 0, 0
    per_class = {c: {"correct": 0, "predicted": 0, "actual": 0} for c in ["KO/TKO", "Submission", "Decision"]}

    for pred, actual_method in rows:
        actual_class = method_map.get(actual_method)
        if actual_class is None:
            continue
        total += 1
        per_class[pred.predicted_method]["predicted"] += 1
        per_class[actual_class]["actual"] += 1
        if pred.predicted_method == actual_class:
            correct += 1
            per_class[actual_class]["correct"] += 1

    class_metrics = []
    for cls_name in ["KO/TKO", "Submission", "Decision"]:
        d = per_class[cls_name]
        precision = d["correct"] / d["predicted"] if d["predicted"] else 0
        recall = d["correct"] / d["actual"] if d["actual"] else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        class_metrics.append({
            "class": cls_name,
            "predicted": d["predicted"],
            "actual": d["actual"],
            "correct": d["correct"],
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

    baseline = max(d["actual"] for d in per_class.values()) / total if total else 0

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0,
        "baseline_accuracy": round(baseline, 4),
        "per_class": class_metrics,
    }


def _method_label(method: str | None) -> str | None:
    """Normalise a bout's method to the three buckets the UI colours by.

    Mirrors methodLabel() in lib/fighterAnalytics.js, including the order of the tests —
    "TKO - Doctor's Stoppage" has to match KO before anything else gets a look.
    """
    m = (method or "").lower()
    if "ko" in m or "tko" in m:
        return "KO/TKO"
    if "sub" in m:
        return "Submission"
    if "dec" in m:
        return "Decision"
    return method or None


def _recent_form_map(db: Session, fighter_ids: list[int], limit: int = 5) -> dict:
    """Each fighter's last `limit` completed results, most recent first.

    WHY THIS IS SERVED INLINE
    -------------------------
    The Upcoming dashboard draws five W/L/D chips per corner. It used to get them by
    fetching each fighter's ENTIRE bout history from /ufc/fighters/{id}/fights and
    slicing the first five client-side — two requests per fight, ~126 across a full
    slate, to read ten booleans. Those requests dominated the page's prefetch queue and
    were the reason the form chips arrived late when a new fight was selected.

    Five rows per fighter ride along with the card instead, and the chips render from the
    payload with nothing to wait for.

    Draws and no-contests count: they happened, they just have no winner. That matches
    deriveForm, which treats a completed bout as one with a winner OR a method.
    """
    if not fighter_ids:
        return {}
    # Five columns, not whole ORM rows: this sweeps every completed bout of ~25 fighters
    # and hydrating full UFCFight objects for it was the expensive part.
    rows = (
        db.query(
            UFCFight.id,
            UFCFight.red_fighter_id,
            UFCFight.blue_fighter_id,
            UFCFight.winner_id,
            UFCFight.method,
        )
        .filter(or_(
            UFCFight.red_fighter_id.in_(fighter_ids),
            UFCFight.blue_fighter_id.in_(fighter_ids),
        ))
        .filter(or_(UFCFight.winner_id.isnot(None), UFCFight.method.isnot(None)))
        .filter(UFCFight.date.isnot(None))
        .order_by(UFCFight.date.desc())
        .all()
    )
    out: dict = {fid: [] for fid in fighter_ids}
    for fight_id, red_id, blue_id, winner_id, method in rows:
        for fid in (red_id, blue_id):
            bucket = out.get(fid)
            if bucket is None or len(bucket) >= limit:
                continue
            bucket.append({
                "id": str(fight_id),
                "win": winner_id == fid,
                "draw": winner_id is None,
                "method": _method_label(method),
            })
    return out


def _upcoming_corner(fighter, recent_form: list | None = None) -> dict:
    """One fighter as the upcoming card renders them.

    height/reach/trains_at/birthplace are here for the tale of the tape on the Upcoming
    dashboard.
    They are plain columns on the row the query already joinedloads, so serving them adds
    no query — and without them that panel can only ever show age and stance.
    """
    return {
        "id": str(fighter.id),
        "first_name": fighter.first_name,
        "last_name": fighter.last_name,
        "nickname": fighter.nickname,
        "stance": fighter.stance,
        "height": fighter.height,
        "reach": fighter.reach,
        "leg_reach": fighter.leg_reach,
        "fighting_style": fighter.fighting_style,
        "trains_at": fighter.trains_at,
        "birthplace": fighter.birthplace,
        "wins": fighter.wins,
        "losses": fighter.losses,
        "draws": fighter.draws,
        "country_code": fighter.country_code,
        "image_url": fighter.image_url,
        "recent_form": recent_form or [],
    }


@router.get("/upcoming")
def get_upcoming_events():
    """Get upcoming events with fights and predictions."""
    return response_cache.cached("upcoming", _upcoming_build, UPCOMING_TTL)


def _utc_iso(t):
    return f"{t.isoformat(timespec='seconds')}Z" if t else None


def _build_upcoming(db: Session):
    from datetime import date as _date, timedelta

    # Use yesterday as cutoff so events stay visible through the day after (handles UTC offset)
    cutoff = _date.today() - timedelta(days=1)

    events = (
        db.query(UFCEvent)
        .filter(UFCEvent.date >= cutoff)
        .order_by(UFCEvent.date)
        .all()
    )

    # Recent form for every corner on every card, in one query rather than one per event.
    # It is the only lookup here that is not event-scoped — a fighter's last five results
    # have nothing to do with which card they are on — so running it inside the loop cost
    # eight round trips to a remote database for one answer.
    corner_rows = (
        db.query(UFCFight.red_fighter_id, UFCFight.blue_fighter_id)
        .filter(
            UFCFight.event_id.in_([e.id for e in events]),
            _UNFOUGHT,
        )
        .all()
    ) if events else []
    form_map = _recent_form_map(db, list({fid for row in corner_rows for fid in row}))

    result = []
    for event in events:
        fights = (
            db.query(UFCFight)
            .options(
                joinedload(UFCFight.red_fighter),
                joinedload(UFCFight.blue_fighter),
            )
            .filter(UFCFight.event_id == event.id, _UNFOUGHT)
            # Card order as ufcstats lists it: main event first. Bouts scraped before
            # card_position existed sort last rather than jumping to the top.
            .order_by(UFCFight.card_position.is_(None), UFCFight.card_position, UFCFight.id)
            .all()
        )
        if not fights:
            continue

        fight_ids = [f.id for f in fights]
        preds = db.query(UFCFightPrediction).filter(
            UFCFightPrediction.fight_id.in_(fight_ids)
        ).all()
        pred_map = {p.fight_id: p for p in preds}

        method_preds = db.query(UFCMethodPrediction).filter(
            UFCMethodPrediction.fight_id.in_(fight_ids)
        ).all()
        method_pred_map = {mp.fight_id: mp for mp in method_preds}

        # Every source the picks price from, not just ufc_fight_odds — see current_odds.
        odds_map = current_moneylines(db, fight_ids)

        # Exchange consensus for the whole card in one query — see consensus_probs_bulk.
        from app.services.ufc.prediction_markets.serving import consensus_probs_bulk
        exchange_map = consensus_probs_bulk(db, fight_ids)

        fight_list = []
        for f in fights:
            p = pred_map.get(f.id)
            fight_odds = odds_map.get(f.id, [])
            fight_list.append({
                "id": str(f.id),
                "weight_class": f.weight_class,
                "red_fighter": _upcoming_corner(f.red_fighter, form_map.get(f.red_fighter_id)),
                "blue_fighter": _upcoming_corner(f.blue_fighter, form_map.get(f.blue_fighter_id)),
                "odds": [{
                    "bookmaker": o["bookmaker"],
                    "red_odds": o["red_odds"],
                    "blue_odds": o["blue_odds"],
                    "updated_at": o["updated_at"].isoformat() if o["updated_at"] else None,
                } for o in fight_odds],
                # Volume-weighted Kalshi/Polymarket price for the red corner. Namespaced apart
                # from `odds` because it is a no-vig traded probability, not an American line.
                "exchange": exchange_map.get(f.id),
                "prediction": {
                    "predicted_winner": p.predicted_winner,
                    "confidence": p.confidence,
                    "red_prob": p.red_prob,
                    "model_prob": p.model_prob,
                } if p else None,
                "method_prediction": (_method_payload(mp)
                                      if (mp := method_pred_map.get(f.id)) else None),
            })

        result.append({
            # str(): event ids exceed 2**53, so a raw int arrives in JS rounded to the
            # same float for every event on the card and the filter matches all of them.
            "id": str(event.id),
            "name": event.name,
            "date": str(event.date),
            "location": event.location,
            # Segment starts (ufc.com, event_times.py), ISO with a Z: stored naive UTC,
            # and without the suffix a browser would read them as its own local time.
            "main_card_at": _utc_iso(event.main_card_at),
            "prelims_at": _utc_iso(event.prelims_at),
            "early_prelims_at": _utc_iso(event.early_prelims_at),
            "fights": fight_list,
        })

    return result


@router.get("/rankings")
def get_rankings():
    """Get fighter rankings by weight class (precomputed from full model).

    Each fighter carries a `ledger`: the per-bout decomposition of their score, so the
    ranking can be audited rather than taken on faith.
    """
    return response_cache.cached("rankings", _rankings_build, RANKINGS_TTL)


def _rankings_build():
    # get_rankings opens its own session, so it is already a valid cache thunk.
    from app.services.ufc.tapology_rankings import get_rankings
    return get_rankings()


_upcoming_build = with_session(_build_upcoming)

# The two views behind the landing page and every fighter profile. Warmed at startup
# and after each scheduled job, so the first visitor after a deploy does not pay the
# ~6s cold build.
response_cache.register_warmer("upcoming", _upcoming_build, UPCOMING_TTL)
response_cache.register_warmer("rankings", _rankings_build, RANKINGS_TTL)


#: Cross-division lists published by alt_rankings_publisher. Each row ships its 0-100
#: components and the defaults, so the page re-ranks on the client as sliders move.
ALT_RANKING_KINDS = ("bmf", "p4p")


@router.get("/alt-rankings/{kind}")
def get_alt_rankings(kind: str):
    """BMF or P4P rankings across all divisions, men's and women's pools."""
    if kind not in ALT_RANKING_KINDS:
        raise HTTPException(status_code=404, detail=f"Unknown ranking '{kind}'")
    return response_cache.cached(f"alt-rankings:{kind}", _alt_rankings_builders[kind],
                                 RANKINGS_TTL)


def _alt_rankings_build(kind: str):
    from app.services.ufc.alt_rankings_publisher import get_alt_rankings
    return get_alt_rankings(kind)


_alt_rankings_builders = {k: (lambda k=k: _alt_rankings_build(k)) for k in ALT_RANKING_KINDS}
for _k, _build in _alt_rankings_builders.items():
    response_cache.register_warmer(f"alt-rankings:{_k}", _build, RANKINGS_TTL)


HOME_TTL = 5 * 60


@router.get("/home")
def get_home():
    """The home dashboard in one payload (app/services/ufc/home.py)."""
    return response_cache.cached("home", _home_build, HOME_TTL)


def _home_build():
    from app.services.ufc.home import build_home
    return with_session(build_home)()


response_cache.register_warmer("home", _home_build, HOME_TTL)


@router.get("/arbitrage")
def get_arbitrage_opportunities(db: Session = Depends(get_db)):
    """Find arbitrage opportunities across bookmakers for upcoming fights."""
    return _get_picks_data(db)


PICKS_TTL = 120  # prices refresh every two hours; two minutes keeps filter changes instant


@router.get("/picks/v2")
def get_picks_v2(event_id: int | None = None, fight_id: int | None = None, all: bool = False):
    """A graded pick for every market on a card (default: the next event), or one fight.
    all=true: every upcoming card, as a list of per-event payloads, from one batched load.
    See app/services/ufc/picks_v2.py; grades from models/ufc/grade_table.json."""
    from app.services.ufc.picks_v2 import build, build_all
    if all:
        return response_cache.cached("picks-v2:all", with_session(build_all), PICKS_TTL)
    return response_cache.cached(
        f"picks-v2:{event_id}:{fight_id}",
        with_session(lambda db: build(db, event_id=event_id, fight_id=fight_id)), PICKS_TTL)


@router.get("/picks")
def get_picks(db: Session = Depends(get_db)):
    """Get model picks with edge and arbitrage opportunities for upcoming fights."""
    return _get_picks_data(db)


def _get_picks_data(db: Session):
    from datetime import date as _date, timedelta

    from app.services.ufc.prediction_markets.serving import (
        best_raw_prices as best_exchange_prices, consensus_prob as market_consensus,
    )

    def implied_prob(american_odds):
        if american_odds > 0:
            return 100 / (american_odds + 100)
        else:
            return abs(american_odds) / (abs(american_odds) + 100)

    cutoff = _date.today() - timedelta(days=1)

    # Get upcoming fights with multi-book odds
    upcoming_fights = (
        db.query(UFCFight)
        .options(
            joinedload(UFCFight.red_fighter),
            joinedload(UFCFight.blue_fighter),
            joinedload(UFCFight.event),
        )
        .filter(_UNFOUGHT)
        .join(UFCEvent, UFCFight.event_id == UFCEvent.id)
        .filter(UFCEvent.date >= cutoff)
        .all()
    )

    results = []
    for fight in upcoming_fights:
        odds_rows = db.query(UFCFightOdds).filter(UFCFightOdds.fight_id == fight.id).all()
        prediction = db.query(UFCFightPrediction).filter(UFCFightPrediction.fight_id == fight.id).first()
        method_pred = db.query(UFCMethodPrediction).filter(UFCMethodPrediction.fight_id == fight.id).first()

        # Need either odds or prediction to be useful
        if not odds_rows and not prediction:
            continue

        # Arb calculation
        best_red = max(odds_rows, key=lambda o: o.red_odds) if odds_rows else None
        best_blue = max(odds_rows, key=lambda o: o.blue_odds) if odds_rows else None

        arb_margin = None
        is_arb = False
        if best_red and best_blue:
            red_ip = implied_prob(best_red.red_odds)
            blue_ip = implied_prob(best_blue.blue_odds)
            total_ip = red_ip + blue_ip
            arb_margin = round((1 - total_ip) * 100, 2)
            is_arb = total_ip < 1.0

        # Model prediction: who the model thinks wins
        model_winner_side = None
        model_winner_name = None
        model_winner_prob = None
        if prediction:
            model_red_prob = prediction.red_prob
            model_blue_prob = 1 - prediction.red_prob
            if model_red_prob >= 0.5:
                model_winner_side = "red"
                model_winner_name = f"{fight.red_fighter.first_name} {fight.red_fighter.last_name}"
                model_winner_prob = round(model_red_prob * 100, 1)
            else:
                model_winner_side = "blue"
                model_winner_name = f"{fight.blue_fighter.first_name} {fight.blue_fighter.last_name}"
                model_winner_prob = round(model_blue_prob * 100, 1)

        # Edge pick: which side has the best betting value (can differ from model winner)
        edge = None
        edge_side = None
        edge_fighter = None
        edge_model_prob = None
        edge_implied_prob = None
        if prediction and odds_rows:
            # Use average implied prob across all books as consensus, with the margin removed.
            # Raw implied probabilities sum to ~1.04, which understated every edge by ~2 points.
            avg_red_ip = sum(implied_prob(o.red_odds) for o in odds_rows) / len(odds_rows)
            avg_blue_ip = sum(implied_prob(o.blue_odds) for o in odds_rows) / len(odds_rows)
            ip_total = avg_red_ip + avg_blue_ip
            if ip_total > 0:
                avg_red_ip, avg_blue_ip = avg_red_ip / ip_total, avg_blue_ip / ip_total

            model_red_prob = prediction.red_prob
            model_blue_prob = 1 - prediction.red_prob

            # Edge = model probability - market implied probability
            red_edge = model_red_prob - avg_red_ip
            blue_edge = model_blue_prob - avg_blue_ip

            # Pick the side with the bigger edge (best value bet)
            if red_edge > blue_edge:
                edge_side = "red"
                edge_fighter = f"{fight.red_fighter.first_name} {fight.red_fighter.last_name}"
                edge = round(red_edge * 100, 1)
                edge_model_prob = round(model_red_prob * 100, 1)
                edge_implied_prob = round(avg_red_ip * 100, 1)
            else:
                edge_side = "blue"
                edge_fighter = f"{fight.blue_fighter.first_name} {fight.blue_fighter.last_name}"
                edge = round(blue_edge * 100, 1)
                edge_model_prob = round(model_blue_prob * 100, 1)
                edge_implied_prob = round(avg_blue_ip * 100, 1)

        # Expected value of the edge side at the best available price. Backtests at the
        # opening line showed real value (positive closing-line value) only from ~5% EV up,
        # so the page flags that threshold.
        edge_ev = None
        if edge_side and prediction:
            side_prob = prediction.red_prob if edge_side == "red" else 1 - prediction.red_prob
            best = best_red.red_odds if (edge_side == "red" and best_red) else (
                best_blue.blue_odds if best_blue else None)
            if best:
                dec = 1 + (best / 100 if best > 0 else 100 / abs(best))
                edge_ev = round((side_prob * dec - 1) * 100, 1)

        all_books = [{
            "bookmaker": o.bookmaker,
            "red_odds": o.red_odds,
            "blue_odds": o.blue_odds,
        } for o in sorted(odds_rows, key=lambda o: o.bookmaker)]

        # Exchange pricing, kept in its own fields rather than mixed into `odds_rows`.
        #
        # This endpoint powers the site's picks/arbitrage page. The *pre-registered* rule lives in
        # app/services/ufc/picks.py and scripts/generate_picks.py, and PREREGISTRATION.md registers
        # its book set; letting exchange prices into the average above would change the registered
        # market price and silently invalidate the rule. They are separate code paths and the
        # exchange data is in separate tables, so that cannot happen by accident -- but the numbers
        # are kept separate here too, so the page can show both without either being mistaken for
        # the other.
        exchange = market_consensus(db, fight.id)
        exchange_edge = None
        if exchange and prediction:
            # Against a no-vig exchange price there is no devig assumption in the comparison,
            # which makes this the more honest of the two edges shown.
            side_prob = (prediction.red_prob if (edge_side or "red") == "red"
                         else 1 - prediction.red_prob)
            market_side = (exchange["red_prob"] if (edge_side or "red") == "red"
                           else 1 - exchange["red_prob"])
            exchange_edge = round((side_prob - market_side) * 100, 1)

        # Cross-venue arbitrage: an exchange price against a sportsbook price. Because exchange
        # quotes carry no vig, this pairing is far likelier to cross than book-vs-book, which is
        # what the existing `margin` measures.
        cross_margin, cross_detail = None, None
        raw = best_exchange_prices(db, fight.id)
        if raw and best_red and best_blue:
            # Raw exchange prices, not the normalised consensus: normalising forces red + blue to
            # exactly 1 and so guarantees a margin of zero, which is the one answer an arbitrage
            # check must never be hard-coded to give.
            book_red, book_blue = implied_prob(best_red.red_odds), implied_prob(best_blue.blue_odds)
            red_src = "exchange" if raw["red_price"] < book_red else "book"
            blue_src = "exchange" if raw["blue_price"] < book_blue else "book"
            total = min(raw["red_price"], book_red) + min(raw["blue_price"], book_blue)
            cross_margin = round((1 - total) * 100, 2)
            cross_detail = {
                "red_source": raw["red_venue"] if red_src == "exchange" else best_red.bookmaker,
                "blue_source": raw["blue_venue"] if blue_src == "exchange" else best_blue.bookmaker,
            }

        results.append({
            "fight_id": fight.id,
            "event_name": fight.event.name if fight.event else "",
            "event_date": str(fight.event.date) if fight.event else "",
            "weight_class": fight.weight_class,
            "red_fighter": f"{fight.red_fighter.first_name} {fight.red_fighter.last_name}",
            "blue_fighter": f"{fight.blue_fighter.first_name} {fight.blue_fighter.last_name}",
            # Arb data
            "best_red_odds": best_red.red_odds if best_red else None,
            "best_red_book": best_red.bookmaker if best_red else None,
            "best_blue_odds": best_blue.blue_odds if best_blue else None,
            "best_blue_book": best_blue.bookmaker if best_blue else None,
            "margin": arb_margin,
            "is_arb": is_arb,
            # Model prediction (who the model thinks wins)
            "model_winner_side": model_winner_side,
            "model_winner_name": model_winner_name,
            "model_winner_prob": model_winner_prob,
            "confidence": round(prediction.confidence * 100, 1) if prediction else None,
            "method_prediction": method_pred.predicted_method if method_pred else None,
            # Edge pick (best value bet - can differ from model winner)
            "edge_side": edge_side,
            "edge_fighter": edge_fighter,
            "edge": edge,
            "edge_model_prob": edge_model_prob,
            "edge_implied_prob": edge_implied_prob,
            "edge_ev": edge_ev,
            "edge_qualifies": edge_ev is not None and edge_ev >= 5.0,
            # Odds
            "all_odds": all_books,
            # Prediction markets, deliberately namespaced apart from the sportsbook fields above.
            "exchange_red_prob": round(exchange["red_prob"] * 100, 1) if exchange else None,
            "exchange_venues": exchange["venues"] if exchange else None,
            "exchange_edge": exchange_edge,
            "cross_venue_margin": cross_margin,
            "cross_venue_detail": cross_detail,
            "updated_at": max(
                (o.updated_at for o in odds_rows if o.updated_at),
                default=None,
            ),
        })

    # Sort by edge (biggest model edge first), then arb margin
    results.sort(key=lambda x: -(x["edge"] or -999))

    for r in results:
        if r["updated_at"]:
            r["updated_at"] = r["updated_at"].isoformat()

    return results


# --- Feature-track sub-routers (same /ufc prefix). Imported last so their routes
# register after the core ones above.
from app.routers import ufc_fighter_extras, ufc_fightflow, ufc_highlights, ufc_markets, ufc_officials  # noqa: E402

for _sub in (ufc_officials, ufc_fightflow, ufc_fighter_extras, ufc_markets, ufc_highlights):
    router.include_router(_sub.router)
