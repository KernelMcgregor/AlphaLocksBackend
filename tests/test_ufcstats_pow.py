"""ufcstats.com browser-challenge handling in app/services/ufc/scraper.py.

No network, no database. pow_challenge_2026_12.html is the challenge page ufcstats served from
late Nov 2026 (`target="00"`); the old page stated the zero count as `new Array(N+1)`.
"""
import hashlib
from pathlib import Path

import httpx
import pytest

from app.services.ufc import scraper as sc

FIX = Path(__file__).parent / "fixtures" / "ufcstats"
CHALLENGE = (FIX / "pow_challenge_2026_12.html").read_text(encoding="utf-8")
EVENT_PAGE = (FIX / "event_ufc300.html").read_text(encoding="utf-8")


def _hash(sol):
    return hashlib.sha256(f"{sol['nonce']}:{sol['n']}".encode()).hexdigest()


def test_solves_current_challenge():
    sol = sc._solve_pow_challenge(CHALLENGE)
    assert sol["nonce"] == "88213e7928e2cc9a"
    assert _hash(sol).startswith("00")


def test_solves_old_array_format():
    html = 'var nonce="abc123"; var z=new Array(2+1).join("0");'
    sol = sc._solve_pow_challenge(html)
    assert _hash(sol).startswith("00")


def test_unrecognised_challenge_returns_none():
    assert sc._solve_pow_challenge("<html>Checking your browser…</html>") is None
    assert sc._solve_pow_challenge('var nonce="abc";') is None


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)


def _scraper(handler):
    return sc.Scraper(transport=httpx.MockTransport(handler))


def test_fetch_posts_solution_to_challenge_host_then_returns_page():
    posts, state = [], {"cleared": False}

    def handler(req):
        if req.url.host == "ufcstats.com":
            return httpx.Response(301, headers={"Location": "https://www.ufcstats.com" + req.url.raw_path.decode()})
        if req.method == "POST":
            posts.append(req)
            state["cleared"] = True
            return httpx.Response(200, text="ok")
        return httpx.Response(200, text=EVENT_PAGE if state["cleared"] else CHALLENGE)

    soup = _scraper(handler).fetch("http://ufcstats.com/event-details/x")
    assert soup is not None and "Checking your browser" not in soup.text
    assert len(posts) == 1
    assert str(posts[0].url) == "https://www.ufcstats.com/__c"
    assert b"nonce=88213e7928e2cc9a" in posts[0].content


def test_fetch_resolves_when_challenge_returns_mid_run():
    state = {"cleared": False, "posts": 0}

    def handler(req):
        if req.method == "POST":
            state["posts"] += 1
            state["cleared"] = True
            return httpx.Response(200, text="ok")
        return httpx.Response(200, text=EVENT_PAGE if state["cleared"] else CHALLENGE)

    s = _scraper(handler)
    assert s.fetch("https://www.ufcstats.com/a") is not None
    state["cleared"] = False  # cookie expired
    assert s.fetch("https://www.ufcstats.com/b") is not None
    assert state["posts"] == 2


def test_fetch_raises_when_challenge_never_clears():
    def handler(req):
        return httpx.Response(200, text="ok" if req.method == "POST" else CHALLENGE)

    with pytest.raises(sc.UfcStatsBlocked):
        _scraper(handler).fetch("https://www.ufcstats.com/a")


def test_fetch_raises_on_unrecognised_challenge():
    def handler(req):
        return httpx.Response(200, text="<p>Checking your browser…</p>")

    with pytest.raises(sc.UfcStatsBlocked):
        _scraper(handler).fetch("https://www.ufcstats.com/a")


def test_fetch_404_returns_none():
    assert _scraper(lambda req: httpx.Response(404, text="nope")).fetch("https://www.ufcstats.com/a") is None


def test_empty_events_list_raises():
    s = _scraper(lambda req: httpx.Response(200, text="<html><tbody></tbody></html>"))
    with pytest.raises(sc.UfcStatsBlocked):
        sc.scrape_all_events(s)


# ------------------------------------------------- parsing the Nov 2026 rebuild markup
# Fixtures are full pages from the rebuilt site: relative `data-href` row links, a
# `<tr><th>Round N</th></tr>` before each round inside the tbody, hashed bonus-icon names.

REBUILD_FIGHT = (FIX / "fight_rebuild_prochazka_stirling.html").read_text(encoding="utf-8")
REBUILD_EVENT = (FIX / "event_rebuild_ufc335.html").read_text(encoding="utf-8")


def _serving(html):
    return _scraper(lambda req: httpx.Response(200, text=html))


def test_rebuild_fight_rounds_not_shifted_by_header_rows():
    f = sc.scrape_fight_details(_serving(REBUILD_FIGHT), "/fight-details/7de3df8199eafe71")
    assert f["red_name"] == "Jiri Prochazka" and f["finish_round"] == 2
    got = {(s["corner"], s["round_number"]): (s["kd"], s["sig_str_landed"], s["sig_str_attempted"])
           for s in f["stats"]}
    assert got == {  # matches what prod stored from the pre-rebuild pages
        ("red", 0): (0, 23, 45), ("blue", 0): (1, 48, 94),
        ("red", 1): (0, 11, 25), ("blue", 1): (0, 26, 51),
        ("red", 2): (0, 12, 20), ("blue", 2): (1, 22, 43),
    }
    assert f["red_url"] == "https://www.ufcstats.com/fighter-details/" + f["red_url"].rsplit("/", 1)[-1]


def test_rebuild_event_rows_give_absolute_fight_links():
    links = sc.scrape_event_fights(_serving(REBUILD_EVENT), "/event-details/fa2fca260beeb9c0")
    assert len(links) == 13
    assert links[0] == "https://www.ufcstats.com/fight-details/fc11508eb5ae83b0"


def test_rebuild_event_bonus_icons_with_hashed_names():
    from bs4 import BeautifulSoup
    from app.services.ufc.fight_bonuses import event_page_bonuses
    bonuses = event_page_bonuses(BeautifulSoup(REBUILD_EVENT, "html.parser"))
    assert len(bonuses) == 13
    assert sorted(k for v in bonuses.values() for k in v) == ["fotn", "potn", "potn"]
