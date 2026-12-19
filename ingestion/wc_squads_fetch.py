"""Fetch official WC 2026 squads from Wikipedia and write data/wc_squads_2026.json."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from ingestion.team_mapping import resolve_team_name
from ingestion.worldcup import WorldCupFetcher

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_OUT = _PROJECT_ROOT / "data" / "wc_squads_2026.json"
_WIKI_URL = "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads"

# Wikipedia section titles -> WorldCupFetcher team names
_WIKI_TEAM_ALIASES = {
    "dr congo": "Democratic Republic of the Congo",
    "democratic republic of the congo": "Democratic Republic of the Congo",
    "congo dr": "Democratic Republic of the Congo",
    "cote d'ivoire": "Ivory Coast",
    "côte d'ivoire": "Ivory Coast",
    "usa": "United States",
    "us": "United States",
    "korea republic": "South Korea",
    "south korea": "South Korea",
    "turkiye": "Turkey",
    "czechia": "Czech Republic",
    "curacao": "Curaçao",
    "bosnia": "Bosnia and Herzegovina",
}

_SKIP_H3 = frozenset({
    "age",
    "player representation by club",
    "player representation by league system",
    "player representation by club confederation",
    "average age of squads",
    "coach representation by country",
})


def _ascii_norm(text: str) -> str:
    n = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", n.lower().strip())


def _clean_player(name: str) -> str:
    """Strip captain markers and parenthetical notes from player cells."""
    s = str(name).strip()
    s = re.sub(r"\(captain\)", "", s, flags=re.I)
    s = re.sub(r"\([^)]*\)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_tags(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).strip()


def _map_wiki_team(title: str, wc_teams: List[str]) -> Optional[str]:
    raw = title.strip()
    if _ascii_norm(raw) in _SKIP_H3:
        return None
    resolved = resolve_team_name(raw)
    norm_wc = {_ascii_norm(t): t for t in wc_teams}
    key = _ascii_norm(resolved)
    if key in norm_wc:
        return norm_wc[key]
    alias = _WIKI_TEAM_ALIASES.get(key)
    if alias and _ascii_norm(alias) in norm_wc:
        return norm_wc[_ascii_norm(alias)]
    for nk, orig in norm_wc.items():
        if key == nk or key in nk or nk in key:
            return orig
    return None


def _fetch_wikipedia_html() -> str:
    headers = {"User-Agent": "fifa-games-predictor/1.0 (local research tool)"}
    r = requests.get(_WIKI_URL, headers=headers, timeout=30)
    r.raise_for_status()
    r.encoding = r.apparent_encoding or "utf-8"
    return r.text


def parse_wikipedia_html(html: str, wc_teams: List[str]) -> Tuple[Dict[str, List[str]], Dict[str, List[Dict[str, Any]]]]:
    """Parse squad tables and pre-tournament replacement notes from Wikipedia HTML."""
    squads: Dict[str, List[str]] = {}
    changes: Dict[str, List[Dict[str, Any]]] = {}
    sections = re.split(r"<h3[^>]*>(.*?)</h3>", html, flags=re.S)

    for i in range(1, len(sections), 2):
        title = _strip_tags(sections[i])
        if not title or _ascii_norm(title) in _SKIP_H3:
            continue
        body = sections[i + 1] if i + 1 < len(sections) else ""
        team = _map_wiki_team(title, wc_teams)
        if not team:
            continue

        blurb = body.split("<table", 1)[0] if "<table" in body else body[:2000]
        team_changes = _parse_squad_change_blurb(_strip_tags(blurb))
        if team_changes:
            changes[team] = team_changes

        names = re.findall(
            r'<th[^>]*scope="row"[^>]*>(?:<a[^>]*>)?([^<]+)',
            body,
        )
        players = [_clean_player(n) for n in names if _clean_player(n)]
        if len(players) >= 20:
            squads[team] = players[:26]

    return squads, changes


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


def _parse_wiki_date(text: str) -> Optional[str]:
    m = re.search(
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})",
        text,
        re.I,
    )
    if not m:
        return None
    month = _MONTHS.get(m.group(1).lower())
    if not month:
        return None
    return date(2026, month, int(m.group(2))).isoformat()


def _parse_squad_change_blurb(text: str) -> List[Dict[str, Any]]:
    """Extract {date, out[], in[]} from Wikipedia squad notes."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    if "replaced by" not in text.lower() and "replac" not in text.lower():
        return []

    out: List[Dict[str, Any]] = []

    # Parallel: "A and B withdrew ... replaced by C and D on June 10, respectively"
    m = re.search(
        r"([A-Z][^.]+?)\s+and\s+([A-Z][^.]+?)\s+withdrew[^.]*?replaced by\s+([^\.]+?)\s+and\s+([^\.]+?)\s+on\s+"
        r"([A-Za-z]+\s+\d+)",
        text,
        re.I,
    )
    if m:
        d = _parse_wiki_date(m.group(5))
        if d:
            out.append({
                "date": d,
                "out": [_clean_player(m.group(1)), _clean_player(m.group(2))],
                "in": [_clean_player(m.group(3)), _clean_player(m.group(4))],
            })
            return out

    # Standard: "X withdrew ... replaced by Y on Month D" (optional withdraw date)
    for m in re.finditer(
        r"([A-ZÀ-Ö][A-Za-zÀ-Öà-öø-ÿ'\-\.]+(?:\s+[A-ZÀ-Ö][A-Za-zÀ-Öà-öø-ÿ'\-\.]+)+)\s+"
        r"withdrew(?:\s+(?:injured|due to[^,\.]+))?(?:\s+on\s+([A-Za-z]+\s+\d+))?,?\s*"
        r"(?:and\s+)?(?:was\s+)?replaced by\s+"
        r"([A-ZÀ-Ö][A-Za-zÀ-Öà-öø-ÿ'\-\.]+(?:\s+[A-ZÀ-Ö][A-Za-zÀ-Öà-öø-ÿ'\-\.]+)+)\s+"
        r"on\s+([A-Za-z]+\s+\d+)",
        text,
    ):
        d = _parse_wiki_date(m.group(4) or m.group(2) or "")
        if not d:
            continue
        out.append({
            "date": d,
            "out": [_clean_player(m.group(1))],
            "in": [_clean_player(m.group(3))],
        })

    return out


def fetch_and_save_wc_squads(
    out_path: Optional[Path] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Download squads from Wikipedia and write JSON. Returns (squads, meta)."""
    out_path = out_path or _DEFAULT_OUT
    wc_teams = WorldCupFetcher().list_teams()

    try:
        html = _fetch_wikipedia_html()
        squads, changes = parse_wikipedia_html(html, wc_teams)
    except requests.RequestException as e:
        logger.warning("Wikipedia fetch failed: %s", e)
        squads, changes = {}, {}

    missing = [t for t in wc_teams if t not in squads or len(squads.get(t, [])) < 20]
    if missing:
        logger.warning("WC squads missing or incomplete for: %s", missing)

    meta: Dict[str, Any] = {
        "_README": (
            "Official FIFA World Cup 2026 squads (26-man). "
            "Transfermarkt values players on the roster active on each match day "
            "(see _changes for dated replacements). "
            "Source: Wikipedia 2026 FIFA World Cup squads (FIFA-published lists)."
        ),
        "_updated": date.today().isoformat(),
        "_teams": len(squads),
        "_missing": missing,
        "_changes": changes,
    }

    payload: Dict[str, Any] = dict(meta)
    for team in sorted(squads.keys()):
        payload[team] = squads[team]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    from ingestion.wc_squads import invalidate_wc_squad_cache, load_wc_squads

    invalidate_wc_squad_cache()
    load_wc_squads(force=True)

    # Bust squad-strength caches so all matches pick up new rosters.
    try:
        from ingestion.squad_value import _SQUAD_PLAYER_CACHE

        _SQUAD_PLAYER_CACHE.clear()
    except Exception:
        pass

    return squads, meta


__all__ = ["fetch_and_save_wc_squads", "parse_wikipedia_html"]
