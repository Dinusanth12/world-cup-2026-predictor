"""Scrape / RSS squad news for injuries, suspensions, and lineup absences.

Free sources (no API key):
  * Google News RSS — per-team search for injury/suspension/squad headlines
  * BBC Sport football RSS — filtered by team mention

Headlines are matched against the Transfermarkt squad roster; conservative
keyword rules decide if a player is OUT vs available (e.g. "starts" = not out).
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent.parent / "cache"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; fifa-prediction/1.0)"}

# Headline signals — conservative: only mark OUT on strong phrases.
_OUT_PHRASES = (
    "ruled out", "will miss", "misses out", "sidelined", "out injured",
    "injury blow", "not in the squad", "not in squad", "omitted from",
    "absent from", "withdrawn from", "doubtful for", "suspended for",
    "suspension", "out of the", "out for", "set to miss", "won't play",
    "will not play", "unable to play", "out with", "missing the",
    "missing from", "lose captain", "retires after injury", "ends world cup",
    "gut punch", "injury ends",
)
_IN_PHRASES = (
    "starts", "starting", "named in", "in the lineup", "in lineup",
    "returns to", "fit to play", "available for", "cleared to play",
    "makes starting", "starts opener", "in starting",
)

# Better Google News queries for common team names.
_TEAM_QUERY = {
    "united states": "USMNT World Cup injury OR suspended OR lineup OR squad",
    "south korea": "South Korea World Cup injury OR suspended OR squad",
    "cote d'ivoire": "Ivory Coast World Cup injury OR suspended OR squad",
    "bosnia and herzegovina": "Bosnia World Cup injury OR suspended OR squad",
}

# Extra tokens for matching headlines to the right nation (not used in RSS query).
_TEAM_TITLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "haiti": ("haiti", "haitian"),
    "scotland": ("scotland", "scottish", "tartan army"),
    "united states": ("united states", "usa", "usmnt", "u.s.", "american"),
    "south korea": ("south korea", "korea republic", "korean"),
    "cote d'ivoire": ("ivory coast", "cote d'ivoire", "ivorian"),
    "bosnia and herzegovina": ("bosnia", "herzegovina", "bosnian"),
    "brazil": ("brazil", "brazilian", "selecao"),
    "morocco": ("morocco", "moroccan", "atlas lions"),
}


def _team_title_tokens(team: str) -> Tuple[str, ...]:
    key = _norm(team)
    if key in _TEAM_TITLE_ALIASES:
        return _TEAM_TITLE_ALIASES[key]
    parts = [p for p in re.split(r"[\s\-]+", key) if len(p) >= 3]
    return tuple(dict.fromkeys([key, *parts]))


def _title_mentions_any(title_norm: str, tokens: Tuple[str, ...]) -> bool:
    for tok in tokens:
        if len(tok) >= 4 and tok in title_norm:
            return True
        if len(tok) >= 3 and re.search(rf"\b{re.escape(tok)}\b", title_norm):
            return True
    return False


def headline_relevant_to_team(
    title: str,
    team: str,
    opponent: Optional[str] = None,
) -> bool:
    """Drop roundup stories about other nations (e.g. Neymar/Brazil on a Haiti feed)."""
    t = _norm(title)
    team_toks = _team_title_tokens(team)
    if _title_mentions_any(t, team_toks):
        return True
    if not opponent:
        return False
    opp_toks = _team_title_tokens(opponent)
    for left, right in ((team_toks, opp_toks), (opp_toks, team_toks)):
        left_p = "|".join(re.escape(x) for x in left if len(x) >= 3)
        right_p = "|".join(re.escape(x) for x in right if len(x) >= 3)
        if left_p and right_p and re.search(rf"({left_p})\s+vs\.?\s+({right_p})", t):
            return True
    return False


def filter_headlines_for_team(
    headlines: List[Dict[str, str]],
    team: str,
    opponent: Optional[str] = None,
) -> List[Dict[str, str]]:
    return [
        h for h in headlines
        if headline_relevant_to_team(h.get("title", ""), team, opponent=opponent)
    ]


def _ncfg(key: str, default: Any) -> Any:
    return get_config(f"squad_news.news.{key}", default)


def _norm(text: str) -> str:
    n = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return n.lower().strip()


def _team_query(team: str) -> str:
    key = _norm(team)
    if key in _TEAM_QUERY:
        return _TEAM_QUERY[key]
    return f'"{team}" World Cup 2026 injury OR suspended OR "ruled out" OR squad'


def _cache_path(kind: str, team: str) -> Path:
    safe = re.sub(r"[^a-z0-9]+", "_", _norm(team))
    return _CACHE_DIR / f"news_{kind}_{safe}.json"


def _read_cache(path: Path, ttl_h: float) -> Optional[Any]:
    if not path.exists():
        return None
    age_h = (time.time() - path.stat().st_mtime) / 3600.0
    if age_h > ttl_h:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_cache(path: Path, data: Any) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError as e:
        logger.debug("News cache write failed: %s", e)


def _parse_rss(xml_bytes: bytes, limit: int) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return out
    for item in root.findall(".//item")[:limit]:
        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        pub = item.findtext("pubDate") or ""
        if title:
            out.append({"title": title.strip(), "link": link.strip(), "pub_date": pub.strip()})
    return out


def _fetch_google_news(team: str) -> List[Dict[str, str]]:
    if not bool(_ncfg("google_rss", True)):
        return []
    ttl_h = float(_ncfg("cache_ttl_hours", 3))
    path = _cache_path("google", team)
    cached = _read_cache(path, ttl_h)
    if cached is not None:
        return cached

    q = quote_plus(_team_query(team))
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=int(_ncfg("timeout", 15)))
        resp.raise_for_status()
        limit = int(_ncfg("max_headlines", 12))
        items = _parse_rss(resp.content, limit)
        _write_cache(path, items)
        return items
    except requests.RequestException as e:
        logger.debug("Google News RSS failed for %s: %s", team, e)
        return []


def _fetch_bbc_football(team: str) -> List[Dict[str, str]]:
    if not bool(_ncfg("bbc_rss", True)):
        return []
    ttl_h = float(_ncfg("cache_ttl_hours", 3))
    path = _cache_path("bbc", team)
    cached = _read_cache(path, ttl_h)
    if cached is not None:
        return cached

    url = "https://feeds.bbci.co.uk/sport/football/rss.xml"
    tokens = {_norm(team)}
    parts = team.split()
    if len(parts) > 1:
        tokens.add(_norm(parts[-1]))
    if _norm(team) == "united states":
        tokens.update({"usmnt", "usa", "u.s.", "american"})

    try:
        resp = requests.get(url, headers=_HEADERS, timeout=int(_ncfg("timeout", 15)))
        resp.raise_for_status()
        all_items = _parse_rss(resp.content, 80)
        matched = []
        for it in all_items:
            t = _norm(it["title"])
            if any(tok in t for tok in tokens if len(tok) >= 3):
                if any(k in t for k in ("injur", "suspens", "squad", "lineup", "world cup", "out")):
                    matched.append(it)
        limit = int(_ncfg("max_headlines", 12))
        matched = matched[:limit]
        _write_cache(path, matched)
        return matched
    except requests.RequestException as e:
        logger.debug("BBC RSS failed: %s", e)
        return []


def _roster_tokens(team: str) -> List[Tuple[str, str]]:
    """(display_name, match_token) for squad players — used to spot names in headlines."""
    try:
        from ingestion.wc_squads import roster_name_tokens, wc_squad_players

        wc_tokens = roster_name_tokens(team)
        if wc_tokens:
            return wc_tokens
        from ingestion.squad_value import _download_players, _resolve_tm_country

        df = _download_players()
        cutoff = int(get_config("squad_value.season_cutoff", 2024))
        if "last_season" in df.columns:
            df = df[df["last_season"] >= cutoff]
        countries = set(df["country_of_citizenship"].dropna().unique())
        tm_country = _resolve_tm_country(team, countries)
        if not tm_country:
            return []
        grp = df[df["country_of_citizenship"] == tm_country].sort_values(
            "market_value_in_eur", ascending=False
        )
        top_n = int(get_config("squad_value.top_n_players", 23))
        out: List[Tuple[str, str]] = []
        seen = set()
        for row in grp.head(top_n).itertuples():
            name = str(getattr(row, "name", "") or "")
            if not name:
                continue
            parts = name.split()
            token = parts[-1] if len(parts) >= 2 else name
            key = _norm(token)
            if len(key) < 3 or key in seen:
                continue
            seen.add(key)
            out.append((name, token))
        return out
    except Exception as e:
        logger.debug("Roster tokens failed for %s: %s", team, e)
        return []


def _players_in_headline(title: str, roster: List[Tuple[str, str]]) -> List[str]:
    t = _norm(title)
    found = []
    seen = set()
    for full, token in roster:
        tok = _norm(token)
        parts = _norm(full).split()
        matched = False
        if len(parts) >= 2:
            rev = f"{parts[-1]} {parts[0]}"
            if _norm(full) in t or rev in t:
                matched = True
            elif parts[-1] == tok:
                # Shared/ambiguous surnames: require first name too (e.g. Quinten vs Jurrien Timber).
                if (
                    re.search(rf"\b{re.escape(parts[0])}\b", t)
                    and re.search(rf"\b{re.escape(parts[-1])}\b", t)
                ):
                    matched = True
            elif len(tok) >= 4 and re.search(rf"\b{re.escape(tok)}\b", t):
                matched = True
        elif len(tok) >= 3 and re.search(rf"\b{re.escape(tok)}\b", t):
            matched = True
        if matched and full not in seen:
            seen.add(full)
            found.append(full)
    return found


def _player_status_in_headline(title: str, pname: str) -> Optional[str]:
    """Per-player OUT/IN signal from local context around the player's name."""
    tl = title.lower()
    parts = _norm(pname).split()
    tokens = {parts[-1], parts[0]} if len(parts) >= 2 else {parts[0]}
    tokens = {t for t in tokens if len(t) >= 3}
    if not tokens:
        return None

    best_idx = -1
    for tok in tokens:
        m = re.search(rf"\b{re.escape(tok)}\b", tl)
        if m:
            best_idx = m.start()
            break
    if best_idx < 0:
        return None

    window = tl[max(0, best_idx - 55): min(len(tl), best_idx + 55)]
    out_hit = any(p in window for p in _OUT_PHRASES)
    in_hit = any(p in window for p in _IN_PHRASES)
    for tok in tokens:
        if re.search(rf"{re.escape(tok)}\s+out\b", window):
            out_hit = True
        if re.search(rf"\bin,?\s+{re.escape(tok)}\b", window):
            in_hit = True
        if re.search(rf"{re.escape(tok)}[^.]{{0,30}}?\bin\b", window):
            in_hit = True
    if in_hit and not out_hit:
        return "in"
    if out_hit:
        return "out"
    return None


def _headline_reason(title: str) -> str:
    t = title.lower()
    if "suspend" in t:
        return "suspension"
    if "doubt" in t:
        return "doubtful"
    if "injur" in t:
        return "injury"
    return "news"


def extract_unavailable_from_headlines(
    team: str,
    headlines: List[Dict[str, str]],
) -> List[Dict[str, Any]]:
    """Conservative parse: only players linked to strong OUT phrases in headlines."""
    roster = _roster_tokens(team)
    if not roster:
        return []

    unavailable: Dict[str, Dict[str, Any]] = {}
    available: set = set()

    for h in headlines:
        title = h.get("title", "")
        players = _players_in_headline(title, roster)
        if not players:
            continue

        for pname in players:
            status = _player_status_in_headline(title, pname)
            if status == "in":
                available.add(pname)
                unavailable.pop(pname, None)
            elif status == "out":
                unavailable[pname] = {
                    "name": pname,
                    "reason": _headline_reason(title),
                    "source_headline": title[:140],
                }

    for pname in available:
        unavailable.pop(pname, None)

    from ingestion.wc_squads import is_in_wc_squad

    return [
        p for p in unavailable.values()
        if is_in_wc_squad(team, str(p.get("name", "")))
    ]


def fetch_team_headlines(
    team: str,
    opponent: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Merged recent headlines from all enabled news sources."""
    if not bool(_ncfg("enabled", True)):
        return []
    seen_titles = set()
    merged: List[Dict[str, str]] = []
    for fetch in (_fetch_google_news, _fetch_bbc_football):
        for h in fetch(team):
            key = h.get("title", "")
            if key and key not in seen_titles:
                seen_titles.add(key)
                merged.append({**h, "source": fetch.__name__.replace("_fetch_", "")})
    merged = filter_headlines_for_team(merged, team, opponent=opponent)
    return merged[: int(_ncfg("max_headlines", 12))]


def fetch_news_unavailable(team: str) -> List[Dict[str, Any]]:
    """Players flagged OUT from scraped/RSS news headlines."""
    headlines = fetch_team_headlines(team)
    return extract_unavailable_from_headlines(team, headlines)
