"""Live squad news: injuries, suspensions, and unavailability.

Sources (merged, best available first):
  1. Manual overrides in data/injuries.json (always wins)
  2. API-Football injuries endpoint (optional — set API_FOOTBALL_KEY in .env)
  3. Google News RSS + BBC Sport RSS (free, no key — headline scraping)
  4. Transfermarkt player values used to estimate impact of missing players

When ``players_out`` is listed, attack/concede multipliers are estimated from
each missing player's Transfermarkt market value and position.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_INJURIES = _PROJECT_ROOT / "data" / "injuries.json"
_CACHE_DIR = _PROJECT_ROOT / "cache"
_REFRESH_META_PATH = _CACHE_DIR / "injuries_refresh.json"

_API_BASE = "https://v3.football.api-sports.io"
_WC_LEAGUE = 1
_WC_SEASON = 2026

_INJURY_CACHE: Optional[List[Dict[str, Any]]] = None
_INJURY_CACHE_AT: float = 0.0


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"squad_news.{key}", default)


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return n.lower().strip()


def _injuries_path() -> Path:
    rel = get_config("factors.injuries.file", "data/injuries.json")
    return _PROJECT_ROOT / rel


def _save_injuries_file(teams: Dict[str, Any]) -> None:
    path = _injuries_path()
    payload: Dict[str, Any] = {"teams": teams}
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
            for k, v in existing.items():
                if k.startswith("_") and k not in payload:
                    payload[k] = v
        except (OSError, json.JSONDecodeError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_refresh_meta() -> Dict[str, Any]:
    try:
        with open(_REFRESH_META_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_refresh_meta(meta: Dict[str, Any]) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(_REFRESH_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _news_allowed() -> bool:
    return bool(_cfg("news.enabled", False)) or bool(_cfg("news.fill_gaps_at_predict", True))


def _ensure_api_cache(force: bool = False) -> List[Dict[str, Any]]:
    global _INJURY_CACHE, _INJURY_CACHE_AT
    ttl_s = float(_cfg("cache_ttl_hours", 6)) * 3600.0
    if force or _INJURY_CACHE is None or (time.time() - _INJURY_CACHE_AT) > ttl_s:
        _INJURY_CACHE = _fetch_api_injuries()
        _INJURY_CACHE_AT = time.time()
    return _INJURY_CACHE or []


def _gather_live_absences(team: str, api_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """Best live absence list for one team: API-Football, then news RSS."""
    api_out = _parse_api_team_injuries(api_rows, team)
    if api_out:
        return api_out, "api-football"
    if _news_allowed():
        try:
            from ingestion.news_scraper import fetch_news_unavailable

            news_out = fetch_news_unavailable(team)
            if news_out:
                return news_out, "news-rss"
        except Exception as e:
            logger.debug("News scrape skipped for %s: %s", team, e)
    return [], ""


def invalidate_injury_cache() -> None:
    """Clear in-memory API injury cache (after file save)."""
    global _INJURY_CACHE, _INJURY_CACHE_AT
    _INJURY_CACHE = None
    _INJURY_CACHE_AT = 0.0


def _api_key() -> Optional[str]:
    env = str(_cfg("api_key_env", "API_FOOTBALL_KEY"))
    return os.getenv(env) or os.getenv("APISPORTS_KEY")


def _load_manual() -> Dict[str, Any]:
    rel = get_config("factors.injuries.file", "data/injuries.json")
    path = _PROJECT_ROOT / rel
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("teams", {}) or {}
    except (OSError, json.JSONDecodeError):
        return {}


def _lookup_manual(team: str, manual: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for k, v in manual.items():
        if k.startswith("_"):
            continue
        if _norm(k) == _norm(team) and isinstance(v, dict):
            return dict(v)
    return None


def _fetch_api_injuries() -> List[Dict[str, Any]]:
    """All WC 2026 injuries from API-Football, or [] if no key / failure."""
    key = _api_key()
    if not key or not bool(_cfg("api_football.enabled", True)):
        return []
    ttl_h = float(_cfg("cache_ttl_hours", 6))
    cache_path = _CACHE_DIR / "api_football_injuries.json"
    if cache_path.exists():
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_h <= ttl_h:
            try:
                with open(cache_path, encoding="utf-8") as f:
                    return json.load(f).get("response", [])
            except (OSError, json.JSONDecodeError):
                pass

    headers = {"x-apisports-key": key}
    try:
        resp = requests.get(
            f"{_API_BASE}/injuries",
            headers=headers,
            params={"league": _WC_LEAGUE, "season": _WC_SEASON},
            timeout=int(_cfg("timeout", 20)),
        )
        if resp.status_code != 200:
            logger.debug("API-Football injuries HTTP %s", resp.status_code)
            return []
        data = resp.json()
        rows = data.get("response") or []
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        logger.debug("Cached %d API-Football injury records", len(rows))
        return rows
    except requests.RequestException as e:
        logger.debug("API-Football injuries fetch failed: %s", e)
        return []


def _player_value_lookup() -> Dict[str, Tuple[float, str]]:
    """Normalized player name -> (market_value_eur, position bucket)."""
    try:
        from ingestion.squad_value import _download_players, _is_attacker

        df = _download_players()
    except Exception:
        return {}
    out: Dict[str, Tuple[float, str]] = {}
    for row in df.itertuples():
        name = getattr(row, "name", None)
        val = getattr(row, "market_value_in_eur", None)
        if not name or val is None:
            continue
        pos = "attack" if _is_attacker(getattr(row, "position", ""), getattr(row, "sub_position", "")) else "other"
        key = _norm(str(name))
        out[key] = (float(val), pos)
        # also store last-name token for fuzzy match
        parts = key.split()
        if len(parts) > 1:
            out[parts[-1]] = (float(val), pos)
    return out


def _match_player_value(name: str, lookup: Dict[str, Tuple[float, str]]) -> Tuple[float, str]:
    key = _norm(name)
    if key in lookup:
        return lookup[key]
    parts = key.split()
    if parts and parts[-1] in lookup:
        return lookup[parts[-1]]
    for lk, val in lookup.items():
        if key in lk or lk in key:
            return val
    return 0.0, "other"


def _mults_from_players_out(
    players_out: List[Dict[str, Any]],
    squad_value_eur: Optional[float],
) -> Tuple[float, float, str]:
    """Estimate attack_mult and concede_mult from missing players."""
    if not players_out:
        return 1.0, 1.0, ""
    lookup = _player_value_lookup()
    squad_val = float(squad_value_eur or 0.0)
    if squad_val <= 0:
        squad_val = 1.0

    atk_loss = def_loss = 0.0
    names = []
    for p in players_out:
        pname = str(p.get("name", p.get("player", "")))
        if not pname:
            continue
        val, bucket = _match_player_value(pname, lookup)
        reason = str(p.get("reason", p.get("type", "out")))
        pos = str(p.get("position", bucket)).lower()
        is_att = bucket == "attack" or any(x in pos for x in ("forward", "attack", "winger", "midfield"))
        is_def = any(x in pos for x in ("defend", "back", "keeper", "goal"))
        share = val / squad_val if val > 0 else 0.02
        if is_att:
            atk_loss += share * 1.2
        elif is_def:
            def_loss += share * 1.0
        else:
            atk_loss += share * 0.4
            def_loss += share * 0.4
        names.append(f"{pname} ({reason})")

    w = float(_cfg("value_impact_weight", 0.65))
    atk_mult = max(0.7, 1.0 - w * min(atk_loss, 0.35))
    conc_mult = max(0.7, 1.0 + w * min(def_loss, 0.35))
    detail = "; ".join(names[:5])
    if len(names) > 5:
        detail += f" +{len(names) - 5} more"
    return atk_mult, conc_mult, detail


def _parse_api_team_injuries(rows: List[Dict[str, Any]], team: str) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        t = row.get("team") or {}
        tname = t.get("name", "")
        if _norm(tname) != _norm(team):
            continue
        player = row.get("player") or {}
        pname = player.get("name", "")
        if not pname:
            continue
        reason = (row.get("player") or {}).get("reason") or row.get("type") or "out"
        fixture = row.get("fixture") or {}
        out.append({
            "name": pname,
            "reason": str(reason),
            "position": player.get("type", ""),
            "fixture": fixture.get("id"),
        })
    return out


def _filter_players_out_to_squad(
    team: str,
    players_out: List[Dict[str, Any]],
    *,
    as_of=None,
) -> List[Dict[str, Any]]:
    from ingestion.wc_squads import is_in_wc_squad

    return [
        p for p in players_out
        if is_in_wc_squad(team, str(p.get("name", p.get("player", ""))), as_of=as_of)
    ]


def _player_out_on_match_day(player: Dict[str, Any], as_of: date) -> bool:
    """True if injury/absence applies on ``as_of`` (optional from/until dates)."""
    from ingestion.wc_squads import _parse_as_of

    from_d = _parse_as_of(player.get("from") or player.get("effective_from"))
    until_d = _parse_as_of(player.get("until") or player.get("effective_until"))
    if from_d and as_of < from_d:
        return False
    if until_d and as_of >= until_d:
        return False
    return True


def get_team_availability(team: str, *, as_of=None) -> Dict[str, Any]:
    """Merged availability for one team on match day: players out + multipliers."""
    from ingestion.wc_squads import _parse_as_of

    match_day = as_of if isinstance(as_of, date) else _parse_as_of(as_of)
    if match_day is None:
        match_day = date.today()

    manual_all = _load_manual()
    manual = _lookup_manual(team, manual_all) or {}

    players_out: List[Dict[str, Any]] = list(manual.get("players_out") or [])
    players_out = [p for p in players_out if _player_out_on_match_day(p, match_day)]
    players_out = _filter_players_out_to_squad(team, players_out, as_of=match_day)
    source = str(manual.get("source") or ("manual" if players_out else ""))
    updated_at = manual.get("updated_at")
    headlines: List[Dict[str, str]] = []

    use_live = match_day >= date.today()

    # Live API-Football (optional) — only for today/future fixtures.
    global _INJURY_CACHE, _INJURY_CACHE_AT
    ttl_s = float(_cfg("cache_ttl_hours", 6)) * 3600.0
    api_out: List[Dict[str, Any]] = []
    if use_live:
        if _INJURY_CACHE is None or (time.time() - _INJURY_CACHE_AT) > ttl_s:
            _INJURY_CACHE = _fetch_api_injuries()
            _INJURY_CACHE_AT = time.time()
        api_out = _parse_api_team_injuries(_INJURY_CACHE or [], team)
        if api_out and not manual.get("players_out"):
            players_out = _filter_players_out_to_squad(team, api_out, as_of=match_day)
            source = "api-football" if not manual else "manual+api-football"

    # Free news RSS / scrape — only for today/future fixtures.
    if use_live and bool(_cfg("news.enabled", False)):
        try:
            from ingestion.news_scraper import fetch_news_unavailable, fetch_team_headlines

            headlines = fetch_team_headlines(team)
            news_out = fetch_news_unavailable(team)
            if news_out and not manual.get("players_out") and not api_out:
                players_out = _filter_players_out_to_squad(team, news_out, as_of=match_day)
                source = "news-rss"
            elif news_out and not players_out:
                players_out = _filter_players_out_to_squad(team, news_out, as_of=match_day)
                source = source or "news-rss"
        except Exception as e:
            logger.debug("News scrape skipped for %s: %s", team, e)

    from ingestion.squad_value import squad_strength

    sv = squad_strength(team, as_of=match_day)
    squad_val = sv.get("value_eur") if sv else None

    atk = float(manual.get("attack_mult")) if manual.get("attack_mult") is not None else None
    conc = float(manual.get("concede_mult")) if manual.get("concede_mult") is not None else None
    auto_detail = ""
    if players_out and (atk is None or conc is None):
        a_auto, c_auto, auto_detail = _mults_from_players_out(players_out, squad_val)
        if atk is None:
            atk = a_auto
        if conc is None:
            conc = c_auto
    if atk is None:
        atk = 1.0
    if conc is None:
        conc = 1.0

    clamp_min = float(get_config("factors.injuries.clamp_min", 0.7))
    clamp_max = float(get_config("factors.injuries.clamp_max", 1.3))
    atk = max(clamp_min, min(clamp_max, atk))
    conc = max(clamp_min, min(clamp_max, conc))

    note = str(manual.get("note", ""))
    detail = auto_detail or note
    return {
        "team": team,
        "players_out": players_out,
        "headlines": headlines,
        "attack_mult": atk,
        "concede_mult": conc,
        "source": source or ("manual" if manual else ""),
        "updated_at": updated_at,
        "detail": detail,
    }


def fetch_and_save_injuries() -> Dict[str, Any]:
    """Pull live injuries (API + news RSS) for all WC teams."""
    from ingestion.injury_refresh import refresh_injuries_for_teams
    from ingestion.worldcup import WorldCupFetcher

    teams = WorldCupFetcher().list_teams()
    result = refresh_injuries_for_teams(teams, force=True, save=True)
    invalidate_injury_cache()
    refreshed = result.get("refreshed", [])
    return {
        "teams_updated": len(refreshed),
        "refreshed": refreshed,
        "skipped_locked": result.get("skipped_locked", []),
        "no_live_data": result.get("no_live_data", []),
        "total_api_records": result.get("api_records", 0),
        "path": str(_injuries_path()),
    }


def ensure_injuries_fresh(teams: List[str], *, force: bool = False) -> Dict[str, Any]:
    """TTL-gated injury refresh (see ingestion.injury_refresh)."""
    from ingestion.injury_refresh import ensure_injuries_fresh as _fn

    return _fn(teams, force=force)


def refresh_injuries_for_teams(
    teams: List[str],
    *,
    force: bool = False,
    save: bool = True,
) -> Dict[str, Any]:
    """Pull live injuries for teams (see ingestion.injury_refresh)."""
    from ingestion.injury_refresh import refresh_injuries_for_teams as _fn

    return _fn(teams, force=force, save=save)


__all__ = [
    "ensure_injuries_fresh",
    "refresh_injuries_for_teams",
    "invalidate_injury_cache",
    "get_team_availability",
    "fetch_and_save_injuries",
]
