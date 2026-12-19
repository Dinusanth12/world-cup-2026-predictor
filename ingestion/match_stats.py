"""Optional API-Football team stat profiles for match-stat forecasting."""

from __future__ import annotations

import logging
import os
import time
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_API_BASE = "https://v3.football.api-sports.io"
_CACHE_DIR = Path(__file__).parent.parent / "cache"
_PROFILE_CACHE: Dict[str, Dict[str, Any]] = {}
_PROFILE_CACHE_AT: Dict[str, float] = {}


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"match_stats.api.{key}", default)


def _api_key() -> Optional[str]:
    env = str(get_config("squad_news.api_key_env", "API_FOOTBALL_KEY"))
    return os.getenv(env) or os.getenv("APISPORTS_KEY")


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return n.lower().strip()


def _parse_stat_value(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.replace("%", "").strip())
        except ValueError:
            return None
    if isinstance(raw, dict):
        for k in ("total", "all", "home", "away"):
            if k in raw and raw[k] is not None:
                try:
                    return float(raw[k])
                except (TypeError, ValueError):
                    continue
    return None


def _extract_side_stats(stats_block: List[Dict[str, Any]], side: str) -> Dict[str, float]:
    """Parse API-Football /fixtures/statistics response for one team."""
    out: Dict[str, float] = {}
    key_map = {
        "total shots": "shots",
        "shots on goal": "sot",
        "shots on target": "sot",
        "corner kicks": "corners",
        "corner kick": "corners",
        "yellow cards": "yellow",
        "red cards": "red",
        "fouls": "fouls",
        "offsides": "offsides",
    }
    for row in stats_block:
        team_name = _norm((row.get("team") or {}).get("name", ""))
        if team_name != _norm(side):
            continue
        for item in row.get("statistics") or []:
            label = str(item.get("type", "")).lower().strip()
            val = _parse_stat_value(item.get("value"))
            if val is None:
                continue
            for needle, key in key_map.items():
                if needle in label:
                    out[key] = val
                    break
    return out


def _opponent_in_block(stats_block: List[Dict[str, Any]], team: str) -> Optional[str]:
    for row in stats_block:
        name = (row.get("team") or {}).get("name", "")
        if _norm(name) != _norm(team):
            return name
    return None


def _for_against_from_fixture(
    stats_block: List[Dict[str, Any]],
    team: str,
    *,
    gf: Optional[float],
    ga: Optional[float],
) -> Dict[str, float]:
    team_stats = _extract_side_stats(stats_block, team)
    opp_name = _opponent_in_block(stats_block, team)
    opp_stats = _extract_side_stats(stats_block, opp_name) if opp_name else {}
    fouls_committed = float(team_stats.get("fouls", 0.0))
    fouls_won = float(opp_stats.get("fouls", 0.0))
    return {
        "gf": float(gf if gf is not None else 0.0),
        "ga": float(ga if ga is not None else 0.0),
        "shots_for": float(team_stats.get("shots", 0.0)),
        "shots_against": float(opp_stats.get("shots", 0.0)),
        "sot_for": float(team_stats.get("sot", 0.0)),
        "sot_against": float(opp_stats.get("sot", 0.0)),
        "corners_for": float(team_stats.get("corners", 0.0)),
        "corners_against": float(opp_stats.get("corners", 0.0)),
        "fouls_committed": fouls_committed,
        "fouls_won": fouls_won,
        "yellow_for": float(team_stats.get("yellow", 0.0)),
        "yellow_against": float(opp_stats.get("yellow", 0.0)),
        "red_for": float(team_stats.get("red", 0.0)),
        "red_against": float(opp_stats.get("red", 0.0)),
        "tackles_for": 0.0,
        "tackles_against": 0.0,
    }


def _team_id(team: str, headers: dict) -> Optional[int]:
    cache_path = _CACHE_DIR / "api_football_team_ids.json"
    mapping: Dict[str, int] = {}
    try:
        import json
        if cache_path.exists():
            with open(cache_path, encoding="utf-8") as f:
                mapping = json.load(f).get("teams", {})
    except Exception:
        mapping = {}
    hit = mapping.get(_norm(team))
    if hit:
        return int(hit)

    resp = requests.get(
        f"{_API_BASE}/teams",
        headers=headers,
        params={"search": team.split()[0]},
        timeout=int(_cfg("timeout", 20)),
    )
    if resp.status_code != 200:
        return None
    for row in resp.json().get("response") or []:
        t = row.get("team") or {}
        if _norm(t.get("name", "")) == _norm(team) or _norm(team) in _norm(t.get("name", "")):
            tid = t.get("id")
            if tid:
                mapping[_norm(team)] = int(tid)
                try:
                    import json
                    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"teams": mapping}, f, indent=2)
                except Exception:
                    pass
                return int(tid)
    return None


def _recent_fixture_for_against(team: str, before_date: Optional[date], headers: dict) -> List[Dict[str, float]]:
    tid = _team_id(team, headers)
    if not tid:
        return []
    n = int(_cfg("lookback_fixtures", 5))
    resp = requests.get(
        f"{_API_BASE}/fixtures",
        headers=headers,
        params={"team": tid, "last": n, "status": "FT"},
        timeout=int(_cfg("timeout", 20)),
    )
    if resp.status_code != 200:
        return []
    rows: List[Dict[str, float]] = []
    for fx in resp.json().get("response") or []:
        fix = fx.get("fixture") or {}
        fix_date = (fix.get("date") or "")[:10]
        if before_date and fix_date:
            try:
                from datetime import datetime
                d = datetime.strptime(fix_date, "%Y-%m-%d").date()
                if d >= before_date:
                    continue
            except ValueError:
                pass
        fid = fix.get("id")
        if not fid:
            continue
        goals = fx.get("goals") or {}
        teams = fx.get("teams") or {}
        home_name = (teams.get("home") or {}).get("name", "")
        away_name = (teams.get("away") or {}).get("name", "")
        hg = goals.get("home")
        ag = goals.get("away")
        if _norm(home_name) == _norm(team):
            gf, ga = hg, ag
        elif _norm(away_name) == _norm(team):
            gf, ga = ag, hg
        else:
            gf = ga = None
        sresp = requests.get(
            f"{_API_BASE}/fixtures/statistics",
            headers=headers,
            params={"fixture": fid},
            timeout=int(_cfg("timeout", 20)),
        )
        if sresp.status_code != 200:
            continue
        block = sresp.json().get("response") or []
        parsed = _for_against_from_fixture(block, team, gf=gf, ga=ga)
        if parsed.get("shots_for") or parsed.get("gf"):
            rows.append(parsed)
    return rows


def _recent_fixture_stats(team: str, before_date: Optional[date], headers: dict) -> List[Dict[str, float]]:
    """Legacy for-only rows for match_stats blend."""
    return [
        {
            "shots": r["shots_for"],
            "sot": r["sot_for"],
            "corners": r["corners_for"],
            "yellow": r["yellow_for"],
            "red": r["red_for"],
            "fouls": r["fouls_committed"],
        }
        for r in _recent_fixture_for_against(team, before_date, headers)
    ]


def _avg_profile(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = set().union(*(r.keys() for r in rows))
    return {k: sum(r.get(k, 0.0) for r in rows) / len(rows) for k in keys}


def team_betting_profile_api(team: str, before_date: Optional[date] = None):
    """Full for/against profile from API-Football recent fixtures."""
    if not bool(_cfg("enabled", True)):
        return None
    key = _api_key()
    if not key:
        return None
    from ingestion.team_profiles import _profile_from_samples

    cache_key = f"fa|{_norm(team)}|{before_date}"
    ttl = float(_cfg("cache_ttl_hours", 12)) * 3600.0
    now = time.time()
    if cache_key in _PROFILE_CACHE and (now - _PROFILE_CACHE_AT.get(cache_key, 0)) < ttl:
        cached = _PROFILE_CACHE[cache_key]
        if isinstance(cached, dict) and cached.get("_profile"):
            return cached["_profile"]

    headers = {"x-apisports-key": key}
    rows = _recent_fixture_for_against(team, before_date, headers)
    prof = _profile_from_samples(team, rows, "api")
    if prof:
        _PROFILE_CACHE[cache_key] = {"_profile": prof}
        _PROFILE_CACHE_AT[cache_key] = now
    return prof


def team_stat_profile(team: str, before_date: Optional[date] = None) -> Optional[Dict[str, float]]:
    """Recent per-match averages for a national team, or None without API key."""
    if not bool(_cfg("enabled", True)):
        return None
    key = _api_key()
    if not key:
        return None

    cache_key = f"{_norm(team)}|{before_date}"
    ttl = float(_cfg("cache_ttl_hours", 12)) * 3600.0
    now = time.time()
    if cache_key in _PROFILE_CACHE and (now - _PROFILE_CACHE_AT.get(cache_key, 0)) < ttl:
        return _PROFILE_CACHE[cache_key]

    headers = {"x-apisports-key": key}
    rows = _recent_fixture_stats(team, before_date, headers)
    prof = _avg_profile(rows)
    if not prof:
        return None
    _PROFILE_CACHE[cache_key] = prof
    _PROFILE_CACHE_AT[cache_key] = now
    return prof


def team_profile_pair(
    home: str,
    away: str,
    before_date: Optional[date] = None,
) -> Optional[Dict[str, Dict[str, float]]]:
    """Home/away stat profiles for blending into match-stat forecasts."""
    h = team_stat_profile(home, before_date)
    a = team_stat_profile(away, before_date)
    if not h and not a:
        return None
    return {
        "home": h or {},
        "away": a or {},
    }
