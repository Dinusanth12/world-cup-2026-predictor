"""Injury auto-refresh for fixture teams (API-Football + news RSS → injuries.json)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from utils import get_config

_PROJECT_ROOT = Path(__file__).parent.parent
_CACHE_DIR = _PROJECT_ROOT / "cache"
_REFRESH_META_PATH = _CACHE_DIR / "injuries_refresh.json"


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"squad_news.{key}", default)


def _norm(name: str) -> str:
    import unicodedata

    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return n.lower().strip()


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


def _canonical_team_key(team: str, teams: Dict[str, Any]) -> str:
    for k in teams:
        if k.startswith("_"):
            continue
        if _norm(k) == _norm(team):
            return k
    return team


def refresh_injuries_for_teams(
    teams: List[str],
    *,
    force: bool = False,
    save: bool = True,
) -> Dict[str, Any]:
    """Pull live injuries and merge into data/injuries.json."""
    from ingestion.squad_news import (
        _gather_live_absences,
        _load_manual,
        _lookup_manual,
        _mults_from_players_out,
        _save_injuries_file,
        _ensure_api_cache,
    )
    from ingestion.squad_value import squad_strength

    unique: List[str] = []
    seen: set = set()
    for t in teams:
        key = _norm(t)
        if key and key not in seen:
            seen.add(key)
            unique.append(t)

    manual_all = _load_manual()
    updated = dict(manual_all)
    api_rows = _ensure_api_cache(force=force)
    refreshed: List[str] = []
    skipped_locked: List[str] = []
    no_live: List[str] = []

    for team in unique:
        entry = dict(_lookup_manual(team, updated) or {})
        if entry.get("locked"):
            skipped_locked.append(team)
            continue

        picked, src = _gather_live_absences(team, api_rows)
        if not picked:
            no_live.append(team)
            continue

        from ingestion.squad_news import _filter_players_out_to_squad

        picked = _filter_players_out_to_squad(team, picked)
        if not picked:
            no_live.append(team)
            continue

        sv = squad_strength(team)
        a, c, det = _mults_from_players_out(picked, sv.get("value_eur") if sv else None)
        entry["players_out"] = picked
        entry["attack_mult"] = round(a, 3)
        entry["concede_mult"] = round(c, 3)
        entry["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry["source"] = src
        entry["note"] = f"Auto {src} ({len(picked)} out): {det}"
        updated[_canonical_team_key(team, updated)] = entry
        refreshed.append(team)

    if save and refreshed:
        _save_injuries_file(updated)
        from ingestion.squad_news import invalidate_injury_cache

        invalidate_injury_cache()

    meta = _load_refresh_meta()
    meta["last_refresh"] = time.time()
    for t in refreshed:
        meta[_norm(t)] = time.time()
    _save_refresh_meta(meta)

    return {
        "refreshed": refreshed,
        "skipped_locked": skipped_locked,
        "no_live_data": no_live,
        "api_records": len(api_rows),
    }


def ensure_injuries_fresh(
    teams: List[str],
    *,
    force: bool = False,
) -> Dict[str, Any]:
    """TTL-gated injury refresh for fixture teams."""
    if not bool(_cfg("auto_refresh_at_predict", True)):
        return {"refreshed": [], "skipped": "disabled"}

    ttl_h = float(_cfg("refresh_ttl_hours", 1))
    ttl_s = ttl_h * 3600.0
    meta = _load_refresh_meta()
    now = time.time()

    if not force:
        due = []
        for t in teams:
            ts = meta.get(_norm(t), meta.get("last_refresh", 0))
            if now - float(ts or 0) >= ttl_s:
                due.append(t)
        if not due:
            return {"refreshed": [], "skipped": "fresh", "ttl_hours": ttl_h}
        teams = due

    return refresh_injuries_for_teams(teams, force=force, save=True)
