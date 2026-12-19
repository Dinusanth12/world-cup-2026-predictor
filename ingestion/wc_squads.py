"""Official FIFA World Cup 2026 squad rosters (26-man where known).

Used to filter Transfermarkt top-N-by-value lists down to actual tournament
squads. Data lives in data/wc_squads_2026.json; team keys match
WorldCupFetcher.list_teams() names (e.g. "Netherlands", "Japan").

When ``as_of`` (match date) is passed, pre-tournament replacements in
``_changes`` are applied so each fixture uses the roster active that day.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from utils import get_config

_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_PATH = _PROJECT_ROOT / "data" / "wc_squads_2026.json"

_CACHE: Optional[Dict[str, List[str]]] = None
_CHANGES_CACHE: Optional[Dict[str, List[Dict[str, Any]]]] = None


def _norm(text: str) -> str:
    n = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", n.lower().strip())


def _norm_team(team: str) -> str:
    try:
        from ingestion.worldcup import _norm as wc_norm

        return wc_norm(team)
    except Exception:
        return _norm(team)


def _squads_path() -> Path:
    rel = get_config("squad_value.wc_squads_file", "data/wc_squads_2026.json")
    return _PROJECT_ROOT / rel


def _load_raw_json() -> Dict[str, Any]:
    try:
        with open(_squads_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def load_wc_squads(*, force: bool = False) -> Dict[str, List[str]]:
    """Load {team_name: [player, ...]} current (final) squads from JSON."""
    global _CACHE
    if not force and _CACHE is not None:
        return _CACHE

    raw = _load_raw_json()
    out: Dict[str, List[str]] = {}
    for key, players in raw.items():
        if key.startswith("_") or not isinstance(players, list):
            continue
        out[key] = [str(p).strip() for p in players if str(p).strip()]

    _CACHE = out
    return out


def load_squad_changes(*, force: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Load {team: [{date, out[], in[]}, ...]} pre-tournament replacements."""
    global _CHANGES_CACHE
    if not force and _CHANGES_CACHE is not None:
        return _CHANGES_CACHE

    raw = _load_raw_json()
    changes = raw.get("_changes") or {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    if isinstance(changes, dict):
        for team, entries in changes.items():
            if not isinstance(entries, list):
                continue
            parsed: List[Dict[str, Any]] = []
            for e in entries:
                if not isinstance(e, dict):
                    continue
                d = e.get("date")
                if not d:
                    continue
                parsed.append({
                    "date": str(d),
                    "out": [str(x).strip() for x in (e.get("out") or []) if str(x).strip()],
                    "in": [str(x).strip() for x in (e.get("in") or []) if str(x).strip()],
                })
            if parsed:
                out[team] = sorted(parsed, key=lambda x: x["date"])
    _CHANGES_CACHE = out
    return out


def _team_squad_key(team: str, squads: Dict[str, List[str]]) -> Optional[str]:
    target = _norm_team(team)
    for key in squads:
        if _norm_team(key) == target:
            return key
    return None


def _parse_as_of(as_of: Optional[Union[date, str]]) -> Optional[date]:
    if as_of is None:
        return None
    if isinstance(as_of, date):
        return as_of
    s = str(as_of).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            from datetime import datetime

            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    try:
        from ingestion.match_calendar import parse_wc_date

        return parse_wc_date(s)
    except Exception:
        return None


def _roster_remove(roster: List[str], name: str) -> None:
    roster[:] = [p for p in roster if not _names_match(p, name)]


def _roster_add(roster: List[str], name: str) -> None:
    if not any(_names_match(p, name) for p in roster):
        roster.append(name)


def wc_squad_players(
    team: str,
    *,
    as_of: Optional[Union[date, str]] = None,
) -> Optional[List[str]]:
    """Return the WC squad active on ``as_of`` (match day), or current roster when omitted."""
    if not bool(get_config("squad_value.use_wc_roster", True)):
        return None

    squads = load_wc_squads()
    key = _team_squad_key(team, squads)
    if key is None:
        return None
    current = squads.get(key)
    if not current:
        return None

    match_day = _parse_as_of(as_of)
    if match_day is None:
        return list(current)

    roster = list(current)
    changes = load_squad_changes().get(key) or load_squad_changes().get(team) or []
    for ch in sorted(changes, key=lambda x: x["date"], reverse=True):
        ch_day = _parse_as_of(ch["date"])
        if ch_day is None or ch_day <= match_day:
            continue
        for pname in ch.get("in") or []:
            _roster_remove(roster, pname)
        for pname in ch.get("out") or []:
            _roster_add(roster, pname)

    return roster


def wc_squad_roster_limit(
    team: str,
    *,
    default: int = 23,
    as_of: Optional[Union[date, str]] = None,
) -> int:
    """How many squad players to use for TM-backed metrics (full WC roster when known)."""
    roster = wc_squad_players(team, as_of=as_of)
    return len(roster) if roster else default


def _names_match(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    if na in nb or nb in na:
        return True
    pa, pb = na.split(), nb.split()
    if len(pa) >= 2 and len(pb) >= 2:
        if pa[-1] == pb[-1] and pa[0] == pb[0]:
            return True
        if pa[-1] == pb[-1] and (pa[0].startswith(pb[0][:3]) or pb[0].startswith(pa[0][:3])):
            return True
        if pa[-1] == pb[-1] and pa[0] != pb[0]:
            return False
    if len(pa) >= 2 and pa[-1] == nb:
        return True
    if len(pb) >= 2 and pb[-1] == na:
        return True
    return False


def is_in_wc_squad(
    team: str,
    player_name: str,
    *,
    as_of: Optional[Union[date, str]] = None,
) -> bool:
    """True when player_name fuzzy-matches someone on the WC roster for that day."""
    roster = wc_squad_players(team, as_of=as_of)
    if roster is None:
        return True
    if not player_name:
        return False
    for pname in roster:
        if _names_match(player_name, pname):
            return True
    return False


def filter_to_wc_squad(
    team: str,
    players: Union[List[Any], Any],
    *,
    name_getter=None,
    as_of: Optional[Union[date, str]] = None,
) -> Union[List[Any], Any]:
    """Keep only players on the WC roster for ``as_of`` (DataFrame or list)."""
    roster = wc_squad_players(team, as_of=as_of)
    if roster is None:
        return players

    import pandas as pd

    if isinstance(players, pd.DataFrame):
        if players.empty:
            return players

        def _row_name(row) -> str:
            for col in ("name", "player_name"):
                if col in row.index and row[col]:
                    return str(row[col]).strip()
            first = str(row.get("first_name", "") or "").strip()
            last = str(row.get("last_name", "") or "").strip()
            return f"{first} {last}".strip()

        keep = [
            idx for idx, row in players.iterrows()
            if any(_names_match(_row_name(row), p) for p in roster)
        ]
        return players.loc[keep].copy() if keep else players.iloc[0:0].copy()

    out: List[Any] = []
    for item in players:
        if name_getter is not None:
            nm = name_getter(item)
        elif isinstance(item, dict):
            nm = str(item.get("name") or item.get("player_name") or "")
            if not nm:
                nm = f"{item.get('first_name', '')} {item.get('last_name', '')}".strip()
        else:
            nm = str(getattr(item, "name", "") or "")
        if any(_names_match(nm, p) for p in roster):
            out.append(item)
    return out


def roster_name_tokens(
    team: str,
    *,
    as_of: Optional[Union[date, str]] = None,
) -> List[tuple]:
    """(display_name, match_token) pairs for headline matching."""
    roster = wc_squad_players(team, as_of=as_of)
    if not roster:
        return []
    out: List[tuple] = []
    seen = set()
    for name in roster:
        parts = name.split()
        token = parts[-1] if len(parts) >= 2 else name
        key = _norm(token)
        if len(key) < 3 or key in seen:
            continue
        seen.add(key)
        out.append((name, token))
    return out


def invalidate_wc_squad_cache() -> None:
    global _CACHE, _CHANGES_CACHE
    _CACHE = None
    _CHANGES_CACHE = None


__all__ = [
    "load_wc_squads",
    "load_squad_changes",
    "wc_squad_players",
    "wc_squad_roster_limit",
    "is_in_wc_squad",
    "filter_to_wc_squad",
    "roster_name_tokens",
    "invalidate_wc_squad_cache",
]
