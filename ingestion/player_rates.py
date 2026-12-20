"""Per-player rate table — API-Football primary, Transfermarkt fallback."""

from __future__ import annotations

import io
import logging
import os
import time
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_API_BASE = "https://v3.football.api-sports.io"
_CACHE_DIR = Path(__file__).parent.parent / "cache"
_RATE_CACHE: Dict[str, Dict[str, Any]] = {}
_RATE_CACHE_AT: Dict[str, float] = {}


@dataclass
class PlayerRateRow:
    name: str
    team: str
    minutes: float
    apps: float
    goals_pg: float = 0.0
    assists_pg: float = 0.0
    shots_pg: float = 0.0
    sot_pg: float = 0.0
    tackles_pg: float = 0.0
    fouls_pg: float = 0.0
    yellow_pg: float = 0.0
    source: str = "prior"

    @property
    def has_rates(self) -> bool:
        return self.source != "prior" and self.minutes >= 90.0


# Transfermarkt appearance totals, cached in-process.
_APPEARANCES_CACHE: Dict[int, Any] = {}
_APPEARANCES_AT: float = 0.0
_APPEARANCES_TTL_S = 72 * 3600.0


def _load_appearance_totals() -> Dict[int, Tuple[float, float, float, float, float]]:
    """{player_id: (goals, assists, yellow_cards, minutes, apps)} in recent window."""
    global _APPEARANCES_CACHE, _APPEARANCES_AT
    ttl = _APPEARANCES_TTL_S
    if _APPEARANCES_CACHE and (time.time() - _APPEARANCES_AT) < ttl:
        return _APPEARANCES_CACHE

    from ingestion.squad_value import _acfg, _load_appearances_bytes

    if not bool(_acfg("enabled", True)):
        _APPEARANCES_CACHE = {}
        _APPEARANCES_AT = time.time()
        return {}

    try:
        import pandas as pd

        raw = _load_appearances_bytes()
        df = pd.read_csv(
            io.BytesIO(raw),
            compression="gzip",
            usecols=["player_id", "date", "goals", "assists", "yellow_cards", "minutes_played"],
        )
    except Exception as e:
        logger.debug("Player appearance stats unavailable: %s", e)
        _APPEARANCES_CACHE = {}
        _APPEARANCES_AT = time.time()
        return {}

    since = str(_acfg("since", "2023-08-01"))
    df = df[df["date"] >= since]
    if df.empty:
        _APPEARANCES_CACHE = {}
        _APPEARANCES_AT = time.time()
        return {}

    df = df.fillna({"goals": 0, "assists": 0, "yellow_cards": 0, "minutes_played": 0})
    grp = df.groupby("player_id").agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        yellow=("yellow_cards", "sum"),
        minutes=("minutes_played", "sum"),
    )
    out = {
        int(pid): (float(r.goals), float(r.assists), float(r.yellow), float(r.minutes), 1.0)
        for pid, r in grp.iterrows()
    }
    _APPEARANCES_CACHE = out
    _APPEARANCES_AT = time.time()
    return out


def _player_name(rec: Dict[str, Any]) -> str:
    for col in ("name", "player_name"):
        if rec.get(col):
            return str(rec[col]).strip()
    first = str(rec.get("first_name", "") or "").strip()
    last = str(rec.get("last_name", "") or "").strip()
    return f"{first} {last}".strip() or "?"


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"player_rates.{key}", default)


def _api_key() -> Optional[str]:
    env = str(get_config("squad_news.api_key_env", "API_FOOTBALL_KEY"))
    return os.getenv(env) or os.getenv("APISPORTS_KEY")


def _norm(name: str) -> str:
    return unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").lower().strip()


def _team_id(team: str, headers: dict) -> Optional[int]:
    from ingestion.match_stats import _team_id as _tid
    return _tid(team, headers)


def _parse_player_stat_block(block: List[Dict[str, Any]], team: str) -> Dict[str, Dict[str, float]]:
    """{player_name: {shots, sot, tackles, fouls, yellow, minutes}} from fixture players."""
    out: Dict[str, Dict[str, float]] = {}
    for side in block:
        tname = (side.get("team") or {}).get("name", "")
        if _norm(tname) != _norm(team):
            continue
        for pl in side.get("players") or []:
            name = (pl.get("player") or {}).get("name", "")
            if not name:
                continue
            for row in pl.get("statistics") or []:
                games = row.get("games") or {}
                try:
                    mins = float(games.get("minutes") or 0)
                except (TypeError, ValueError):
                    mins = 0.0
                if mins <= 0:
                    continue
                shots_blk = row.get("shots") or {}
                tackles_blk = row.get("tackles") or {}
                fouls_blk = row.get("fouls") or {}
                cards_blk = row.get("cards") or {}
                stats = {
                    "shots": float(shots_blk.get("total") or 0),
                    "sot": float(shots_blk.get("on") or 0),
                    "tackles": float(tackles_blk.get("total") or tackles_blk.get("blocks") or 0),
                    "fouls": float(fouls_blk.get("committed") or fouls_blk.get("drawn") or 0),
                    "yellow": float(cards_blk.get("yellow") or 0),
                }
                prev = out.get(name, {"minutes": 0.0})
                prev["minutes"] = prev.get("minutes", 0.0) + mins
                for k, v in stats.items():
                    prev[k] = prev.get(k, 0.0) + v
                out[name] = prev
    return out


def _api_player_rates(team: str, before_date: Optional[date]) -> Dict[str, PlayerRateRow]:
    if not bool(_cfg("api_enabled", True)):
        return {}
    key = _api_key()
    if not key:
        return {}

    cache_key = f"{_norm(team)}|{before_date}"
    ttl = float(_cfg("cache_ttl_hours", 12)) * 3600.0
    now = time.time()
    if cache_key in _RATE_CACHE and (now - _RATE_CACHE_AT.get(cache_key, 0)) < ttl:
        return _RATE_CACHE[cache_key]

    headers = {"x-apisports-key": key}
    tid = _team_id(team, headers)
    if not tid:
        return {}

    n = int(_cfg("lookback_fixtures", 5))
    try:
        resp = requests.get(
            f"{_API_BASE}/fixtures",
            headers=headers,
            params={"team": tid, "last": n, "status": "FT"},
            timeout=int(_cfg("timeout", 20)),
        )
        if resp.status_code != 200:
            return {}
    except Exception as e:
        logger.debug("API player fixtures failed for %s: %s", team, e)
        return {}

    accum: Dict[str, Dict[str, float]] = {}
    apps: Dict[str, int] = {}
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
        try:
            presp = requests.get(
                f"{_API_BASE}/fixtures/players",
                headers=headers,
                params={"fixture": fid},
                timeout=int(_cfg("timeout", 20)),
            )
            if presp.status_code != 200:
                continue
            block = presp.json().get("response") or []
            parsed = _parse_player_stat_block(block, team)
            for name, st in parsed.items():
                row = accum.setdefault(name, {})
                row["minutes"] = row.get("minutes", 0.0) + st.get("minutes", 0.0)
                for k in ("shots", "sot", "tackles", "fouls", "yellow"):
                    row[k] = row.get(k, 0.0) + st.get(k, 0.0)
                apps[name] = apps.get(name, 0) + 1
        except Exception:
            continue

    out: Dict[str, PlayerRateRow] = {}
    min_mins = float(_cfg("min_minutes", 180))
    for name, st in accum.items():
        mins = float(st.get("minutes", 0.0))
        if mins < min_mins:
            continue
        per90 = 90.0 / mins
        out[name] = PlayerRateRow(
            name=name,
            team=team,
            minutes=mins,
            apps=float(apps.get(name, 1)),
            shots_pg=st.get("shots", 0.0) * per90,
            sot_pg=st.get("sot", 0.0) * per90,
            tackles_pg=st.get("tackles", 0.0) * per90,
            fouls_pg=st.get("fouls", 0.0) * per90,
            yellow_pg=st.get("yellow", 0.0) * per90,
            source="api-football",
        )

    _RATE_CACHE[cache_key] = out
    _RATE_CACHE_AT[cache_key] = now
    return out


def _tm_player_rates(team: str, as_of=None) -> Dict[str, PlayerRateRow]:
    """Yellow + G+A per 90 from Transfermarkt appearances (club proxy)."""
    if not bool(_cfg("tm_enabled", True)):
        return {}
    try:
        from ingestion.squad_value import _top_squad_players
    except Exception:
        return {}

    squad = _top_squad_players(team, as_of=as_of)
    if squad.empty:
        return {}
    apps = _load_appearance_totals()
    min_mins = float(get_config("squad_value.attacking.min_minutes", 600))
    out: Dict[str, PlayerRateRow] = {}
    for rec in squad.to_dict("records"):
        name = _player_name(rec)
        pid = rec.get("player_id")
        try:
            pid_i = int(pid)
        except (TypeError, ValueError):
            continue
        if pid_i not in apps:
            continue
        goals, assists, yellow, mins, _ = apps[pid_i]
        if mins < min_mins:
            continue
        per90 = 90.0 / mins
        out[name.lower()] = PlayerRateRow(
            name=name,
            team=team,
            minutes=float(mins),
            apps=1.0,
            goals_pg=goals * per90,
            assists_pg=assists * per90,
            yellow_pg=yellow * per90,
            source="transfermarkt",
        )
    return out


def team_player_rates(
    team: str,
    before_date: Optional[date] = None,
) -> Dict[str, PlayerRateRow]:
    """Merged rate table keyed by normalized player name."""
    api_rows: Dict[str, PlayerRateRow] = {}
    try:
        from runtime_perf import is_fast_predict, fast_cfg
        skip_api = is_fast_predict() and bool(fast_cfg("skip_player_rates_api", True))
    except Exception:
        skip_api = False
    if not skip_api:
        api_rows = _api_player_rates(team, before_date)
    tm_rows = _tm_player_rates(team, as_of=before_date)
    blend = float(_cfg("api_blend_weight", 0.75))

    merged: Dict[str, PlayerRateRow] = {}
    for key, row in tm_rows.items():
        merged[key] = row
    for key, api_row in {_norm(r.name): r for r in api_rows.values()}.items():
        tm = merged.get(key)
        if tm is None:
            merged[key] = api_row
            continue
        w = blend if api_row.has_rates else 0.0
        merged[key] = PlayerRateRow(
            name=tm.name,
            team=team,
            minutes=max(tm.minutes, api_row.minutes),
            apps=max(tm.apps, api_row.apps),
            goals_pg=(1 - w) * tm.goals_pg + w * api_row.goals_pg,
            assists_pg=(1 - w) * tm.assists_pg + w * api_row.assists_pg,
            shots_pg=api_row.shots_pg if api_row.shots_pg else 0.0,
            sot_pg=api_row.sot_pg if api_row.sot_pg else 0.0,
            tackles_pg=api_row.tackles_pg if api_row.tackles_pg else 0.0,
            fouls_pg=api_row.fouls_pg if api_row.fouls_pg else 0.0,
            yellow_pg=(1 - w) * tm.yellow_pg + w * api_row.yellow_pg if api_row.yellow_pg else tm.yellow_pg,
            source="api+tm" if api_row.has_rates else tm.source,
        )
    return merged


def lookup_player_rate(
    name: str,
    team: str,
    before_date: Optional[date] = None,
) -> Optional[PlayerRateRow]:
    table = team_player_rates(team, before_date)
    return table.get(_norm(name))
