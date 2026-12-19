"""Live score enrichment — WC API + optional ESPN + manual overrides."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional

from utils import get_config

logger = logging.getLogger(__name__)


def _norm_team(name: str) -> str:
    from ingestion.worldcup import _norm

    return _norm(name)


def format_score_line(home: str, away: str, home_goals: int, away_goals: int) -> str:
    """Home-first score with team names, e.g. 'Netherlands 2-1 Japan'."""
    return f"{home} {int(home_goals)}-{int(away_goals)} {away}"


def is_in_progress(wc_ctx: dict) -> bool:
    if wc_ctx.get("finished"):
        return False
    if wc_ctx.get("in_progress"):
        return True
    te = str(wc_ctx.get("time_elapsed") or "").strip().lower()
    if te in ("", "scheduled", "upcoming", "not started"):
        return False
    if te == "finished":
        return False
    if wc_ctx.get("home_goals") is not None and wc_ctx.get("away_goals") is not None:
        return True
    return te in ("live", "ht", "half") or te.isdigit() or bool(re.search(r"\d+", te))


def parse_minute_from_elapsed(time_elapsed: Any, *, default: int = 60) -> int:
    te = str(time_elapsed or "").strip().lower()
    if te in ("", "scheduled", "upcoming", "not started", "finished"):
        return default
    if "half" in te or te == "ht":
        return 45
    if te.isdigit():
        return max(0, min(int(te), 120))
    m = re.search(r"(\d+)", te)
    if m:
        return max(0, min(int(m.group(1)), 120))
    if te == "live":
        return default
    return default


def match_status_text(wc_ctx: dict, home: str, away: str) -> str:
    if wc_ctx.get("finished"):
        score = wc_ctx.get("score_line") or wc_ctx.get("score")
        return f"FINAL {score}" if score else "FINAL"
    if is_in_progress(wc_ctx):
        line = wc_ctx.get("score_line")
        if not line and wc_ctx.get("home_goals") is not None:
            line = format_score_line(home, away, wc_ctx["home_goals"], wc_ctx["away_goals"])
        minute = wc_ctx.get("live_minute")
        if line and minute is not None:
            return f"LIVE {line} ({minute}')"
        if line:
            return f"LIVE {line}"
        return "LIVE"
    return "UPCOMING"


def _override_key(home: str, away: str) -> str:
    return f"{_norm_team(home)}|{_norm_team(away)}"


def get_manual_override(home: str, away: str) -> Optional[Dict[str, Any]]:
    """Config/CLI override for a fixture (home_goals always = fixture home side)."""
    from models.inplay_sim import _CLI_LIVE_OVERRIDE

    if _CLI_LIVE_OVERRIDE:
        return dict(_CLI_LIVE_OVERRIDE)

    overrides = get_config("live_scores.overrides") or {}
    if not isinstance(overrides, dict):
        return None
    key = _override_key(home, away)
    raw = overrides.get(key)
    if raw is None:
        for k, v in overrides.items():
            if "|" in str(k) and _override_key(*str(k).split("|", 1)) == key:
                raw = v
                break
    if not isinstance(raw, dict):
        return None
    return dict(raw)


def _espn_final_result(home: str, away: str, match_date: date) -> Optional[Dict[str, Any]]:
    """Full-time score from ESPN when the WC API has not marked the game finished."""
    if not bool(get_config("live_scores.espn_enrich", True)):
        return None
    try:
        from ingestion.espn_stats import _fetch_scoreboard, _names_match

        for event in _fetch_scoreboard(match_date):
            comps = event.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            stype = (comp.get("status") or {}).get("type") or {}
            completed = bool(stype.get("completed")) or str(stype.get("state") or "").lower() == "post"
            if not completed:
                continue
            names = {(c.get("team") or {}).get("displayName", "") for c in comp.get("competitors") or []}
            if not any(_names_match(n, home) for n in names):
                continue
            if not any(_names_match(n, away) for n in names):
                continue
            h_goals = a_goals = None
            for c in comp.get("competitors") or []:
                name = (c.get("team") or {}).get("displayName", "")
                try:
                    sc = int(c.get("score"))
                except (TypeError, ValueError):
                    continue
                if _names_match(name, home):
                    h_goals = sc
                elif _names_match(name, away):
                    a_goals = sc
            if h_goals is None or a_goals is None:
                continue
            return {
                "home_goals": h_goals,
                "away_goals": a_goals,
                "finished": True,
                "source": "espn",
            }
    except Exception:
        return None
    return None


def _espn_live_state(home: str, away: str, match_date: date) -> Optional[Dict[str, Any]]:
    if not bool(get_config("live_scores.espn_enrich", True)):
        return None
    try:
        from ingestion.espn_stats import _fetch_scoreboard, _names_match

        for event in _fetch_scoreboard(match_date):
            comps = event.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            competitors = comp.get("competitors") or []
            names = {(c.get("team") or {}).get("displayName", "") for c in competitors}
            if not any(_names_match(n, home) for n in names):
                continue
            if not any(_names_match(n, away) for n in names):
                continue

            status = comp.get("status") or {}
            stype = status.get("type") or {}
            state = str(stype.get("state") or "").lower()
            if state in ("pre", "") and not stype.get("completed"):
                desc = str(stype.get("description") or "").lower()
                if "scheduled" in desc or state == "pre":
                    continue
            if bool(stype.get("completed")) or state == "post":
                continue

            h_goals = a_goals = None
            for c in competitors:
                name = (c.get("team") or {}).get("displayName", "")
                try:
                    sc = int(c.get("score"))
                except (TypeError, ValueError):
                    continue
                if _names_match(name, home):
                    h_goals = sc
                elif _names_match(name, away):
                    a_goals = sc

            minute = parse_minute_from_elapsed(status.get("displayClock"), default=60)
            clock = status.get("clock")
            if isinstance(clock, (int, float)) and clock > 0:
                minute = max(minute, int(clock // 60))

            in_prog = state == "in" or (
                not stype.get("completed") and state not in ("pre", "post")
            )
            if h_goals is None or a_goals is None:
                continue
            return {
                "home_goals": h_goals,
                "away_goals": a_goals,
                "minute": minute,
                "in_progress": in_prog,
                "source": "espn",
            }
    except Exception:
        return None
    return None


def enrich_fixture_context(ctx: dict, home: str, away: str) -> dict:
    """Apply manual override, ESPN full-time/live, then format score line."""
    if not ctx:
        return ctx

    out = dict(ctx)
    home = out.get("home_team") or home
    away = out.get("away_team") or away
    match_date = out.get("match_date")

    finished = bool(out.get("finished"))
    te = str(out.get("time_elapsed") or "").strip().lower()
    has_score = out.get("home_goals") is not None and out.get("away_goals") is not None
    in_prog = (not finished) and (
        has_score or te in ("live", "ht", "half") or te.isdigit() or bool(re.search(r"\d+", te))
    )
    out["in_progress"] = in_prog

    override = get_manual_override(home, away)
    if override:
        if override.get("home_goals") is not None:
            out["home_goals"] = int(override["home_goals"])
        if override.get("away_goals") is not None:
            out["away_goals"] = int(override["away_goals"])
        if override.get("minute") is not None:
            out["live_minute"] = int(override["minute"])
            out["time_elapsed"] = str(override["minute"])
        elif override.get("time_elapsed") is not None:
            out["time_elapsed"] = override["time_elapsed"]
        out["score_source"] = "override"
        out["in_progress"] = not finished and out.get("home_goals") is not None
    elif isinstance(match_date, date):
        if not finished:
            final = _espn_final_result(home, away, match_date)
            if final:
                out["home_goals"] = final["home_goals"]
                out["away_goals"] = final["away_goals"]
                out["finished"] = True
                out["time_elapsed"] = "finished"
                out["in_progress"] = False
                out["score_source"] = "espn"
                finished = True
            else:
                live = _espn_live_state(home, away, match_date)
                if live and live.get("in_progress"):
                    out["home_goals"] = live["home_goals"]
                    out["away_goals"] = live["away_goals"]
                    out["in_progress"] = True
                    out["score_source"] = "espn"
                    if live.get("minute") is not None:
                        out["live_minute"] = live["minute"]
                        out["time_elapsed"] = str(live["minute"])

    if out.get("home_goals") is not None and out.get("away_goals") is not None:
        hg, ag = int(out["home_goals"]), int(out["away_goals"])
        out["score"] = f"{hg}-{ag}"
        out["score_line"] = format_score_line(home, away, hg, ag)

    if out.get("live_minute") is None and out.get("in_progress"):
        out["live_minute"] = parse_minute_from_elapsed(out.get("time_elapsed"), default=60)

    return out


def sync_finished_games_from_espn(games: List[Dict[str, Any]]) -> int:
    """Patch WC game rows from ESPN full-time results; returns count updated."""
    if not bool(get_config("live_scores.espn_sync_finished", True)):
        return 0
    from ingestion.worldcup import _is_finished, _parse_date

    today = date.today()
    updated = 0
    for g in games:
        if _is_finished(g):
            continue
        home = g.get("home_team_name_en", "")
        away = g.get("away_team_name_en", "")
        md = _parse_date(g.get("local_date", ""))
        if not home or not away or md is None or md > today:
            continue
        final = _espn_final_result(home, away, md)
        if not final:
            continue
        g["home_score"] = str(final["home_goals"])
        g["away_score"] = str(final["away_goals"])
        g["finished"] = "TRUE"
        g["time_elapsed"] = "finished"
        updated += 1
        logger.info(
            "ESPN sync: %s vs %s -> %s-%s",
            home, away, final["home_goals"], final["away_goals"],
        )
    return updated
