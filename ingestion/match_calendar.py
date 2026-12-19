"""Shared match-calendar helpers (rest days, last fixture venue)."""

from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional


def parse_wc_date(local_date: str) -> Optional[date]:
    try:
        return datetime.strptime(local_date.split()[0], "%m/%d/%Y").date()
    except (ValueError, AttributeError, IndexError):
        return None


def last_match_before(team: str, match_date: Optional[date], wc, hist) -> Optional[date]:
    if match_date is None:
        return None
    from ingestion.history import _fold

    target = _fold(team)
    candidates: List[date] = []

    if wc is not None:
        try:
            for g in wc.fetch_games():
                d = parse_wc_date(g.get("local_date", ""))
                if d is None or d >= match_date:
                    continue
                if target in (
                    _fold(g.get("home_team_name_en", "")),
                    _fold(g.get("away_team_name_en", "")),
                ):
                    candidates.append(d)
        except Exception:
            pass

    if hist is not None:
        try:
            rm = hist.recent_matches(team, before_date=match_date, max_matches=1)
            if rm:
                d = datetime.strptime(rm[0]["date"], "%Y-%m-%d").date()
                candidates.append(d)
        except Exception:
            pass

    return max(candidates) if candidates else None


def rest_days_for_team(team: str, match_date: Optional[date], wc, hist) -> Optional[int]:
    last = last_match_before(team, match_date, wc, hist)
    if last is None or match_date is None:
        return None
    return (match_date - last).days


def last_wc_stadium_id(team: str, match_date: date, wc) -> Optional[str]:
    if wc is None:
        return None
    from ingestion.history import _fold

    target = _fold(team)
    best: Optional[date] = None
    sid: Optional[str] = None
    try:
        for g in wc.fetch_games():
            d = parse_wc_date(g.get("local_date", ""))
            if d is None or d >= match_date:
                continue
            if target not in (
                _fold(g.get("home_team_name_en", "")),
                _fold(g.get("away_team_name_en", "")),
            ):
                continue
            if best is None or d > best:
                best = d
                raw = g.get("stadium_id")
                sid = str(raw) if raw is not None else None
    except Exception:
        return None
    return sid
