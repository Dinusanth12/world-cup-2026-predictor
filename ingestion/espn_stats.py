"""Match statistics from ESPN's public soccer API (no API key).

Finished World Cup 2026 games return **actual** shots, corners, and cards.
For upcoming fixtures we average each team's recent international matches
(found via martj42 dates, then looked up on ESPN scoreboards).
"""

from __future__ import annotations

import json
import logging
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent.parent / "cache" / "espn"
_SCOREBOARD_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
_SUMMARY_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}

ESPN_ALIASES = {
    "united states": "united states",
    "usa": "united states",
    "us": "united states",
    "south korea": "south korea",
    "korea republic": "south korea",
    "bosnia and herzegovina": "bosnia-herzegovina",
    "czechia": "czech republic",
    "cote d'ivoire": "ivory coast",
    "curacao": "curacao",
}


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"match_stats.espn.{key}", default)


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    n = n.lower().strip().replace("&", "and")
    return ESPN_ALIASES.get(n, n)


def _names_match(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    return na in nb or nb in na


def _headers() -> Dict[str, str]:
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }


def _date_yyyymmdd(d: date) -> str:
    return d.strftime("%Y%m%d")


def _stat_map(competitor: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in competitor.get("statistics") or []:
        name = str(row.get("name", "")).lower()
        val = row.get("displayValue")
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if name == "totalshots":
            out["shots"] = num
        elif name in ("shottarget", "shotsontarget", "shotsontargets", "shotsontarget"):
            out["sot"] = num
        elif name == "woncorners":
            out["corners"] = num
        elif name in ("yellowcards",):
            out["yellow"] = num
        elif name in ("redcards",):
            out["red"] = num
        elif name == "totalgoals":
            out["goals"] = num
        elif name in ("foulscommitted",):
            out["fouls"] = num
        elif name in ("totaltackles", "effectivetackles"):
            out["tackles"] = num
    return out


def _parse_side_stats(box_team: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    key_map = {
        "totalshots": "shots",
        "shottarget": "sot",
        "shotsontarget": "sot",
        "woncorners": "corners",
        "yellowcards": "yellow",
        "redcards": "red",
        "totaltackles": "tackles",
        "tackles": "tackles",
        "effectivetackles": "tackles",
        "foulscommitted": "fouls",
        "foulssuffered": "fouls_won",
        "foulswon": "fouls_won",
    }
    for row in box_team.get("statistics") or []:
        name = str(row.get("name", "")).lower()
        key = key_map.get(name)
        if not key:
            continue
        try:
            out[key] = float(row.get("displayValue"))
        except (TypeError, ValueError):
            pass
    return out


def _match_goals(summary: Dict[str, Any], home_name: str, away_name: str) -> Tuple[Optional[int], Optional[int]]:
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    h_goals = a_goals = None
    for c in comp.get("competitors") or []:
        name = (c.get("team") or {}).get("displayName", "")
        try:
            goals = int(c.get("score"))
        except (TypeError, ValueError):
            goals = None
        if _names_match(name, home_name):
            h_goals = goals
        elif _names_match(name, away_name):
            a_goals = goals
    return h_goals, a_goals


def _for_against_sample(
    team_for: Dict[str, float],
    opp_for: Dict[str, float],
    *,
    gf: Optional[float] = None,
    ga: Optional[float] = None,
) -> Dict[str, float]:
    """Map one team's box-score row + opponent row into for/against averages."""
    fouls_committed = float(team_for.get("fouls", 0.0))
    fouls_won = float(team_for.get("fouls_won") or opp_for.get("fouls", 0.0))
    return {
        "gf": float(gf if gf is not None else team_for.get("goals", 0.0)),
        "ga": float(ga if ga is not None else 0.0),
        "shots_for": float(team_for.get("shots", 0.0)),
        "shots_against": float(opp_for.get("shots", 0.0)),
        "sot_for": float(team_for.get("sot", 0.0)),
        "sot_against": float(opp_for.get("sot", 0.0)),
        "corners_for": float(team_for.get("corners", 0.0)),
        "corners_against": float(opp_for.get("corners", 0.0)),
        "fouls_committed": fouls_committed,
        "fouls_won": fouls_won,
        "yellow_for": float(team_for.get("yellow", 0.0)),
        "yellow_against": float(opp_for.get("yellow", 0.0)),
        "red_for": float(team_for.get("red", 0.0)),
        "red_against": float(opp_for.get("red", 0.0)),
        "tackles_for": float(team_for.get("tackles", 0.0)),
        "tackles_against": float(opp_for.get("tackles", 0.0)),
    }


def _fetch_scoreboard(d: date) -> List[Dict[str, Any]]:
    key = _date_yyyymmdd(d)
    ttl = float(_cfg("cache_ttl_hours", 6)) * 3600.0
    now = time.time()
    if key in _SCOREBOARD_CACHE and (now - _SCOREBOARD_CACHE[key][0]) < ttl:
        return _SCOREBOARD_CACHE[key][1]

    disk = _CACHE_DIR / f"scoreboard_{key}.json"
    if disk.exists() and (now - disk.stat().st_mtime) < ttl:
        try:
            events = json.loads(disk.read_text(encoding="utf-8"))
            _SCOREBOARD_CACHE[key] = (now, events)
            return events
        except (OSError, json.JSONDecodeError):
            pass

    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"
    try:
        resp = requests.get(url, params={"dates": key}, headers=_headers(), timeout=int(_cfg("timeout", 20)))
        if resp.status_code != 200:
            logger.debug("ESPN scoreboard %s -> %s", key, resp.status_code)
            events = []
        else:
            events = resp.json().get("events") or []
    except Exception as e:
        logger.debug("ESPN scoreboard failed for %s: %s", key, e)
        events = []

    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk.write_text(json.dumps(events), encoding="utf-8")
    except OSError:
        pass
    _SCOREBOARD_CACHE[key] = (now, events)
    return events


def _fetch_summary(event_id: str) -> Optional[Dict[str, Any]]:
    ttl = float(_cfg("cache_ttl_hours", 6)) * 3600.0
    now = time.time()
    if event_id in _SUMMARY_CACHE and (now - _SUMMARY_CACHE[event_id][0]) < ttl:
        return _SUMMARY_CACHE[event_id][1]

    disk = _CACHE_DIR / f"summary_{event_id}.json"
    if disk.exists() and (now - disk.stat().st_mtime) < ttl:
        try:
            data = json.loads(disk.read_text(encoding="utf-8"))
            _SUMMARY_CACHE[event_id] = (now, data)
            return data
        except (OSError, json.JSONDecodeError):
            pass

    url = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/summary"
    try:
        resp = requests.get(url, params={"event": event_id}, headers=_headers(), timeout=int(_cfg("timeout", 20)))
        if resp.status_code != 200:
            return None
        data = resp.json()
    except Exception as e:
        logger.debug("ESPN summary failed for %s: %s", event_id, e)
        return None

    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass
    _SUMMARY_CACHE[event_id] = (now, data)
    return data


def find_event_id(home: str, away: str, match_date: date) -> Optional[str]:
    """Locate the ESPN event id for a WC fixture on a given date."""
    for event in _fetch_scoreboard(match_date):
        comps = event.get("competitions") or []
        if not comps:
            continue
        competitors = comps[0].get("competitors") or []
        names = {c.get("homeAway"): (c.get("team") or {}).get("displayName", "") for c in competitors}
        h_name, a_name = names.get("home", ""), names.get("away", "")
        if _names_match(h_name, home) and _names_match(a_name, away):
            return str(event.get("id"))
        if _names_match(h_name, away) and _names_match(a_name, home):
            return str(event.get("id"))
    return None


def _stats_from_summary(data: Dict[str, Any], home: str, away: str):
    """Return (home_stats, away_stats, home_goals, away_goals) from summary JSON."""
    box = data.get("boxscore") or {}
    teams = box.get("teams") or []
    if len(teams) >= 2:
        parsed: List[Tuple[str, Dict[str, float], Optional[int]]] = []
        for tm in teams:
            name = (tm.get("team") or {}).get("displayName", "")
            side_stats = _parse_side_stats(tm)
            score = None
            for comp in (data.get("header") or {}).get("competitions") or []:
                for c in comp.get("competitors") or []:
                    if _names_match((c.get("team") or {}).get("displayName", ""), name):
                        try:
                            score = int(c.get("score"))
                        except (TypeError, ValueError):
                            score = None
            parsed.append((name, side_stats, score))

        home_row = away_row = None
        for name, st, sc in parsed:
            if _names_match(name, home):
                home_row = (st, sc)
            elif _names_match(name, away):
                away_row = (st, sc)
        if home_row and away_row:
            return home_row[0], away_row[0], home_row[1], away_row[1]

    comp = ((data.get("header") or {}).get("competitions") or [{}])[0]
    h_stats = a_stats = {}
    h_goals = a_goals = None
    for c in comp.get("competitors") or []:
        name = (c.get("team") or {}).get("displayName", "")
        st = _stat_map(c)
        try:
            goals = int(c.get("score"))
        except (TypeError, ValueError):
            goals = st.get("goals")
        if _names_match(name, home):
            h_stats, h_goals = st, goals
        elif _names_match(name, away):
            a_stats, a_goals = st, goals
    return h_stats, a_stats, h_goals, a_goals


def fetch_actual_stats(home: str, away: str, match_date: date):
    """Actual match stats from ESPN for a finished game, or None."""
    if not bool(_cfg("enabled", True)):
        return None
    eid = find_event_id(home, away, match_date)
    if not eid:
        return None
    summary = _fetch_summary(eid)
    if not summary:
        return None
    h_st, a_st, h_g, a_g = _stats_from_summary(summary, home, away)
    if not h_st.get("shots") and not a_st.get("shots"):
        return None

    from models.match_stats import MatchStatsEstimate

    def _sot(st, shots):
        if st.get("sot") is not None:
            return float(st["sot"])
        return float(shots) * 0.34

    def _tk(st, shots):
        if st.get("tackles") is not None:
            return float(st["tackles"])
        return float(shots) * 1.6

    hs, as_ = float(h_st.get("shots", 0)), float(a_st.get("shots", 0))
    return MatchStatsEstimate(
        home_goals=float(h_g if h_g is not None else 0),
        away_goals=float(a_g if a_g is not None else 0),
        home_shots=hs,
        away_shots=as_,
        home_sot=_sot(h_st, hs),
        away_sot=_sot(a_st, as_),
        home_corners=float(h_st.get("corners", 0)),
        away_corners=float(a_st.get("corners", 0)),
        home_tackles=_tk(h_st, hs),
        away_tackles=_tk(a_st, as_),
        home_yellow=float(h_st.get("yellow", 0)),
        away_yellow=float(a_st.get("yellow", 0)),
        home_red=float(h_st.get("red", 0)),
        away_red=float(a_st.get("red", 0)),
        source="espn",
        kind="actual",
    )


def _team_stats_on_date(team: str, d: date) -> Optional[Dict[str, float]]:
    """One team's box-score row from any ESPN match on that date involving them."""
    row = _team_for_against_on_date(team, d)
    return row[0] if row else None


def _team_for_against_on_date(
    team: str, d: date,
) -> Optional[Tuple[Dict[str, float], Dict[str, float], Optional[int], Optional[int]]]:
    """(team for-stats, opponent for-stats, team goals, opponent goals) from ESPN."""
    for event in _fetch_scoreboard(d):
        eid = str(event.get("id"))
        comps = event.get("competitions") or []
        if not comps:
            continue
        competitors = comps[0].get("competitors") or []
        names = [(c.get("team") or {}).get("displayName", "") for c in competitors]
        if not any(_names_match(n, team) for n in names):
            continue
        summary = _fetch_summary(eid)
        if not summary:
            continue
        parsed: List[Tuple[str, Dict[str, float], Optional[int]]] = []
        comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
        score_by_name: Dict[str, Optional[int]] = {}
        for c in comp.get("competitors") or []:
            name = (c.get("team") or {}).get("displayName", "")
            try:
                score_by_name[name] = int(c.get("score"))
            except (TypeError, ValueError):
                score_by_name[name] = None
        for tm in (summary.get("boxscore") or {}).get("teams") or []:
            name = (tm.get("team") or {}).get("displayName", "")
            st = _parse_side_stats(tm)
            if st:
                parsed.append((name, st, score_by_name.get(name)))
        if len(parsed) < 2:
            continue
        team_row = opp_row = None
        team_goals = opp_goals = None
        for name, st, sc in parsed:
            if _names_match(name, team):
                team_row, team_goals = st, sc
            else:
                opp_row, opp_goals = st, sc
        if team_row and opp_row:
            return team_row, opp_row, team_goals, opp_goals
    return None


def _wc_espn_samples(team: str, before_date: Optional[date]) -> List[Dict[str, float]]:
    """Finished WC 2026 games on ESPN involving this team."""
    samples: List[Dict[str, float]] = []
    try:
        from ingestion.worldcup import WorldCupFetcher

        wc = WorldCupFetcher()
        for g in wc.all_fixtures(finished_only=True):
            home = g.get("home_team_name_en", "")
            away = g.get("away_team_name_en", "")
            if not (_names_match(home, team) or _names_match(away, team)):
                continue
            d = wc.fixture_context(home, away).get("match_date")
            if not isinstance(d, date) or (before_date and d >= before_date):
                continue
            row = _team_stats_on_date(team, d)
            if row:
                samples.append(row)
    except Exception as e:
        logger.debug("WC ESPN samples skipped: %s", e)
    return samples


def _hist_goal_samples(team: str, before_date: Optional[date], hist, n_target: int) -> List[Dict[str, float]]:
    """GF/GA-only samples from martj42 when box-score feeds miss friendlies."""
    if hist is None:
        return []
    samples: List[Dict[str, float]] = []
    for m in hist.recent_matches(team, before_date=before_date, max_matches=n_target * 2):
        d = m.get("date")
        if isinstance(d, str):
            try:
                d = date.fromisoformat(d)
            except ValueError:
                continue
        if not isinstance(d, date):
            continue
        if before_date and d >= before_date:
            continue
        gf = m.get("gf", m.get("goals_for"))
        ga = m.get("ga", m.get("goals_against"))
        if gf is None or ga is None:
            continue
        samples.append({
            "gf": float(gf),
            "ga": float(ga),
            "shots_for": 0.0,
            "shots_against": 0.0,
            "sot_for": 0.0,
            "sot_against": 0.0,
            "corners_for": 0.0,
            "corners_against": 0.0,
            "fouls_committed": 0.0,
            "fouls_won": 0.0,
            "yellow_for": 0.0,
            "yellow_against": 0.0,
            "red_for": 0.0,
            "red_against": 0.0,
            "tackles_for": 0.0,
            "tackles_against": 0.0,
        })
        if len(samples) >= n_target:
            break
    return samples


def _espn_for_against_samples(team: str, before_date: Optional[date], hist) -> List[Dict[str, float]]:
    """Finished games with for/against stat rows."""
    samples: List[Dict[str, float]] = []
    try:
        from ingestion.worldcup import WorldCupFetcher

        wc = WorldCupFetcher()
        for g in wc.all_fixtures(finished_only=True):
            home = g.get("home_team_name_en", "")
            away = g.get("away_team_name_en", "")
            if not (_names_match(home, team) or _names_match(away, team)):
                continue
            d = wc.fixture_context(home, away).get("match_date")
            if not isinstance(d, date) or (before_date and d >= before_date):
                continue
            pair = _team_for_against_on_date(team, d)
            if not pair:
                continue
            team_row, opp_row, gf, ga = pair
            sample = _for_against_sample(team_row, opp_row, gf=gf, ga=ga)
            if sample not in samples:
                samples.append(sample)
    except Exception as e:
        logger.debug("WC ESPN for/against samples skipped: %s", e)

    n_target = int(_cfg("lookback_matches", 5))
    if hist is not None and len(samples) < n_target:
        for m in hist.recent_matches(team, before_date=before_date, max_matches=20):
            d = m.get("date")
            if isinstance(d, str):
                try:
                    d = date.fromisoformat(d)
                except ValueError:
                    continue
            if not isinstance(d, date):
                continue
            pair = _team_for_against_on_date(team, d)
            if pair:
                team_row, opp_row, gf, ga = pair
                if gf is None:
                    gf = float(m.get("gf", m.get("goals_for", 0)) or 0)
                if ga is None:
                    ga = float(m.get("ga", m.get("goals_against", 0)) or 0)
                sample = _for_against_sample(team_row, opp_row, gf=gf, ga=ga)
                if sample not in samples:
                    samples.append(sample)
            elif m.get("gf") is not None or m.get("goals_for") is not None:
                sample = {
                    "gf": float(m.get("gf", m.get("goals_for", 0)) or 0),
                    "ga": float(m.get("ga", m.get("goals_against", 0)) or 0),
                    "shots_for": 0.0,
                    "shots_against": 0.0,
                    "sot_for": 0.0,
                    "sot_against": 0.0,
                    "corners_for": 0.0,
                    "corners_against": 0.0,
                    "fouls_committed": 0.0,
                    "fouls_won": 0.0,
                    "yellow_for": 0.0,
                    "yellow_against": 0.0,
                    "red_for": 0.0,
                    "red_against": 0.0,
                    "tackles_for": 0.0,
                    "tackles_against": 0.0,
                }
                if sample not in samples:
                    samples.append(sample)
            if len(samples) >= n_target:
                break
    return samples


def team_betting_profile_espn(team: str, before_date: Optional[date], hist):
    """Full for/against profile from ESPN recent internationals."""
    if not bool(_cfg("enabled", True)):
        return None
    from ingestion.team_profiles import _profile_from_samples

    samples = _espn_for_against_samples(team, before_date, hist)
    if not samples:
        return None
    return _profile_from_samples(team, samples, "espn" if any(s.get("shots_for") for s in samples) else "history")


def team_recent_espn_profile(team: str, before_date: Optional[date], hist) -> Optional[Dict[str, float]]:
    """Average shots/corners/cards from recent internationals found on ESPN."""
    if not bool(_cfg("enabled", True)):
        return None
    n_target = int(_cfg("lookback_matches", 5))
    samples: List[Dict[str, float]] = _wc_espn_samples(team, before_date)

    if hist is not None and len(samples) < n_target:
        matches = hist.recent_matches(team, before_date=before_date, max_matches=20)
        for m in matches:
            d = m.get("date")
            if not isinstance(d, date):
                continue
            row = _team_stats_on_date(team, d)
            if row and row not in samples:
                samples.append(row)
            if len(samples) >= n_target:
                break
    if not samples:
        return None
    # Legacy "for-only" dict for match_stats blend compatibility.
    keys = set().union(*(s.keys() for s in samples))
    legacy = {k: sum(s.get(k, 0.0) for s in samples) / len(samples) for k in keys}
    fa_samples = _espn_for_against_samples(team, before_date, hist)
    if fa_samples:
        legacy["gf"] = sum(s["gf"] for s in fa_samples) / len(fa_samples)
        legacy["ga"] = sum(s["ga"] for s in fa_samples) / len(fa_samples)
        legacy["fouls"] = sum(s["fouls_committed"] for s in fa_samples) / len(fa_samples)
        legacy["sot"] = legacy.get("sot") or sum(s["sot_for"] for s in fa_samples) / len(fa_samples)
        legacy["corners_for"] = sum(s["corners_for"] for s in fa_samples) / len(fa_samples)
        legacy["corners_against"] = sum(s["corners_against"] for s in fa_samples) / len(fa_samples)
        legacy["corners"] = legacy.get("corners") or legacy["corners_for"]
    return legacy


def team_profile_pair(home: str, away: str, before_date: Optional[date], hist) -> Optional[Dict[str, Dict[str, float]]]:
    h = team_recent_espn_profile(home, before_date, hist)
    a = team_recent_espn_profile(away, before_date, hist)
    if not h and not a:
        return None
    return {"home": h or {}, "away": a or {}}
