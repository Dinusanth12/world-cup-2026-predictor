"""World Cup 2026 data from worldcup26.ir (free, no API key).

Source: https://github.com/rezarahiminia/worldcup2026
Docs:  https://worldcup26.ir/api-docs
"""

import json
import logging
import os
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils import get_config
from .team_mapping import resolve_team_name

logger = logging.getLogger(__name__)

_SNAPSHOT_PATH = Path(__file__).parent.parent / "cache" / "wc_api_snapshot.json"

WC_ALIASES = {
    "usa": "united states",
    "us": "united states",
    "turkiye": "turkey",
    "cote d'ivoire": "ivory coast",
    "côte d'ivoire": "ivory coast",
    "korea republic": "south korea",
    "czechia": "czech republic",
    "curacao": "curacao",
    "democratic republic of the congo": "congo dr",
    "dr congo": "congo dr",
    "congo dr": "congo dr",
    "bosnia": "bosnia and herzegovina",
}

_GAMES_CACHE: Optional[List[Dict[str, Any]]] = None
_TEAMS_CACHE: Optional[List[Dict[str, Any]]] = None
_STADIUMS_CACHE: Optional[Dict[str, str]] = None
_CACHE_AT: float = 0.0
_CACHE_TTL = 300
_SNAPSHOT_WARNED = False

# WC 2026 stadium id -> host country (from worldcup26.ir /get/stadiums). Used
# to give a co-host genuine home advantage only when it plays in its OWN
# country. Hardcoded so host detection works offline / if the endpoint is down;
# refreshed from the live endpoint when available.
STADIUM_COUNTRY: Dict[str, str] = {
    "1": "Mexico", "2": "Mexico", "3": "Mexico",          # Azteca, Akron, BBVA
    "4": "United States", "5": "United States", "6": "United States",
    "7": "United States", "8": "United States", "9": "United States",
    "10": "United States", "11": "United States",
    "12": "Canada", "13": "Canada",                        # BMO, BC Place
    "14": "United States", "15": "United States", "16": "United States",
}


def _ascii_norm(text: str) -> str:
    n = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return n.lower().strip()


def _norm(name: str) -> str:
    n = _ascii_norm(resolve_team_name(name))
    return WC_ALIASES.get(n, n)


def _names_match(a: str, b: str) -> bool:
    return _norm(a) == _norm(b)


def _parse_date(local_date: str) -> Optional[date]:
    try:
        return datetime.strptime(local_date.split()[0], "%m/%d/%Y").date()
    except (ValueError, AttributeError):
        return None


def _is_finished(game: Dict[str, Any]) -> bool:
    return (
        str(game.get("finished", "")).upper() == "TRUE"
        and game.get("home_score") not in (None, "null", "")
        and game.get("away_score") not in (None, "null", "")
    )


def _has_teams(game: Dict[str, Any]) -> bool:
    return bool(game.get("home_team_name_en") and game.get("away_team_name_en"))


def invalidate_cache() -> None:
    """Drop in-memory WC fixture cache so the next fetch reloads API/snapshot."""
    global _GAMES_CACHE, _TEAMS_CACHE, _STADIUMS_CACHE, _CACHE_AT
    _GAMES_CACHE = None
    _TEAMS_CACHE = None
    _STADIUMS_CACHE = None
    _CACHE_AT = 0.0


class WorldCupFetcher:
    """Primary data source: WC 2026 fixtures, results, teams, groups."""

    def invalidate_cache(self) -> None:
        invalidate_cache()

    def __init__(self):
        self.base_url = get_config("apis.worldcup.base_url", "https://worldcup26.ir")
        self.timeout = get_config("apis.worldcup.timeout", 15)

    def _get(self, path: str, params: Optional[dict] = None) -> Any:
        try:
            r = requests.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            logger.debug("WC API request failed %s: %s", path, e)
            raise

    def _load_snapshot(self) -> Optional[Dict[str, Any]]:
        try:
            if _SNAPSHOT_PATH.exists():
                return json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.debug("WC snapshot read failed: %s", e)
        return None

    def _save_snapshot(self, games: List[Dict[str, Any]], teams: List[Dict[str, Any]]) -> None:
        try:
            _SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
            _SNAPSHOT_PATH.write_text(
                json.dumps({"games": games, "teams": teams}),
                encoding="utf-8",
            )
        except OSError as e:
            logger.debug("WC snapshot write failed: %s", e)

    def _refresh_cache(self) -> None:
        global _GAMES_CACHE, _TEAMS_CACHE, _STADIUMS_CACHE, _CACHE_AT, _SNAPSHOT_WARNED
        now = time.time()
        if _GAMES_CACHE is not None and (now - _CACHE_AT) < _CACHE_TTL:
            return
        games: List[Dict[str, Any]] = []
        teams: List[Dict[str, Any]] = []
        calibrating = os.environ.get("FIFA_CALIBRATE") == "1"
        if calibrating and bool(get_config("goal_model.calibrate.use_snapshot_only", True)):
            snap = self._load_snapshot()
            if snap:
                games = snap.get("games") or []
                teams = snap.get("teams") or []
                logger.debug(
                    "Calibration: using disk snapshot (%d games, %d teams)",
                    len(games), len(teams),
                )
        if not games:
            try:
                games = self._get("/get/games").get("games", [])
                teams = self._get("/get/teams").get("teams", [])
                if games and teams:
                    self._save_snapshot(games, teams)
            except requests.RequestException:
                snap = self._load_snapshot()
                if snap:
                    games = snap.get("games") or []
                    teams = snap.get("teams") or []
                    msg = "WC API unavailable — using disk snapshot (%d games, %d teams)"
                    if not _SNAPSHOT_WARNED:
                        logger.warning(msg, len(games), len(teams))
                        _SNAPSHOT_WARNED = True
                    else:
                        logger.debug(msg, len(games), len(teams))
                else:
                    raise
        if not games:
            raise RuntimeError("No World Cup fixture data (API down and no cache/wc_api_snapshot.json)")
        calibrating = os.environ.get("FIFA_CALIBRATE") == "1"
        skip_espn = calibrating and bool(get_config("goal_model.calibrate.skip_espn_sync", False))
        if not skip_espn:
            try:
                from ingestion.live_scores import sync_finished_games_from_espn

                n = sync_finished_games_from_espn(games)
                if n:
                    self._save_snapshot(games, teams)
                    logger.info("Synced %d finished game(s) from ESPN", n)
            except Exception as e:
                logger.debug("ESPN finished sync skipped: %s", e)
        _GAMES_CACHE = games
        _TEAMS_CACHE = teams
        # Refresh stadium->country from the live endpoint, but never lose the
        # hardcoded fallback if the call fails or returns nothing.
        if calibrating:
            _STADIUMS_CACHE = dict(STADIUM_COUNTRY)
        else:
            try:
                stadiums = self._get("/get/stadiums").get("stadiums", [])
                live = {
                    str(s.get("id")): s.get("country_en")
                    for s in stadiums
                    if s.get("id") is not None and s.get("country_en")
                }
                _STADIUMS_CACHE = {**STADIUM_COUNTRY, **live}
            except Exception as e:
                logger.debug(f"Stadium fetch failed, using hardcoded map: {e}")
                _STADIUMS_CACHE = dict(STADIUM_COUNTRY)
        _CACHE_AT = now
        logger.debug(f"WC API loaded: {len(games)} games, {len(teams)} teams")

    def stadium_country(self, stadium_id: Any) -> Optional[str]:
        """Host country for a stadium id (live map, hardcoded fallback)."""
        if stadium_id is None:
            return None
        key = str(stadium_id)
        if _STADIUMS_CACHE and key in _STADIUMS_CACHE:
            return _STADIUMS_CACHE[key]
        return STADIUM_COUNTRY.get(key)

    def fetch_games(self) -> List[Dict[str, Any]]:
        self._refresh_cache()
        return _GAMES_CACHE or []

    def fetch_teams(self) -> List[Dict[str, Any]]:
        self._refresh_cache()
        return _TEAMS_CACHE or []

    def resolve_wc_name(self, team_input: str) -> str:
        """Map any input to the official worldcup26.ir English team name."""
        target = _norm(team_input)
        for t in self.fetch_teams():
            name = t.get("name_en", "")
            codes = [
                t.get("fifa_code", ""),
                t.get("iso2", ""),
                t.get("id", ""),
            ]
            if _norm(name) == target:
                return name
            if any(_ascii_norm(str(c)) == target for c in codes if c):
                return name
        return resolve_team_name(team_input)

    def list_teams(self) -> List[str]:
        return sorted(t.get("name_en", "") for t in self.fetch_teams() if t.get("name_en"))

    def find_fixture(self, team_a: str, team_b: str) -> Optional[Dict[str, Any]]:
        a, b = self.resolve_wc_name(team_a), self.resolve_wc_name(team_b)
        for g in self.fetch_games():
            home = g.get("home_team_name_en", "")
            away = g.get("away_team_name_en", "")
            if (_names_match(a, home) and _names_match(b, away)) or (
                _names_match(a, away) and _names_match(b, home)
            ):
                return g
        return None

    def resolve_home_away(self, team_a: str, team_b: str) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        fx = self.find_fixture(team_a, team_b)
        if fx:
            return fx["home_team_name_en"], fx["away_team_name_en"], fx
        return self.resolve_wc_name(team_a), self.resolve_wc_name(team_b), None

    def all_fixtures(self, finished_only: bool = False, known_teams_only: bool = True) -> List[Dict[str, Any]]:
        games = self.fetch_games()
        if known_teams_only:
            games = [g for g in games if _has_teams(g)]
        if finished_only:
            games = [g for g in games if _is_finished(g)]
        return sorted(
            games,
            key=lambda g: (_parse_date(g.get("local_date", "")) or date.max, g.get("id", "")),
        )

    def upcoming_fixtures(self, known_teams_only: bool = True) -> List[Dict[str, Any]]:
        """Fixtures not yet played (API uses finished='TRUE'/'FALSE' strings)."""
        return [g for g in self.all_fixtures(finished_only=False, known_teams_only=known_teams_only) if not _is_finished(g)]

    def tbd_fixtures(self) -> List[Dict[str, Any]]:
        return [
            g for g in self.fetch_games()
            if not _has_teams(g) and g.get("home_team_label")
        ]

    def team_recent_matches(
        self,
        team: str,
        max_matches: int = 20,
        before_date: Optional[date] = None,
    ) -> List[Dict[str, Any]]:
        team = self.resolve_wc_name(team)
        finished = [g for g in self.fetch_games() if _is_finished(g)]
        finished.sort(key=lambda g: _parse_date(g.get("local_date", "")) or date.min, reverse=True)

        matches = []
        for g in finished:
            match_d = _parse_date(g.get("local_date", ""))
            if before_date and match_d and match_d >= before_date:
                continue

            home = g.get("home_team_name_en", "")
            away = g.get("away_team_name_en", "")
            if not (_names_match(team, home) or _names_match(team, away)):
                continue

            is_home = _names_match(team, home)
            hg, ag = int(g["home_score"]), int(g["away_score"])
            gf, ga = (hg, ag) if is_home else (ag, hg)
            result = "W" if gf > ga else ("L" if gf < ga else "D")

            matches.append({
                "date": (match_d or date.today()).isoformat(),
                "opponent": away if is_home else home,
                "home_team": home,
                "away_team": away,
                "goals_for": gf,
                "goals_against": ga,
                "xg_for": None,
                "xg_against": None,
                "result": result,
                "source": "worldcup26",
            })
            if len(matches) >= max_matches:
                break
        return matches

    def fetch_team_results(
        self,
        team: str,
        max_matches: int = 20,
        before_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Same shape as the old results fetcher, sourced from worldcup26.ir."""
        team = self.resolve_wc_name(team)
        matches = self.team_recent_matches(team, max_matches=max_matches, before_date=before_date)
        return {
            "team": team,
            "matches": matches,
            "count": len(matches),
            "source": "worldcup26",
        }

    def fixture_context(self, team_a: str, team_b: str) -> Dict[str, Any]:
        fx = self.find_fixture(team_a, team_b)
        if not fx:
            return {}
        match_date = _parse_date(fx.get("local_date", "")) or date.today()
        stage = (fx.get("type") or "group").lower()
        finished = _is_finished(fx)
        try:
            h_sc = int(fx.get("home_score") or 0)
            a_sc = int(fx.get("away_score") or 0)
        except (TypeError, ValueError):
            h_sc = a_sc = 0
        # WC API uses 0-0 placeholders on unfinished fixtures — ignore until finished.
        has_score = finished
        venue_country = self.stadium_country(fx.get("stadium_id"))
        home = fx.get("home_team_name_en", "")
        away = fx.get("away_team_name_en", "")
        # A WC game is only a true "home" game for a co-host when that co-host
        # plays in its own country; otherwise it's effectively neutral.
        vc = (venue_country or "").lower().strip()
        host_at_home = vc in {"united states", "canada", "mexico"} and vc in (
            home.lower().strip(), away.lower().strip()
        )
        ctx = {
            "match_date": match_date,
            "is_knockout": stage != "group",
            "is_neutral_venue": not host_at_home,
            "venue_city": fx.get("stadium_id", "Unknown"),
            "venue_country": venue_country or "World Cup 2026",
            "stadium_id": fx.get("stadium_id"),
            "group": fx.get("group"),
            "finished": finished,
            "home_team": home,
            "away_team": away,
            "score": f"{h_sc}-{a_sc}" if (finished or has_score) else None,
            "home_goals": h_sc if (finished or has_score) else None,
            "away_goals": a_sc if (finished or has_score) else None,
            "time_elapsed": fx.get("time_elapsed"),
        }
        from ingestion.live_scores import enrich_fixture_context

        return enrich_fixture_context(ctx, home, away)
