"""Fetcher for Elo ratings."""

import logging
import time
import unicodedata
from typing import Dict, Any, List, Optional, Tuple

import requests

from utils import get_config
from .base import DataFetcher
from .team_mapping import get_team_search_candidates, resolve_team_name

logger = logging.getLogger(__name__)

# eloratings.net naming differences vs worldcup26 / common inputs
ELO_NAME_ALIASES = {
    "usa": "united states",
    "us": "united states",
    "czech republic": "czechia",
    "turkiye": "turkey",
    "korea republic": "south korea",
    "south korea": "south korea",
    "ivory coast": "ivory coast",
    "cote d'ivoire": "ivory coast",
    "côte d'ivoire": "ivory coast",
    "bosnia and herzegovina": "bosnia and herzegovina",
    "dr congo": "congo dr",
    "congo dr": "congo dr",
    "democratic republic of the congo": "congo dr",
    "north macedonia": "north macedonia",
    "holland": "netherlands",
    "uk": "england",
    "curacao": "curacao",
    "curaçao": "curacao",
}

_RANKINGS_CACHE: Optional[List[Dict[str, Any]]] = None
_RANKINGS_CACHE_AT: float = 0.0
_RANKINGS_TTL_SECONDS = 6 * 3600


def _norm(name: str) -> str:
    n = resolve_team_name(name).lower().strip()
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode("ascii")
    return ELO_NAME_ALIASES.get(n, n)


class EloRatingFetcher(DataFetcher):
    """Fetch Elo ratings from public sources."""

    def __init__(self):
        self.clubelo_url = get_config("apis.clubelo.base_url")
        self.world_elo_url = get_config("apis.world_football_elo.base_url", "https://eloratings.net")
        self.timeout = get_config("apis.world_football_elo.timeout", 15)

    def fetch(self, team: str, league: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        try:
            logger.info(f"Fetching Elo rating for {team}...")
            result = self._fetch_world_elo(team)
            if result:
                result["source"] = "world_elo"
                return result

            result = self._fetch_clubelo(team)
            if result:
                result["source"] = "clubelo"
                return result

            logger.debug("Elo rating not found for %s", team)
            return {"_error": f"Elo rating not found for {team}", "_miss": True}
        except Exception as e:
            logger.error(f"Error fetching Elo for {team}: {e}")
            return {"_error": str(e)}

    def _load_world_rankings(self) -> List[Dict[str, Any]]:
        global _RANKINGS_CACHE, _RANKINGS_CACHE_AT
        now = time.time()
        if _RANKINGS_CACHE and (now - _RANKINGS_CACHE_AT) < _RANKINGS_TTL_SECONDS:
            return _RANKINGS_CACHE

        headers = {"User-Agent": "Mozilla/5.0 (compatible; fifa-prediction/1.0)"}
        base = self.world_elo_url.rstrip("/")

        team_resp = requests.get(f"{base}/en.teams.tsv", headers=headers, timeout=self.timeout)
        team_resp.raise_for_status()
        code_to_name: Dict[str, str] = {}
        for line in team_resp.text.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                code_to_name[parts[0]] = parts[1].strip()

        world_resp = requests.get(f"{base}/World.tsv", headers=headers, timeout=self.timeout)
        world_resp.raise_for_status()

        rankings: List[Dict[str, Any]] = []
        for line in world_resp.text.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            try:
                rank = int(parts[0])
                code = parts[2]
                elo = float(parts[3])
            except ValueError:
                continue
            name = code_to_name.get(code, code)
            name_norm = _norm(name)
            rankings.append({"rank": rank, "code": code, "name": name, "elo": elo, "name_norm": name_norm})

        _RANKINGS_CACHE = rankings
        _RANKINGS_CACHE_AT = now
        logger.info(f"Loaded {len(rankings)} World Elo ratings from eloratings.net")
        return rankings

    def _match_ranking(self, team: str, rankings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        candidates = [_norm(c) for c in get_team_search_candidates(team)]
        seen = set()
        candidates = [c for c in candidates if not (c in seen or seen.add(c))]

        # 1) exact normalized name match
        for candidate in candidates:
            for row in rankings:
                if candidate == row["name_norm"]:
                    return row

        # 2) substring match
        for candidate in candidates:
            for row in rankings:
                name = row["name_norm"]
                if candidate in name or name in candidate:
                    return row

        return None

    def _fetch_world_elo(self, team: str) -> Optional[Dict[str, Any]]:
        try:
            rankings = self._load_world_rankings()
            row = self._match_ranking(team, rankings)
            if not row:
                return None
            logger.info(f"Found Elo {row['elo']} (rank {row['rank']}) for {team} as '{row['name']}'")
            return {
                "team": team,
                "elo": row["elo"],
                "rank": row["rank"],
            }
        except Exception as e:
            logger.debug(f"World Elo fetch failed for {team}: {e}")
            return None

    def _fetch_clubelo(self, team: str) -> Optional[Dict[str, Any]]:
        try:
            url = f"{self.clubelo_url}/data"
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
            candidates = [_norm(c) for c in get_team_search_candidates(team)]
            for line in response.text.strip().split("\n")[1:]:
                parts = line.split(",")
                if len(parts) < 4:
                    continue
                club_name = _norm(parts[0].strip())
                for candidate in candidates:
                    if candidate == club_name or candidate in club_name or club_name in candidate:
                        return {"team": team, "elo": float(parts[3].strip()), "rank": None}
            return None
        except Exception as e:
            logger.debug(f"ClubElo fetch failed for {team}: {e}")
            return None

    def fetch_cached(self, team: str, ttl_hours: int = 24, **kwargs) -> Dict[str, Any]:
        from cache import get_cache

        cache = get_cache()
        cache_key = f"{self.__class__.__name__}:{team}"
        cached = cache.get(cache_key)
        if cached is not None:
            if cached.get("elo") is not None:
                return cached
            if cached.get("_miss"):
                return cached

        result = self.fetch(team, **kwargs)
        if result.get("elo") is not None:
            cache.set(cache_key, result, ttl_hours=ttl_hours)
        elif result.get("_miss"):
            cache.set(cache_key, result, ttl_hours=min(24, ttl_hours))
        return result
