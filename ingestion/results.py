"""Recent match results from worldcup26.ir (WC 2026 tournament form)."""

import logging
from datetime import date
from typing import Any, Dict, Optional

from .base import DataFetcher
from .worldcup import WorldCupFetcher

logger = logging.getLogger(__name__)


class RecentResultsFetcher(DataFetcher):
    """Fetch recent results from the free World Cup 2026 API."""

    def __init__(self):
        self.wc = WorldCupFetcher()

    def fetch(
        self,
        team: str,
        max_matches: int = 20,
        before_date: Optional[date] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        logger.info(f"Fetching WC 2026 form for {team}...")
        return self.wc.fetch_team_results(
            team, max_matches=max_matches, before_date=before_date
        )

    def fetch_cached(self, team: str, ttl_hours: int = 6, **kwargs) -> Dict[str, Any]:
        from cache import get_cache

        cache = get_cache()
        before = kwargs.get("before_date")
        cache_key = f"{self.__class__.__name__}:{team}:{before}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        result = self.fetch(team, **kwargs)
        cache.set(cache_key, result, ttl_hours=ttl_hours)
        return result
