"""Placeholder fetchers for Phase 2+ data sources."""

import logging
from typing import Dict, Any
from .base import DataFetcher

logger = logging.getLogger(__name__)


class XGStatsFetcher(DataFetcher):
    """Fetch expected goals (xG) stats. Phase 2+"""
    
    def fetch(self, team: str, **kwargs) -> Dict[str, Any]:
        logger.info(f"XG fetcher not yet implemented for {team}")
        return {"_placeholder": True, "message": "XG fetcher coming in Phase 2"}


class InjuryFetcher(DataFetcher):
    """Fetch injury/suspension news. Phase 2+"""
    
    def fetch(self, team: str, **kwargs) -> Dict[str, Any]:
        logger.info(f"Injury fetcher not yet implemented for {team}")
        return {"_placeholder": True, "message": "Injury fetcher coming in Phase 2", "injuries": []}


class OddsFetcher(DataFetcher):
    """Fetch market odds. Phase 2+"""
    
    def fetch(self, team_a: str, team_b: str, **kwargs) -> Dict[str, Any]:
        logger.info(f"Odds fetcher not yet implemented for {team_a} vs {team_b}")
        return {"_placeholder": True, "message": "Odds fetcher coming in Phase 2"}


class MatchContextFetcher(DataFetcher):
    """Fetch match context (venue, rest, altitude). Phase 2+"""
    
    def fetch(self, team_a: str, team_b: str, match_date=None, **kwargs) -> Dict[str, Any]:
        logger.info(f"Match context fetcher not yet implemented")
        return {
            "_placeholder": True,
            "message": "Context fetcher coming in Phase 2",
            "venue": None,
            "rest_days": None,
        }
