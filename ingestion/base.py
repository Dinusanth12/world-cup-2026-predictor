"""Base classes for data fetchers."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class DataFetcher(ABC):
    """Abstract base class for all data fetchers."""
    
    @abstractmethod
    def fetch(self, team: str, **kwargs) -> Dict[str, Any]:
        """Fetch data for a team. Returns normalized JSON dict."""
        pass
    
    def fetch_cached(self, team: str, ttl_hours: int = 6, **kwargs) -> Dict[str, Any]:
        """Fetch from cache or call fetch() if cache miss."""
        from cache import get_cache
        
        cache = get_cache()
        cache_key = f"{self.__class__.__name__}:{team}"
        
        cached_result = cache.get(cache_key)
        if cached_result is not None:
            return cached_result
        
        result = self.fetch(team, **kwargs)
        
        # Store in cache if successful
        if result and not result.get("_error") and result.get("matches"):
            cache.set(cache_key, result, ttl_hours=ttl_hours)
        
        return result
