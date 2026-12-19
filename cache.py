"""SQLite-based caching layer for fetched data."""

import sqlite3
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
from functools import wraps

from utils import get_config, ensure_cache_dir

logger = logging.getLogger(__name__)


class Cache:
    """Simple SQLite-based cache for API responses."""
    
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = get_config("cache.db_path", "./cache/fifa_prediction.db")
        
        self.db_path = Path(db_path)
        self._ensure_db()
    
    def _ensure_db(self):
        """Create cache table if it doesn't exist."""
        ensure_cache_dir()
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    expires_at TIMESTAMP NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)")
            conn.commit()
    
    def set(self, key: str, value: Dict[str, Any], ttl_hours: int = 24) -> None:
        """Store a value in cache."""
        expires_at = datetime.now() + timedelta(hours=ttl_hours)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO cache (key, value, created_at, expires_at)
                VALUES (?, ?, ?, ?)
            """, (key, json.dumps(value), datetime.now(), expires_at))
            conn.commit()
        
        logger.debug(f"Cache SET: {key} (TTL {ttl_hours}h)")
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve a value from cache if it exists and hasn't expired."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT value FROM cache
                WHERE key = ? AND expires_at > ?
            """, (key, datetime.now()))
            
            row = cursor.fetchone()
        
        if row:
            logger.debug(f"Cache HIT: {key}")
            return json.loads(row[0])
        
        logger.debug(f"Cache MISS: {key}")
        return None
    
    def delete(self, key: str) -> None:
        """Delete a cache entry."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            conn.commit()
    
    def clear_expired(self) -> int:
        """Remove all expired entries. Returns count deleted."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM cache WHERE expires_at <= ?",
                (datetime.now(),)
            )
            conn.commit()
            deleted = cursor.rowcount
        
        logger.info(f"Cleared {deleted} expired cache entries")
        return deleted
    
    def clear_all(self) -> None:
        """Clear entire cache (useful for testing)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache")
            conn.commit()
        logger.warning("Cache cleared")
    
    def stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM cache")
            total = cursor.fetchone()[0]
            
            cursor = conn.execute(
                "SELECT COUNT(*) FROM cache WHERE expires_at <= ?",
                (datetime.now(),)
            )
            expired = cursor.fetchone()[0]
        
        return {
            "total_entries": total,
            "expired_entries": expired,
            "valid_entries": total - expired,
        }


# Global cache instance
_cache: Optional[Cache] = None


def get_cache() -> Cache:
    """Get or create global cache instance."""
    global _cache
    if _cache is None:
        _cache = Cache()
    return _cache


def cached(ttl_hours: int = 24, key_format: Optional[str] = None):
    """Decorator to cache function results.
    
    Args:
        ttl_hours: Time to live in hours
        key_format: Optional format string for cache key.
                   Use {args[0]}, {kwargs[team]}, etc. for interpolation.
                   Default: f"{func_name}:{args}:{kwargs}"
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            cache = get_cache()
            
            # Generate cache key
            if key_format:
                try:
                    key = key_format.format(args=args, kwargs=kwargs)
                except (IndexError, KeyError):
                    key = f"{func.__name__}:{args}:{kwargs}"
            else:
                key = f"{func.__name__}:{args}:{kwargs}"
            
            # Try cache
            cached_result = cache.get(key)
            if cached_result is not None:
                return cached_result
            
            # Call function
            result = func(*args, **kwargs)
            
            # Store in cache
            if isinstance(result, dict):
                cache.set(key, result, ttl_hours=ttl_hours)
            
            return result
        
        return wrapper
    
    return decorator
