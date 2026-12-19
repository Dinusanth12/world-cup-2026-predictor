"""Utility functions for configuration, logging, and data handling."""

import os
import logging
from typing import Any, Dict, Optional
from datetime import date, datetime, timedelta
import yaml
from pathlib import Path

# Configuration singleton
_config: Optional[Dict[str, Any]] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    global _config
    
    if _config is not None:
        return _config
    
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    
    with open(config_path) as f:
        _config = yaml.safe_load(f)

    # If a .env file exists in the project root, load it into environment (without overwriting existing vars)
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        try:
            with open(env_path, "r", encoding="utf-8") as ef:
                for line in ef:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"')
                    if k and not os.getenv(k):
                        os.environ[k] = v
        except Exception:
            # If .env parsing fails, continue silently and rely on actual environment
            pass

    return _config


def get_config(key: str, default: Any = None) -> Any:
    """Get configuration value with dot notation (e.g., 'cache.db_path')."""
    config = load_config()
    keys = key.split(".")
    val = config
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k)
        else:
            return default
    return val if val is not None else default


def setup_logger(name: str) -> logging.Logger:
    """Set up logger with configured format."""
    logger = logging.getLogger(name)
    
    if logger.handlers:  # Already configured
        return logger
    
    config = load_config()
    level_str = config.get("logging", {}).get("level", "INFO")
    fmt_str = config.get("logging", {}).get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    
    handler = logging.StreamHandler()
    handler.setLevel(getattr(logging, level_str))
    formatter = logging.Formatter(fmt_str)
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, level_str))
    
    return logger


def normalize_team_name(name: str) -> str:
    """Normalize team name for consistent lookup."""
    return name.strip().lower()


def days_since(match_date: date) -> int:
    """Calculate days since a match (for rest calculation)."""
    today = date.today()
    delta = today - match_date
    return delta.days


def american_odds_to_probability(american_odds: float) -> float:
    """Convert American odds to implied probability.
    
    American odds:
    - Positive (e.g., +200): profit $200 on $100 bet
    - Negative (e.g., -200): need to bet $200 to profit $100
    """
    if american_odds > 0:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def probability_to_american_odds(probability: float) -> float:
    """Convert probability to American odds."""
    if probability <= 0 or probability >= 1:
        raise ValueError("Probability must be between 0 and 1")
    
    if probability > 0.5:
        return -100 * probability / (1 - probability)
    else:
        return 100 * (1 - probability) / probability


def ensure_cache_dir() -> Path:
    """Ensure cache directory exists."""
    cache_dir = Path(get_config("cache.db_path")).parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


# Type-safe wrappers for common time operations
def match_is_future(match_date: date) -> bool:
    """Check if match date is in the future."""
    return match_date > date.today()


def get_next_monday() -> date:
    """Get the next Monday from today."""
    today = date.today()
    days_ahead = 0 - today.weekday()  # Monday is 0
    if days_ahead <= 0:  # Already happened this week
        days_ahead += 7
    return today + timedelta(days=days_ahead)


logger = setup_logger(__name__)
