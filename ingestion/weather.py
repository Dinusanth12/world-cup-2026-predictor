"""Match-day weather via Open-Meteo (free, no API key)."""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent.parent / "cache" / "weather"
_MEM: Dict[str, tuple] = {}


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"factors.weather.{key}", default)


def _cache_key(lat: float, lon: float, match_date: date) -> str:
    return f"{lat:.3f}_{lon:.3f}_{match_date.isoformat()}"


def fetch_weather(lat: float, lon: float, match_date: date) -> Optional[Dict[str, float]]:
    """Daily forecast/observation: temp (C), precip (mm), humidity (%), wind (km/h)."""
    if not bool(_cfg("enabled", True)):
        return None

    key = _cache_key(lat, lon, match_date)
    ttl = float(_cfg("cache_ttl_hours", 6)) * 3600
    now = time.time()
    disk = _CACHE_DIR / f"{match_date.isoformat()}_{lat:.2f}_{lon:.2f}.json"

    if key in _MEM and now - _MEM[key][0] < ttl:
        return _MEM[key][1]

    if disk.exists() and now - disk.stat().st_mtime < ttl:
        try:
            data = json.loads(disk.read_text(encoding="utf-8"))
            _MEM[key] = (now, data)
            return data
        except (OSError, json.JSONDecodeError):
            pass

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_max",
        "timezone": "auto",
        "start_date": match_date.isoformat(),
        "end_date": match_date.isoformat(),
    }
    try:
        r = requests.get(url, params=params, timeout=float(_cfg("timeout", 12)))
        r.raise_for_status()
        daily = r.json().get("daily") or {}
        if not daily.get("time"):
            return None
        out = {
            "temp_c": float(daily["temperature_2m_max"][0]),
            "precip_mm": float(daily["precipitation_sum"][0]),
            "humidity_pct": float(daily["relative_humidity_2m_mean"][0]),
            "wind_kmh": float(daily["wind_speed_10m_max"][0]),
        }
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk.write_text(json.dumps(out), encoding="utf-8")
        _MEM[key] = (now, out)
        return out
    except Exception as e:
        logger.debug("Open-Meteo fetch failed: %s", e)
        return None


def weather_for_stadium(stadium: Dict[str, Any], match_date: date) -> Optional[Dict[str, float]]:
    if not stadium:
        return None
    return fetch_weather(float(stadium["lat"]), float(stadium["lon"]), match_date)
