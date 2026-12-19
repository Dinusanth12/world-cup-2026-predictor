"""WC 2026 venue metadata, team bases, travel distance, and jet-lag signals."""

from __future__ import annotations

import json
import logging
import math
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from utils import get_config

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_STADIUMS_PATH = _PROJECT_ROOT / "data" / "stadiums_wc2026.json"
_STADIUMS: Optional[Dict[str, Dict[str, Any]]] = None

# Federation base (capital-ish) for travel / timezone — lat, lon, IANA tz.
_TEAM_BASE: Dict[str, Tuple[float, float, str]] = {
    "algeria": (36.7538, 3.0588, "Africa/Algiers"),
    "argentina": (-34.6037, -58.3816, "America/Argentina/Buenos_Aires"),
    "australia": (-35.2809, 149.1300, "Australia/Sydney"),
    "austria": (48.2082, 16.3738, "Europe/Vienna"),
    "belgium": (50.8503, 4.3517, "Europe/Brussels"),
    "bosnia and herzegovina": (43.8563, 18.4131, "Europe/Sarajevo"),
    "brazil": (-15.7939, -47.8828, "America/Sao_Paulo"),
    "canada": (45.4215, -75.6972, "America/Toronto"),
    "cape verde": (14.9330, -23.5133, "Atlantic/Cape_Verde"),
    "colombia": (4.7110, -74.0721, "America/Bogota"),
    "croatia": (45.8150, 15.9819, "Europe/Zagreb"),
    "curacao": (12.1224, -68.8824, "America/Curacao"),
    "czech republic": (50.0755, 14.4378, "Europe/Prague"),
    "democratic republic of the congo": (-4.4419, 15.2663, "Africa/Kinshasa"),
    "ecuador": (-0.1807, -78.4678, "America/Guayaquil"),
    "egypt": (30.0444, 31.2357, "Africa/Cairo"),
    "england": (51.5074, -0.1278, "Europe/London"),
    "france": (48.8566, 2.3522, "Europe/Paris"),
    "germany": (52.5200, 13.4050, "Europe/Berlin"),
    "ghana": (5.6037, -0.1870, "Africa/Accra"),
    "haiti": (18.5944, -72.3074, "America/Port-au-Prince"),
    "iran": (35.6892, 51.3890, "Asia/Tehran"),
    "iraq": (33.3152, 44.3661, "Asia/Baghdad"),
    "ivory coast": (5.3600, -4.0083, "Africa/Abidjan"),
    "japan": (35.6762, 139.6503, "Asia/Tokyo"),
    "jordan": (31.9454, 35.9284, "Asia/Amman"),
    "mexico": (19.4326, -99.1332, "America/Mexico_City"),
    "morocco": (33.5731, -7.5898, "Africa/Casablanca"),
    "netherlands": (52.3676, 4.9041, "Europe/Amsterdam"),
    "new zealand": (-41.2865, 174.7762, "Pacific/Auckland"),
    "norway": (59.9139, 10.7522, "Europe/Oslo"),
    "panama": (8.9824, -79.5199, "America/Panama"),
    "paraguay": (-25.2637, -57.5759, "America/Asuncion"),
    "portugal": (38.7223, -9.1393, "Europe/Lisbon"),
    "qatar": (25.2854, 51.5310, "Asia/Qatar"),
    "saudi arabia": (24.7136, 46.6753, "Asia/Riyadh"),
    "scotland": (55.9533, -3.1883, "Europe/London"),
    "senegal": (14.7167, -17.4677, "Africa/Dakar"),
    "south africa": (-25.7479, 28.2293, "Africa/Johannesburg"),
    "south korea": (37.5665, 126.9780, "Asia/Seoul"),
    "spain": (40.4168, -3.7038, "Europe/Madrid"),
    "sweden": (59.3293, 18.0686, "Europe/Stockholm"),
    "switzerland": (46.9480, 7.4474, "Europe/Zurich"),
    "tunisia": (36.8065, 10.1815, "Africa/Tunis"),
    "turkey": (39.9334, 32.8597, "Europe/Istanbul"),
    "united states": (38.9072, -77.0369, "America/New_York"),
    "uruguay": (-34.9011, -56.1645, "America/Montevideo"),
    "uzbekistan": (41.2995, 69.2401, "Asia/Tashkent"),
}

_TEAM_ALIASES = {
    "usa": "united states",
    "us": "united states",
    "korea republic": "south korea",
    "cote d'ivoire": "ivory coast",
    "curacao": "curacao",
    "dr congo": "democratic republic of the congo",
}


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    n = n.lower().strip().replace("&", "and")
    return _TEAM_ALIASES.get(n, n)


def _load_stadiums() -> Dict[str, Dict[str, Any]]:
    global _STADIUMS
    if _STADIUMS is not None:
        return _STADIUMS
    try:
        with open(_STADIUMS_PATH, encoding="utf-8") as f:
            _STADIUMS = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.debug("Stadium metadata unavailable: %s", e)
        _STADIUMS = {}
    return _STADIUMS


def get_stadium(stadium_id: Any) -> Optional[Dict[str, Any]]:
    if stadium_id is None:
        return None
    return _load_stadiums().get(str(stadium_id))


def team_base(team: str) -> Optional[Tuple[float, float, str]]:
    return _TEAM_BASE.get(_norm(team))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _tz_offset_hours(tz_name: str, on_date: date) -> float:
    try:
        from zoneinfo import ZoneInfo
        from datetime import datetime

        dt = datetime(on_date.year, on_date.month, on_date.day, 12, 0, tzinfo=ZoneInfo(tz_name))
        return dt.utcoffset().total_seconds() / 3600.0
    except Exception:
        return 0.0


def travel_context(
    team: str,
    stadium_id: Any,
    match_date: date,
    *,
    last_venue_stadium_id: Any = None,
) -> Optional[Dict[str, Any]]:
    """Distance + timezone shift from prior venue (or federation base) to match city."""
    stadium = get_stadium(stadium_id)
    if stadium is None:
        return None

    base = team_base(team)
    if base is None:
        return None

    lat_v, lon_v = float(stadium["lat"]), float(stadium["lon"])
    tz_v = stadium.get("timezone", "UTC")

    if last_venue_stadium_id is not None:
        prev = get_stadium(last_venue_stadium_id)
        if prev:
            lat0, lon0 = float(prev["lat"]), float(prev["lon"])
            tz0 = prev.get("timezone", base[2])
            origin = "last venue"
        else:
            lat0, lon0, tz0 = base
            origin = "base"
    else:
        lat0, lon0, tz0 = base
        origin = "base"

    dist = haversine_km(lat0, lon0, lat_v, lon_v)
    tz_from = _tz_offset_hours(tz0, match_date)
    tz_to = _tz_offset_hours(tz_v, match_date)
    jet_lag_h = abs(tz_to - tz_from)

    return {
        "distance_km": round(dist, 0),
        "jet_lag_hours": round(jet_lag_h, 1),
        "origin": origin,
        "venue_tz": tz_v,
        "altitude_m": int(stadium.get("altitude_m", 0)),
        "stadium_name": stadium.get("name"),
    }


def last_match_stadium_id(
    team: str,
    match_date: date,
    wc,
    hist,
) -> Optional[str]:
    """Stadium id of the team's most recent WC match before ``match_date``."""
    from ingestion.match_calendar import last_wc_stadium_id

    return last_wc_stadium_id(team, match_date, wc)


def altitude_acclimatized(team: str, altitude_m: int) -> bool:
    """Teams from high-altitude federations tolerate thin air better."""
    if altitude_m < 1200:
        return True
    n = _norm(team)
    high_alt_feds = {"mexico", "ecuador", "colombia", "bolivia", "peru"}
    return n in high_alt_feds or n == "united states" and altitude_m < 1800
