"""Referee assignment + card-rate profile (ESPN, no key)."""

from __future__ import annotations

import json
import logging
import time
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

from utils import get_config

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent.parent / "cache" / "referees"
_PROFILES_PATH = _CACHE_DIR / "card_profiles.json"

# WC senior-international baseline when ref unknown.
_DEFAULT_YELLOW_PG = 4.2
_DEFAULT_RED_PG = 0.14
_DEFAULT_FOULS_PG = 24.0


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"factors.referee.{key}", default)


def _norm(name: str) -> str:
    return unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii").lower().strip()


def _load_profiles() -> Dict[str, Dict[str, float]]:
    try:
        if _PROFILES_PATH.exists():
            return json.loads(_PROFILES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_profiles(profiles: Dict[str, Dict[str, float]]) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _PROFILES_PATH.write_text(json.dumps(profiles, indent=2), encoding="utf-8")


def update_profile_from_match(
    ref_name: str,
    yellow_total: float,
    red_total: float,
    fouls_total: Optional[float] = None,
) -> None:
    """Running average when we observe a finished game."""
    key = _norm(ref_name)
    if not key:
        return
    profiles = _load_profiles()
    prev = profiles.get(key, {
        "games": 0,
        "yellow_pg": _DEFAULT_YELLOW_PG,
        "red_pg": _DEFAULT_RED_PG,
        "fouls_pg": _DEFAULT_FOULS_PG,
    })
    n = int(prev.get("games", 0)) + 1
    y = ((prev.get("yellow_pg", _DEFAULT_YELLOW_PG) * (n - 1)) + yellow_total) / n
    r = ((prev.get("red_pg", _DEFAULT_RED_PG) * (n - 1)) + red_total) / n
    entry = {"games": n, "yellow_pg": round(y, 2), "red_pg": round(r, 3)}
    if fouls_total is not None:
        f = ((prev.get("fouls_pg", _DEFAULT_FOULS_PG) * (n - 1)) + fouls_total) / n
        entry["fouls_pg"] = round(f, 1)
    elif "fouls_pg" in prev:
        entry["fouls_pg"] = prev["fouls_pg"]
    profiles[key] = entry
    _save_profiles(profiles)


def referee_card_profile(ref_name: str) -> Dict[str, float]:
    key = _norm(ref_name)
    prof = _load_profiles().get(key)
    if prof:
        return {
            "yellow_pg": float(prof.get("yellow_pg", _DEFAULT_YELLOW_PG)),
            "red_pg": float(prof.get("red_pg", _DEFAULT_RED_PG)),
            "fouls_pg": float(prof.get("fouls_pg", _DEFAULT_FOULS_PG)),
            "games": int(prof.get("games", 0)),
        }
    return {
        "yellow_pg": _DEFAULT_YELLOW_PG,
        "red_pg": _DEFAULT_RED_PG,
        "fouls_pg": _DEFAULT_FOULS_PG,
        "games": 0,
    }


def referee_context(home: str, away: str, match_date: date) -> Optional[Dict[str, Any]]:
    """Referee name + card/foul tendencies for display."""
    if not bool(_cfg("enabled", True)):
        return None
    ref_name = lookup_referee(home, away, match_date)
    if not ref_name:
        return None
    prof = referee_card_profile(ref_name)
    mult = card_multiplier(ref_name)
    base_y = float(_cfg("baseline_yellow_pg", _DEFAULT_YELLOW_PG))
    base_f = float(_cfg("baseline_fouls_pg", _DEFAULT_FOULS_PG))
    y_delta = prof["yellow_pg"] - base_y
    f_delta = prof["fouls_pg"] - base_f
    tendency = "average"
    if y_delta >= 0.6:
        tendency = "card-happy"
    elif y_delta <= -0.6:
        tendency = "lenient"
    return {
        "name": ref_name,
        "yellow_pg": prof["yellow_pg"],
        "red_pg": prof["red_pg"],
        "fouls_pg": prof["fouls_pg"],
        "games": prof["games"],
        "card_mult": round(mult, 3),
        "tendency": tendency,
        "summary": (
            f"{ref_name}: {prof['yellow_pg']:.1f} Y/game, {prof['fouls_pg']:.0f} fouls/game "
            f"({tendency}, cards x{mult:.2f})"
        ),
    }


def card_multiplier(ref_name: Optional[str]) -> float:
    """Scale model card forecast vs baseline (1.0 = average ref)."""
    if not ref_name or not bool(_cfg("enabled", True)):
        return 1.0
    prof = referee_card_profile(ref_name)
    base_y = float(_cfg("baseline_yellow_pg", _DEFAULT_YELLOW_PG))
    ratio = prof["yellow_pg"] / base_y if base_y > 0 else 1.0
    w = float(_cfg("card_scale_weight", 0.35))
    return 1.0 + w * (ratio - 1.0)


def lookup_referee(home: str, away: str, match_date: date) -> Optional[str]:
    """Referee name from ESPN summary when the fixture is known."""
    if not bool(_cfg("enabled", True)):
        return None
    try:
        from ingestion.espn_stats import find_event_id, _fetch_summary

        eid = find_event_id(home, away, match_date)
        if not eid:
            return None
        summary = _fetch_summary(eid)
        if not summary:
            return None
        officials = (summary.get("gameInfo") or {}).get("officials") or []
        for off in officials:
            pos = ((off.get("position") or {}).get("name") or "").lower()
            if "referee" in pos and "assistant" not in pos and "var" not in pos:
                return off.get("fullName") or off.get("displayName")
        if officials:
            return officials[0].get("fullName") or officials[0].get("displayName")
    except Exception as e:
        logger.debug("Referee lookup failed: %s", e)
    return None
