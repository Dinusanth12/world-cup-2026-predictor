"""Squad age / youth talent — dampen aging favorites, boost young pipelines."""

from __future__ import annotations

import logging
import math
from typing import Optional

from factors.adjustments import FactorBreakdown
from utils import get_config

logger = logging.getLogger(__name__)


def _cfg(key: str, default):
    return get_config(f"factors.squad_age.{key}", default)


def squad_age_factor(
    home: str,
    away: str,
    *,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
) -> Optional[FactorBreakdown]:
    """Youth premium vs last-stand veteran squads."""
    if not bool(_cfg("enabled", True)):
        return None

    try:
        from ingestion.squad_value import squad_age_profile

        h = squad_age_profile(home)
        a = squad_age_profile(away)
    except Exception as e:
        logger.debug("Squad age factor skipped: %s", e)
        return None
    if h is None and a is None:
        return None

    h_age = float(h.get("avg_age", 27)) if h else 27.0
    a_age = float(a.get("avg_age", 27)) if a else 27.0
    h_youth = float(h.get("youth_share", 0)) if h else 0.0
    a_youth = float(a.get("youth_share", 0)) if a else 0.0
    h_vet = float(h.get("veteran_share", 0)) if h else 0.0
    a_vet = float(a.get("veteran_share", 0)) if a else 0.0

    youth_boost = float(_cfg("youth_attack_boost", 0.06))
    vet_penalty = float(_cfg("veteran_attack_penalty", 0.05))
    max_log = float(_cfg("max_abs_log", 0.10))
    youth_min = float(_cfg("youth_share_min", 0.28))
    vet_min = float(_cfg("veteran_share_min", 0.22))
    aging_age = float(_cfg("aging_avg_age", 29.5))
    young_age = float(_cfg("young_avg_age", 25.5))

    def side_log(age: float, youth: float, vet: float) -> float:
        log_adj = 0.0
        if youth >= youth_min:
            log_adj += youth_boost * min(1.0, (youth - youth_min) / 0.15)
        if vet >= vet_min or age >= aging_age:
            log_adj -= vet_penalty * min(1.0, max(vet - vet_min, 0) / 0.15 + max(age - aging_age, 0) / 4.0)
        if age <= young_age:
            log_adj += youth_boost * 0.35
        return max(-max_log, min(max_log, log_adj))

    h_log = side_log(h_age, h_youth, h_vet)
    a_log = side_log(a_age, a_youth, a_vet)

    # Extra dampen when Elo favorite runs an aging squad vs youthful opponent.
    h_elo = float(home_elo or 1500)
    a_elo = float(away_elo or 1500)
    gap = h_elo - a_elo
    fav_gap = float(_cfg("favorite_elo_gap", 100))
    if gap > fav_gap and h_age >= aging_age and a_age <= young_age:
        h_log = max(h_log - float(_cfg("aging_favorite_penalty", 0.04)), -max_log)
        a_log = min(a_log + float(_cfg("youth_underdog_boost", 0.04)), max_log)
    elif gap < -fav_gap and a_age >= aging_age and h_age <= young_age:
        a_log = max(a_log - float(_cfg("aging_favorite_penalty", 0.04)), -max_log)
        h_log = min(h_log + float(_cfg("youth_underdog_boost", 0.04)), max_log)

    if abs(h_log) < 1e-4 and abs(a_log) < 1e-4:
        return None

    detail_parts = []
    if h:
        detail_parts.append(f"H age {h_age:.1f} youth {100*h_youth:.0f}%")
    if a:
        detail_parts.append(f"A age {a_age:.1f} youth {100*a_youth:.0f}%")

    return FactorBreakdown(
        name="squad_age",
        home_mult=math.exp(h_log),
        away_mult=math.exp(a_log),
        detail="; ".join(detail_parts),
    )
