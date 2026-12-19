"""WC 26-man squad player rates -> attack mu multipliers."""

from __future__ import annotations

import logging
import math
from typing import Optional

from factors.adjustments import FactorBreakdown
from utils import get_config

logger = logging.getLogger(__name__)


def _cfg(key: str, default):
    return get_config(f"factors.squad_player_rates.{key}", default)


def _attack_score(team: str, match_date) -> float:
    """Sum goals/shots/SOT per 90 from official WC squad + API/TM rates."""
    from ingestion.player_rates import team_player_rates, _norm as _rate_norm
    from ingestion.squad_value import _top_squad_players, _league_tier

    squad = _top_squad_players(team, as_of=match_date)
    if squad.empty:
        return 0.0
    roster = {
        str(r.get("player_id", ""))
        for r in squad.to_dict("records")
        if r.get("player_id") is not None
    }
    rates = team_player_rates(team, before_date=match_date)
    g_w = float(_cfg("goals_weight", 0.55))
    s_w = float(_cfg("shots_weight", 0.25))
    sot_w = float(_cfg("sot_weight", 0.20))
    top_n = int(_cfg("top_n_players", 11))
    league_w = float(_cfg("league_weight", 0.35))

    scored: list = []
    for _, rec in squad.iterrows():
        first = str(rec.get("first_name", "") or "").strip()
        last = str(rec.get("last_name", "") or "").strip()
        pname = _rate_norm(f"{first} {last}".strip())
        row = rates.get(pname)
        if row is None:
            for r in rates.values():
                if r.name.lower().strip() == pname:
                    row = r
                    break
        if row is None:
            continue
        val = g_w * row.goals_pg + s_w * row.shots_pg + sot_w * row.sot_pg
        if val > 0 or row.has_rates:
            comp = rec.get("current_club_domestic_competition_id")
            tier = _league_tier(comp)
            val *= (1.0 - league_w) + league_w * tier
            scored.append((val, row))
    scored.sort(key=lambda x: -x[0])
    pool = scored[:top_n]
    if not pool:
        return 0.0
    return sum(v for v, _ in pool)


def squad_player_attack_factor(
    home: str,
    away: str,
    match_date=None,
) -> Optional[FactorBreakdown]:
    """Blend recent per-player output (WC roster only) into mu multipliers."""
    if not bool(_cfg("enabled", True)):
        return None
    try:
        h_score = _attack_score(home, match_date)
        a_score = _attack_score(away, match_date)
    except Exception as e:
        logger.debug("Squad player attack skipped: %s", e)
        return None
    if h_score <= 0 and a_score <= 0:
        return None

    scale = float(_cfg("scale", 0.22))
    shrink = float(_cfg("shrink_k", 4.0))
    max_log = float(_cfg("max_abs_log", 0.09))
    total = max(h_score + a_score, 0.05)
    diff = (h_score - a_score) / total
    lam = scale * (min(h_score, a_score) / (min(h_score, a_score) + shrink))
    log_adj = max(-max_log, min(max_log, lam * diff))
    if abs(log_adj) < 1e-4:
        return None
    return FactorBreakdown(
        name="squad_player_rates",
        home_mult=math.exp(log_adj),
        away_mult=math.exp(-log_adj),
        detail=f"WC squad rates H {h_score:.2f} vs A {a_score:.2f} per90 blend",
    )
