"""Mental / psychological proxy signals from match history (no subjective labels).

These are measurable patterns linked to composure under pressure:
  * clutch — results in one-goal games (tight margins)
  * big_match — record vs strong opponents (Elo proxy)
  * bounce_back — scoring/conceding after a recent loss
  * favorite_pressure — heavy favourite that has underperformed lately
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from factors.adjustments import FactorBreakdown, _clip, _fcfg, _recency_weights, _team_form_ratios
from utils import get_config


def _ms_cfg(key: str, default: Any) -> Any:
    return get_config(f"factors.mental.{key}", default)


def _recent_results(
    team: str,
    match_date: Optional[date],
    hist,
    *,
    lookback: int,
) -> List[Dict[str, Any]]:
    if hist is None:
        return []
    return hist.recent_matches(team, before_date=match_date, max_matches=lookback)


def _clutch_score(matches: List[Dict[str, Any]], weights: List[float]) -> Tuple[float, int]:
    """Points rate in one-goal-margin games (W=1, D=0.5, L=0)."""
    pts, wsum, n = 0.0, 0.0, 0
    for w, m in zip(weights, matches):
        margin = abs(int(m["gf"]) - int(m["ga"]))
        if margin != 1:
            continue
        n += 1
        gf, ga = int(m["gf"]), int(m["ga"])
        if gf > ga:
            pts += 1.0
        elif gf == ga:
            pts += 0.5
        wsum += w
    if wsum <= 0 or n < 2:
        return 0.5, n
    return pts / wsum, n


def clutch_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
) -> Optional[FactorBreakdown]:
    """Tight-game composure from recent one-goal internationals."""
    if not _ms_cfg("clutch.enabled", True) or hist is None:
        return None
    lookback = int(_ms_cfg("clutch.lookback_matches", 15))
    half_life = float(_ms_cfg("clutch.half_life_matches", 6))
    scale = float(_ms_cfg("clutch.scale", 0.22))
    max_abs_log = float(_ms_cfg("clutch.max_abs_log", 0.08))

    h_m = _recent_results(home, match_date, hist, lookback=lookback)
    a_m = _recent_results(away, match_date, hist, lookback=lookback)
    if not h_m and not a_m:
        return None
    hw = _recency_weights(len(h_m), half_life)
    aw = _recency_weights(len(a_m), half_life)
    h_score, h_n = _clutch_score(h_m, hw)
    a_score, a_n = _clutch_score(a_m, aw)
    diff = scale * (h_score - a_score)
    if abs(diff) < 0.02:
        return None
    diff = _clip(diff, -max_abs_log, max_abs_log)
    return FactorBreakdown(
        name="clutch",
        home_mult=math.exp(diff),
        away_mult=math.exp(-diff),
        detail=f"H clutch {h_score:.2f} [{h_n} tight], A {a_score:.2f} [{a_n} tight]",
    )


def _big_match_score(
    team: str,
    match_date: Optional[date],
    hist,
    opp_elo: Dict[str, float],
    *,
    lookback: int,
    min_opp_elo: float,
) -> Tuple[float, int]:
    matches = _recent_results(team, match_date, hist, lookback=lookback)
    if not matches:
        return 0.5, 0
    pts, n = 0.0, 0
    for m in matches:
        from ingestion.history import _fold

        opp = _fold(m["opponent"])
        o_elo = opp_elo.get(opp, 1500.0)
        if o_elo < min_opp_elo:
            continue
        n += 1
        gf, ga = int(m["gf"]), int(m["ga"])
        if gf > ga:
            pts += 1.0
        elif gf == ga:
            pts += 0.5
    if n < 2:
        return 0.5, n
    return pts / n, n


def big_match_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
) -> Optional[FactorBreakdown]:
    """Performance vs strong opponents (big-stage proxy)."""
    if not _ms_cfg("big_match.enabled", True) or hist is None:
        return None
    lookback = int(_ms_cfg("big_match.lookback_matches", 20))
    min_opp = float(_ms_cfg("big_match.min_opponent_elo", 1700))
    scale = float(_ms_cfg("big_match.scale", 0.20))
    max_abs_log = float(_ms_cfg("big_match.max_abs_log", 0.07))

    from factors.team_signals import _opponent_elo_map

    opp_elo = _opponent_elo_map(hist, match_date)
    h_score, h_n = _big_match_score(home, match_date, hist, opp_elo, lookback=lookback, min_opp_elo=min_opp)
    a_score, a_n = _big_match_score(away, match_date, hist, opp_elo, lookback=lookback, min_opp_elo=min_opp)
    diff = scale * (h_score - a_score)
    if abs(diff) < 0.02:
        return None
    diff = _clip(diff, -max_abs_log, max_abs_log)
    return FactorBreakdown(
        name="big_match",
        home_mult=math.exp(diff),
        away_mult=math.exp(-diff),
        detail=f"H vs top {h_score:.0%} [{h_n}g], A vs top {a_score:.0%} [{a_n}g]",
    )


def bounce_back_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
) -> Optional[FactorBreakdown]:
    """Teams coming off a loss often play differently (risk / urgency)."""
    if not _ms_cfg("bounce_back.enabled", True) or hist is None:
        return None
    boost = float(_ms_cfg("bounce_back.attack_boost", 0.06))
    concede = float(_ms_cfg("bounce_back.concede_boost", 0.04))
    max_abs_log = float(_ms_cfg("bounce_back.max_abs_log", 0.06))

    def side_mult(team: str) -> Tuple[float, str]:
        recent = _recent_results(team, match_date, hist, lookback=3)
        if len(recent) < 2:
            return 1.0, "?"
        last = recent[0]
        if last["result"] != "L":
            return 1.0, last["result"]
        return 1.0 + boost, "post-L"

    h_m, h_tag = side_mult(home)
    a_m, a_tag = side_mult(away)
    if h_m == 1.0 and a_m == 1.0:
        return None
    log_h = _clip(math.log(h_m), -max_abs_log, max_abs_log)
    log_a = _clip(math.log(a_m), -max_abs_log, max_abs_log)
    return FactorBreakdown(
        name="bounce_back",
        home_mult=math.exp(log_h),
        away_mult=math.exp(log_a + concede if a_tag == "post-L" else 0.0),
        detail=f"H {h_tag}, A {a_tag} (urgency after defeat)",
    )


def favorite_pressure_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
) -> Optional[FactorBreakdown]:
    """Heavy favourite that has dropped points recently -> slight dampening."""
    if not _ms_cfg("favorite_pressure.enabled", True) or hist is None:
        return None
    gap_min = float(_ms_cfg("favorite_pressure.elo_gap_min", 120))
    scale = float(_ms_cfg("favorite_pressure.scale", 0.18))
    max_abs_log = float(_ms_cfg("favorite_pressure.max_abs_log", 0.06))

    h_elo = float(home_elo or 1500)
    a_elo = float(away_elo or 1500)
    gap = h_elo - a_elo
    if abs(gap) < gap_min:
        return None
    fav, dog = (home, away) if gap > 0 else (away, home)
    fav_is_home = fav == home

    home_r = _team_form_ratios(home, match_date, hist)
    away_r = _team_form_ratios(away, match_date, hist)
    if home_r is None or away_r is None:
        return None
    h_atk, _, _ = home_r
    a_atk, _, _ = away_r
    fav_form = h_atk if fav_is_home else a_atk
    dog_form = a_atk if fav_is_home else h_atk
    if fav_form >= dog_form + 0.05:
        return None

    strength = min(1.0, scale * (dog_form - fav_form + 0.15))
    if fav_is_home:
        log_h = -strength * max_abs_log
        log_a = strength * max_abs_log * 0.5
    else:
        log_h = strength * max_abs_log * 0.5
        log_a = -strength * max_abs_log
    return FactorBreakdown(
        name="fav_pressure",
        home_mult=math.exp(log_h),
        away_mult=math.exp(log_a),
        detail=f"{fav} favourite but cold form vs {dog}",
    )
