"""Extended team signals: chemistry, opponent-weighted form, experience, upset risk."""

from __future__ import annotations

import logging
import math
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from factors.adjustments import FactorBreakdown, _clip, _fcfg, _recency_weights, _team_form_ratios
from utils import get_config

logger = logging.getLogger(__name__)


def _ts_cfg(key: str, default: Any) -> Any:
    return get_config(f"factors.team_signals.{key}", default)


def _opponent_elo_map(hist, before_date: Optional[date], lookback: int = 400) -> Dict[str, float]:
    """Rough opponent strength from recent intl goal differential (folded names)."""
    from ingestion.history import _fold

    stats: Dict[str, List[float]] = {}
    rows = hist._load_rows() if hasattr(hist, "_load_rows") else []
    for row in reversed(rows):
        if before_date and row["date"] >= before_date:
            continue
        for side, gf, ga in (
            (row["home_fold"], row["home_score"], row["away_score"]),
            (row["away_fold"], row["away_score"], row["home_score"]),
        ):
            stats.setdefault(side, []).append(gf - ga)
            if sum(len(v) for v in stats.values()) > lookback * 2:
                break
    out: Dict[str, float] = {}
    for team, gds in stats.items():
        if not gds:
            continue
        avg = sum(gds[:20]) / min(20, len(gds))
        out[team] = 1500.0 + 40.0 * _clip(avg, -2.5, 2.5)
    return out


def opponent_weighted_form_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
) -> Optional[FactorBreakdown]:
    """Recent intl form weighted by opponent strength (stronger foes count more)."""
    if not _ts_cfg("opponent_form.enabled", True) or hist is None:
        return None
    lookback = int(_ts_cfg("opponent_form.lookback_matches", 12))
    half_life = float(_ts_cfg("opponent_form.half_life_matches", 5))
    weight = float(_ts_cfg("opponent_form.weight", 0.28))
    shrink_k = float(_ts_cfg("opponent_form.shrink_k", 6))
    max_abs_log = float(_ts_cfg("opponent_form.max_abs_log", 0.12))
    mu0 = float(get_config("goal_model.base_mu", 1.35))

    opp_elo = _opponent_elo_map(hist, match_date)

    def side_signal(team: str, fallback_elo: float) -> Tuple[float, int]:
        from ingestion.history import _fold

        matches = hist.recent_matches(team, before_date=match_date, max_matches=lookback)
        if not matches:
            return 0.0, 0
        weights = _recency_weights(len(matches), half_life)
        wsum = 0.0
        gd_w = 0.0
        for w, m in zip(weights, matches):
            opp = _fold(m["opponent"])
            o_elo = opp_elo.get(opp, fallback_elo)
            ow = max(0.55, o_elo / 1500.0)
            gd_w += w * ow * (m["gf"] - m["ga"])
            wsum += w * ow
        if wsum <= 0:
            return 0.0, 0
        return gd_w / wsum / mu0, len(matches)

    h_sig, h_n = side_signal(home, float(home_elo or 1500))
    a_sig, a_n = side_signal(away, float(away_elo or 1500))
    if h_n == 0 and a_n == 0:
        return None

    def shrunk(sig: float, n: int) -> float:
        lam = weight * (n / (n + shrink_k))
        return 1.0 + lam * _clip(sig, -1.2, 1.2)

    h_s = shrunk(h_sig, h_n) if h_n else 1.0
    a_s = shrunk(a_sig, a_n) if a_n else 1.0
    log_h = _clip(0.5 * (math.log(h_s) + math.log(2.0 - a_s)), -max_abs_log, max_abs_log)
    log_a = _clip(0.5 * (math.log(a_s) + math.log(2.0 - h_s)), -max_abs_log, max_abs_log)
    return FactorBreakdown(
        name="opp_form",
        home_mult=math.exp(log_h),
        away_mult=math.exp(log_a),
        detail=f"H[{h_n}] sig {h_sig:+.2f}, A[{a_n}] sig {a_sig:+.2f} (opp-weighted)",
    )


def squad_chemistry_factor(home: str, away: str) -> Optional[FactorBreakdown]:
    """Teammates at the same club + league tier cohesion."""
    if not _ts_cfg("chemistry.enabled", True):
        return None
    max_abs_log = float(_ts_cfg("chemistry.max_abs_log", 0.06))
    scale = float(_ts_cfg("chemistry.scale", 0.35))
    try:
        from ingestion.squad_value import squad_chemistry

        h = squad_chemistry(home)
        a = squad_chemistry(away)
    except Exception as e:
        logger.debug("Chemistry factor skipped: %s", e)
        return None
    if h is None and a is None:
        return None
    h_score = float(h["score"]) if h else 0.5
    a_score = float(a["score"]) if a else 0.5
    diff = _clip(scale * (h_score - a_score), -max_abs_log, max_abs_log)
    if abs(diff) < 1e-4:
        return None
    return FactorBreakdown(
        name="chemistry",
        home_mult=math.exp(diff),
        away_mult=math.exp(-diff),
        detail=" | ".join(x["detail"] for x in (h, a) if x),
    )


def squad_experience_factor(home: str, away: str) -> Optional[FactorBreakdown]:
    """Intl caps + WC squad tenure from Transfermarkt roster."""
    if not _ts_cfg("experience.enabled", True):
        return None
    max_abs_log = float(_ts_cfg("experience.max_abs_log", 0.07))
    scale = float(_ts_cfg("experience.scale", 0.30))
    try:
        from ingestion.squad_value import squad_experience

        h = squad_experience(home)
        a = squad_experience(away)
    except Exception as e:
        logger.debug("Experience factor skipped: %s", e)
        return None
    if h is None and a is None:
        return None
    h_score = float(h["score"]) if h else 0.5
    a_score = float(a["score"]) if a else 0.5
    diff = _clip(scale * (h_score - a_score), -max_abs_log, max_abs_log)
    if abs(diff) < 1e-4:
        return None
    return FactorBreakdown(
        name="experience",
        home_mult=math.exp(diff),
        away_mult=math.exp(-diff),
        detail=" | ".join(x["detail"] for x in (h, a) if x),
    )


def upset_risk_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
) -> Optional[FactorBreakdown]:
    """Elo underdog with hot form / H2H — tighten favourite, boost underdog."""
    if not _ts_cfg("upset.enabled", True) or hist is None:
        return None
    gap_min = float(_ts_cfg("upset.elo_gap_min", 80))
    gap_max = float(_ts_cfg("upset.elo_gap_max", 280))
    form_w = float(_ts_cfg("upset.form_weight", 0.45))
    h2h_w = float(_ts_cfg("upset.h2h_weight", 0.25))
    streak_w = float(_ts_cfg("upset.streak_weight", 0.30))
    max_abs_log = float(_ts_cfg("upset.max_abs_log", 0.11))
    fav_damp = float(_ts_cfg("upset.favourite_damp", 0.55))
    dog_boost = float(_ts_cfg("upset.underdog_boost", 0.65))

    h_elo = float(home_elo or 1500)
    a_elo = float(away_elo or 1500)
    gap = h_elo - a_elo
    if abs(gap) < gap_min or abs(gap) > gap_max:
        return None

    fav, dog = (home, away) if gap > 0 else (away, home)
    fav_is_home = fav == home

    home_r = _team_form_ratios(home, match_date, hist)
    away_r = _team_form_ratios(away, match_date, hist)
    if home_r is None or away_r is None:
        return None
    h_atk, _, _ = home_r
    a_atk, _, _ = away_r
    form_edge = (h_atk - a_atk) if fav_is_home else (a_atk - h_atk)
    if form_edge > -0.05:
        return None

    h2h = hist.head_to_head(home, away, before_date=match_date, max_matches=8)
    h2h_dog_pts = 0
    for m in h2h:
        gf, ga = m["gf"], m["ga"]
        if fav == home:
            dog_gf = ga if m.get("a_is_home") else gf
            dog_ga = gf if m.get("a_is_home") else ga
        else:
            dog_gf = gf if not m.get("a_is_home") else ga
            dog_ga = ga if not m.get("a_is_home") else gf
        if dog_gf > dog_ga:
            h2h_dog_pts += 1
        elif dog_gf == dog_ga:
            h2h_dog_pts += 0.5
    h2h_signal = h2h_dog_pts / max(len(h2h), 1) - 0.33

    dog_streak = hist.unbeaten_streak(dog, before_date=match_date, max_scan=40)
    streak_signal = min(1.0, max(0.0, (dog_streak - 2) / 10.0))

    upset_score = form_w * (-form_edge) + h2h_w * h2h_signal + streak_w * streak_signal
    if upset_score < float(_ts_cfg("upset.min_score", 0.35)):
        return None

    strength = min(1.0, upset_score)
    if fav_is_home:
        log_h = -fav_damp * strength * max_abs_log
        log_a = dog_boost * strength * max_abs_log
    else:
        log_h = dog_boost * strength * max_abs_log
        log_a = -fav_damp * strength * max_abs_log
    return FactorBreakdown(
        name="upset_risk",
        home_mult=math.exp(log_h),
        away_mult=math.exp(log_a),
        detail=f"Upset risk {dog} vs {fav} (score {upset_score:.2f}, streak {dog_streak})",
    )
