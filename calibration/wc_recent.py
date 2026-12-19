"""Recency-aware World Cup calibration (no-lookahead).

Learns short-horizon tournament dynamics (draw-heavy, cautious totals) from
finished WC games **before** the target date, then blends that signal with the
long-run history calibration. Uses median totals so blowouts (e.g. 7-1) do not
inflate expected goals for typical group games.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import List, Tuple

from ingestion.worldcup import WorldCupFetcher
from utils import get_config


def _cfg(key: str, default):
    return get_config(f"goal_model.wc_recent.{key}", default)


@dataclass(frozen=True)
class RecentWcAdjustments:
    """Blended adjustments ready for the forward prediction path."""

    lam_mult: float = 1.0
    draw_bias: float = 0.44
    strength: float = 0.0
    n_games: int = 0
    draw_rate: float = 0.0
    median_total_goals: float = 0.0


def _exp_weight(days_ago: int, half_life_days: float) -> float:
    if half_life_days <= 0:
        return 1.0
    return math.exp(-math.log(2.0) * (days_ago / half_life_days))


def _weighted_median(values: List[Tuple[float, float]]) -> float:
    """Weighted median of (value, weight) pairs."""
    if not values:
        return 0.0
    pairs = sorted(values, key=lambda x: x[0])
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        return statistics.median(v for v, _ in pairs)
    half = total_w / 2.0
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= half:
            return float(val)
    return float(pairs[-1][0])


def _blend_toward_observed(
    baseline: float,
    observed: float,
    strength: float,
) -> float:
    s = max(0.0, min(1.0, float(strength)))
    return (1.0 - s) * float(baseline) + s * float(observed)


@lru_cache(maxsize=256)
def wc_recent_adjustments(before_date: date) -> RecentWcAdjustments:
    """Point-in-time WC tournament signal blended with history defaults."""
    history_draw_bias = float(_cfg("history_draw_bias", 0.44))
    history_total_ref = float(_cfg("history_total_goals_ref", 2.55))
    history_draw_ref = float(_cfg("history_draw_rate_ref", 0.30))

    if not bool(_cfg("enabled", True)):
        return RecentWcAdjustments(draw_bias=history_draw_bias)

    wc = WorldCupFetcher()
    games = wc.all_fixtures(finished_only=True) or []
    if not games:
        return RecentWcAdjustments(draw_bias=history_draw_bias)

    half_life = float(_cfg("half_life_days", 5.0))
    window_days = int(_cfg("window_days", 21))
    min_games = int(_cfg("min_games", 4))
    max_strength = float(_cfg("max_strength", 0.82))
    full_strength_games = int(_cfg("full_strength_games", 10))

    weighted_totals: List[Tuple[float, float]] = []
    w_draw = 0.0
    w_sum = 0.0
    n = 0

    for g in games:
        ctx = wc.fixture_context(g.get("home_team_name_en", ""), g.get("away_team_name_en", ""))
        md = ctx.get("match_date")
        if not isinstance(md, date):
            continue
        if md >= before_date:
            continue
        days_ago = (before_date - md).days
        if days_ago < 0 or days_ago > window_days:
            continue

        try:
            hg = int(g.get("home_score"))
            ag = int(g.get("away_score"))
        except Exception:
            continue

        w = _exp_weight(days_ago, half_life)
        w_sum += w
        weighted_totals.append((float(hg + ag), w))
        w_draw += w * (1.0 if hg == ag else 0.0)
        n += 1

    if n < min_games or w_sum <= 0:
        return RecentWcAdjustments(n_games=n, draw_bias=history_draw_bias)

    obs_median_total = _weighted_median(weighted_totals)
    w_goals = sum(w * t for t, w in weighted_totals)
    obs_mean_total = w_goals / w_sum if w_sum > 0 else obs_median_total
    # Trimmed mean resists single blowouts but keeps tournament scoring level.
    trim_vals = sorted(t for t, _ in weighted_totals)
    if len(trim_vals) > 4:
        core = trim_vals[1:-1]
        obs_trim_total = sum(core) / len(core)
    else:
        obs_trim_total = obs_mean_total
    obs_goals_total = 0.55 * obs_trim_total + 0.45 * obs_mean_total
    obs_draw_rate = w_draw / w_sum

    # Ramp blend strength with sample size — more finished WC games => more tournament weight.
    strength = max_strength * min(1.0, n / max(full_strength_games, 1))

    # Total goals: blend toward observed tournament scoring (not median shrink).
    obs_lam_mult = obs_goals_total / history_total_ref if history_total_ref > 0 else 1.0
    lam_min = float(_cfg("lam_mult_min", 1.0))
    lam_max = float(_cfg("lam_mult_max", 1.20))
    obs_lam_mult = max(lam_min, min(lam_max, obs_lam_mult))
    lam_mult = _blend_toward_observed(1.0, obs_lam_mult, strength)

    # Draw bias: map observed tournament draw rate onto calibration draw_bias scale.
    k = float(_cfg("draw_bias_k", 1.25))
    eps = 1e-6
    p_obs = max(eps, min(1.0 - eps, obs_draw_rate))
    p_ref = max(eps, min(1.0 - eps, history_draw_ref))
    obs_draw_bias = history_draw_bias + k * (math.log(p_obs) - math.log(p_ref))
    bias_min = float(_cfg("draw_bias_min", 0.15))
    bias_max = float(_cfg("draw_bias_max", 0.72))
    obs_draw_bias = max(bias_min, min(bias_max, obs_draw_bias))
    draw_bias = _blend_toward_observed(history_draw_bias, obs_draw_bias, strength)

    return RecentWcAdjustments(
        lam_mult=float(lam_mult),
        draw_bias=float(draw_bias),
        strength=float(strength),
        n_games=n,
        draw_rate=float(obs_draw_rate),
        median_total_goals=float(obs_median_total),
    )
