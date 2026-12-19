"""Close-match balance layer — shrink xG gaps and 1X2 overconfidence.

International games with moderate Elo gaps (e.g. Iran vs New Zealand) are
draw-heavy and lower-scoring than raw Poisson on Elo-implied mus suggests.
This module applies a continuous parity shrink before the score matrix and
blends 1X2 probabilities toward a draw-aware prior when the rating gap is small.
"""

from __future__ import annotations

from typing import Tuple

from utils import get_config


def _cfg(key: str, default):
    return get_config(f"goal_model.match_balance.{key}", default)


def elo_dr(home_elo: float, away_elo: float) -> float:
    return abs(float(home_elo) - float(away_elo)) / 400.0


def balance_mus(
    mu_h: float,
    mu_a: float,
    home_elo: float,
    away_elo: float,
) -> Tuple[float, float]:
    """Shrink expected goal gap when Elo ratings are close."""
    if not bool(_cfg("enabled", True)):
        return mu_h, mu_a

    dr = elo_dr(home_elo, away_elo)
    open_dr = float(_cfg("gap_open_dr", 0.85))
    min_frac = float(_cfg("min_gap_fraction", 0.38))

    if dr >= open_dr:
        return mu_h, mu_a

    t = dr / open_dr if open_dr > 0 else 1.0
    gap_mult = min_frac + (1.0 - min_frac) * t

    mid = 0.5 * (mu_h + mu_a)
    gap = 0.5 * (mu_h - mu_a)
    return float(mid + gap * gap_mult), float(mid - gap * gap_mult)


def _close_prior(home_elo: float, away_elo: float, host_sign: float = 0.0) -> Tuple[float, float, float]:
    """Draw-heavy 1X2 prior for evenly-matched sides."""
    base_h = float(_cfg("prior_home", 0.34))
    base_d = float(_cfg("prior_draw", 0.32))
    base_a = float(_cfg("prior_away", 0.34))
    ha = float(_cfg("prior_home_edge", 0.04)) * float(host_sign)
    if home_elo >= away_elo:
        p_h = base_h + ha
        p_a = base_a - ha * 0.5
    else:
        p_h = base_h - ha * 0.5
        p_a = base_a + ha
    p_d = base_d
    s = p_h + p_d + p_a
    return p_h / s, p_d / s, p_a / s


def balance_1x2(
    p_home: float,
    p_draw: float,
    p_away: float,
    home_elo: float,
    away_elo: float,
    host_sign: float = 0.0,
    *,
    total_mu: float | None = None,
) -> Tuple[float, float, float]:
    """Blend Poisson 1X2 toward close-match prior when Elo gap is moderate."""
    if not bool(_cfg("enabled", True)):
        return p_home, p_draw, p_away

    dr = elo_dr(home_elo, away_elo)
    blend_dr = float(_cfg("prob_blend_dr", 0.72))
    max_w = float(_cfg("prob_blend_weight", 0.42))
    fav_suppress_dr = float(_cfg("favorite_suppress_dr", 0.42))

    if dr >= blend_dr:
        w = 0.0
    else:
        w = max_w * (1.0 - dr / blend_dr) if blend_dr > 0 else 0.0

    if dr >= fav_suppress_dr:
        w *= max(0.0, 1.0 - (dr - fav_suppress_dr) / 0.35)

    both_strong = float(_cfg("both_strong_elo", 1840))
    if min(float(home_elo), float(away_elo)) >= both_strong:
        boost = float(_cfg("both_strong_blend_boost", 0.20))
        strong_fav_dr = float(_cfg("strong_favorite_dr", 0.38))
        if dr > strong_fav_dr:
            boost *= max(0.0, 1.0 - (dr - strong_fav_dr) / 0.28)
        w = min(w + boost, float(_cfg("both_strong_blend_cap", 0.58)))

    if total_mu is not None and total_mu < float(_cfg("low_total_threshold", 2.35)):
        if min(float(home_elo), float(away_elo)) >= float(_cfg("low_total_min_elo", 1780)):
            w = min(
                w + float(_cfg("low_total_draw_boost", 0.14)),
                float(_cfg("both_strong_blend_cap", 0.58)),
            )

    if w <= 1e-6:
        return p_home, p_draw, p_away

    ph, pd, pa = _close_prior(home_elo, away_elo, host_sign)
    a = (1.0 - w) * p_home + w * ph
    b = (1.0 - w) * p_draw + w * pd
    c = (1.0 - w) * p_away + w * pa
    s = a + b + c
    return a / s, b / s, c / s


def is_toss_up(p_home: float, p_draw: float, p_away: float, home_elo: float, away_elo: float) -> bool:
    """True when no side has a clear edge — suppress strong 1X2 pick labels."""
    dr = elo_dr(home_elo, away_elo)
    top = max(p_home, p_draw, p_away)
    toss_dr = float(_cfg("toss_up_max_dr", 0.58))
    toss_prob = float(_cfg("toss_up_max_top_prob", 0.54))
    return dr < toss_dr and top < toss_prob
