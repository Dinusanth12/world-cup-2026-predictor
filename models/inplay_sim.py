"""In-play (live score) match simulation via forward timeline Monte Carlo."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from utils import get_config

# Set by CLI (--live-score / --live-minute) for a single predict call.
_CLI_LIVE_OVERRIDE: Optional[Dict[str, Any]] = None


def _remaining_fraction(minute: int, *, period_minutes: int = 90) -> float:
    from models.match_clock import active_play_count, wc2026_format_enabled

    m = max(0, min(int(minute), period_minutes))
    if wc2026_format_enabled():
        full = max(1, active_play_count(1, period_minutes))
        rem = active_play_count(m + 1, period_minutes)
        return max(0.05, rem / float(full))
    return max(0.05, (period_minutes - m) / float(period_minutes))


def _poisson_pmf(k: int, mu: float) -> float:
    """P(N=k) for Poisson(mu); mu=0 => mass at k=0 only."""
    if mu <= 0:
        return 1.0 if k == 0 else 0.0
    if k < 0:
        return 0.0
    from math import exp, lgamma

    return float(exp(k * np.log(mu) - mu - lgamma(k + 1)))


def _implied_goal_rates(matrix: np.ndarray) -> Tuple[float, float]:
    """Expected home/away goals from a full-match score matrix."""
    from models.timeline_sim import implied_goal_rates

    return implied_goal_rates(matrix)


def conditional_score_matrix(
    matrix: np.ndarray,
    *,
    home_goals: int,
    away_goals: int,
    minute: int = 90,
) -> np.ndarray:
    """Renormalize score matrix for remaining time given current score.

    Legacy analytic conditional — prefer :func:`inplay_outcome_probs` (timeline MC).
    """
    if matrix is None or matrix.size == 0:
        return matrix

    frac = _remaining_fraction(minute)
    h0, a0 = int(home_goals), int(away_goals)
    max_g = matrix.shape[0] - 1
    mu_h, mu_a = _implied_goal_rates(matrix)
    mu_h_rem = mu_h * frac
    mu_a_rem = mu_a * frac

    out = np.zeros_like(matrix)
    max_rh = max(0, max_g - h0)
    max_ra = max(0, max_g - a0)
    for rh in range(max_rh + 1):
        ph = _poisson_pmf(rh, mu_h_rem)
        if ph <= 0:
            continue
        for ra in range(max_ra + 1):
            pa = _poisson_pmf(ra, mu_a_rem)
            if pa <= 0:
                continue
            out[h0 + rh, a0 + ra] = ph * pa

    s = out.sum()
    if s <= 0:
        out = np.zeros_like(matrix)
        if h0 <= max_g and a0 <= max_g:
            out[h0, a0] = 1.0
        return out
    return out / s


def inplay_outcome_probs(
    matrix: np.ndarray,
    *,
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    minute: int,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    n_sims: Optional[int] = None,
) -> Dict[str, Any]:
    """Win/draw/loss and expected final score from live state (timeline Monte Carlo)."""
    from models.timeline_sim import aggregate_timeline_sim

    if matrix is None and mu_home is None:
        return {}

    if n_sims is None:
        n_sims = int(get_config("betting.timeline_sim.n_sims", 10_000))

    return aggregate_timeline_sim(
        home=home,
        away=away,
        mu_home=mu_home,
        mu_away=mu_away,
        score_matrix=matrix,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
        n_sims=n_sims,
    )


def parse_live_from_wc_ctx(wc_ctx: dict) -> Optional[Tuple[int, int, int]]:
    """Return (home_goals, away_goals, minute) if match appears in progress."""
    from ingestion.live_scores import is_in_progress, parse_minute_from_elapsed

    if not is_in_progress(wc_ctx):
        return None
    try:
        hg = wc_ctx.get("home_goals")
        ag = wc_ctx.get("away_goals")
        if hg is None or ag is None:
            score = wc_ctx.get("score")
            if score and "-" in str(score):
                parts = str(score).split("-")
                hg, ag = int(parts[0]), int(parts[1])
            else:
                return None
        if wc_ctx.get("live_minute") is not None:
            minute = int(wc_ctx["live_minute"])
        else:
            minute = parse_minute_from_elapsed(wc_ctx.get("time_elapsed"), default=60)
        return int(hg), int(ag), minute
    except (TypeError, ValueError):
        return None
