"""Bayesian / Kalman Elo updating from recent international results.

Public eloratings.net gives a *point* rating. This module treats it as a
Gaussian prior and updates with a one-dimensional Kalman filter over recent
internationals:

    prior:     R ~ N(R_public, sigma_0^2)
    observe:   match score W in {0, 0.5, 1} vs Elo-implied expectation
    posterior: used as the effective rating entering the Poisson core

This is distinct from OU form (calibration/dynamics.py): Bayesian updating
accumulates evidence from each result; OU captures mean-reversion of a latent
form state. Both are capped and shrink when data is sparse.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

from utils import get_config


def _bcfg(key: str, default: float) -> float:
    return float(get_config(f"bayesian_elo.{key}", default))


def _bcfg_bool(key: str, default: bool) -> bool:
    return bool(get_config(f"bayesian_elo.{key}", default))


def _expected_score(r_self: float, r_opp: float, *, home: bool, home_adv: float) -> float:
    dr = (r_self + home_adv if home else r_self) - (r_opp if home else r_opp + home_adv)
    return 1.0 / (1.0 + 10.0 ** (-dr / 400.0))


def kalman_elo_posterior(
    public_elo: float,
    matches: List[dict],
    opponent_elo: Callable[[str], float],
    *,
    home_adv: float = 80.0,
) -> Tuple[float, float]:
    """Kalman-style posterior mean and std (Elo points) after recent matches."""
    if not matches:
        return public_elo, _bcfg("prior_std", 280.0)

    prior_var = _bcfg("prior_std", 280.0) ** 2
    obs_var = _bcfg("obs_var", 0.11)
    process_var = _bcfg("process_noise", 420.0) ** 2
    k_scale = _bcfg("innovation_elo_scale", 380.0)

    mean = float(public_elo)
    var = prior_var

    # Oldest-first for causal filtering.
    for m in reversed(matches):
        opp = m.get("opponent", "")
        r_opp = float(opponent_elo(opp) or 1500.0)
        home = bool(m.get("is_home", True))
        gf, ga = int(m.get("gf", 0)), int(m.get("ga", 0))
        w = 1.0 if gf > ga else (0.5 if gf == ga else 0.0)
        we = _expected_score(mean, r_opp, home=home, home_adv=home_adv)
        innov = w - we

        # Predict step: inflate uncertainty (teams drift between games).
        var = var + process_var
        gain = var / (var + obs_var)
        mean = mean + gain * innov * k_scale
        var = (1.0 - gain) * var

    std = math.sqrt(max(var, 1.0))
    return mean, std


def bayesian_elo_adjustments(
    home: str,
    away: str,
    home_elo: float,
    away_elo: float,
    hist,
    match_date=None,
) -> Tuple[float, float, str]:
    """Return (delta_home, delta_away, detail) vs input Elos."""
    if not _bcfg_bool("enabled", True) or hist is None:
        return 0.0, 0.0, ""

    lookback = int(_bcfg("lookback_matches", 15))
    max_delta = _bcfg("max_elo_delta", 100.0)
    home_adv = _bcfg("home_adv_elo", 80.0)

    try:
        from ingestion.elo import EloRatingFetcher

        fetcher = EloRatingFetcher()
        rankings = fetcher._load_world_rankings()
        cache: dict = {}

        def opp_elo(name: str) -> float:
            if name not in cache:
                row = fetcher._match_ranking(name, rankings)
                cache[name] = float(row["elo"]) if row else 1500.0
            return cache[name]
    except Exception:
        opp_elo = lambda _n: 1500.0  # noqa: E731

    h_matches = hist.recent_matches(home, before_date=match_date, max_matches=lookback)
    a_matches = hist.recent_matches(away, before_date=match_date, max_matches=lookback)

    h_post, h_std = kalman_elo_posterior(home_elo, h_matches, opp_elo, home_adv=home_adv)
    a_post, a_std = kalman_elo_posterior(away_elo, a_matches, opp_elo, home_adv=home_adv)

    h_delta = max(-max_delta, min(max_delta, h_post - home_elo))
    a_delta = max(-max_delta, min(max_delta, a_post - away_elo))
    detail = f"Bayes H Δ{h_delta:+.0f} (±{h_std:.0f}) A Δ{a_delta:+.0f} (±{a_std:.0f})"
    return h_delta, a_delta, detail
