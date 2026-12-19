"""Physics-inspired dynamics for international football strength.

Three ideas not in the baseline Elo→Poisson stack:

1. **Ornstein–Uhlenbeck form** — latent strength mean-reverts to Elo with speed κ;
   recent over/under-performance pulls rating temporarily (stochastic calculus).

2. **Damped momentum** — goal-differential *velocity* with exponential friction
   (Newtonian: hot/cold runs decay rather than persisting forever).

3. **Entropy trust** — Shannon entropy of the model 1X2 vector sets how much
   to lean on market odds when blending (high uncertainty → more market weight).

All coefficients are config-driven priors with hard caps; disabled by default
sub-components fall back to neutral (no change).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from utils import get_config


def _dcfg(key: str, default: float) -> float:
    return float(get_config(f"dynamics.{key}", default))


def _dcfg_bool(key: str, default: bool) -> bool:
    return bool(get_config(f"dynamics.{key}", default))


def _recency_weights(n: int, half_life: float) -> List[float]:
    if n <= 0:
        return []
    return [math.exp(-i / max(half_life, 1e-6)) for i in range(n)]


def _weighted_goal_diff(matches: List[dict], half_life: float) -> Tuple[float, int]:
    if not matches:
        return 0.0, 0
    weights = _recency_weights(len(matches), half_life)
    wsum = sum(weights) or 1.0
    gd = sum(w * (m.get("gf", 0) - m.get("ga", 0)) for w, m in zip(weights, matches)) / wsum
    return float(gd), len(matches)


def ou_form_elo_delta(elo: float, matches: List[dict]) -> Tuple[float, str]:
    """OU mean-reversion: recent performance pulls Elo, reverts toward baseline.

    F = Elo + pull * (perf_elo - Elo) * (1 - κ)
    pull = 1 - exp(-α * n)  (more data → stronger short-run signal)
    perf_elo = Elo + gd_to_elo * weighted_goal_diff
    """
    if not _dcfg_bool("ou_form.enabled", True):
        return 0.0, ""
    kappa = _dcfg("ou_form.kappa", 0.35)
    alpha = _dcfg("ou_form.alpha", 0.22)
    gd_scale = _dcfg("ou_form.gd_elo_scale", 85.0)
    half_life = _dcfg("ou_form.half_life_matches", 5.0)
    max_delta = _dcfg("ou_form.max_elo_delta", 110.0)

    gd, n = _weighted_goal_diff(matches, half_life)
    if n == 0:
        return 0.0, ""
    pull = 1.0 - math.exp(-alpha * min(n, 12))
    perf_elo = elo + gd_scale * gd
    delta = pull * (perf_elo - elo) * (1.0 - kappa)
    delta = max(-max_delta, min(max_delta, delta))
    return delta, f"OU gd {gd:+.2f}/g n={n} Δ{delta:+.0f}"


def momentum_elo_delta(matches: List[dict]) -> Tuple[float, str]:
    """Damped velocity: v = Σ w_i (gf-ga)_i; boost = friction * tanh(v)."""
    if not _dcfg_bool("momentum.enabled", True):
        return 0.0, ""
    half_life = _dcfg("momentum.half_life_matches", 3.0)
    scale = _dcfg("momentum.elo_scale", 45.0)
    max_delta = _dcfg("momentum.max_elo_delta", 70.0)

    gd, n = _weighted_goal_diff(matches, half_life)
    if n == 0:
        return 0.0, ""
    delta = scale * math.tanh(gd)
    delta = max(-max_delta, min(max_delta, delta))
    return delta, f"mom v={gd:+.2f} Δ{delta:+.0f}"


def dynamics_elo_adjustments(
    home: str,
    away: str,
    home_elo: float,
    away_elo: float,
    hist,
    match_date=None,
) -> Tuple[float, float, str]:
    """Combined OU + momentum Elo tilts for home and away."""
    if not _dcfg_bool("enabled", True) or hist is None:
        return 0.0, 0.0, ""

    lookback = int(_dcfg("lookback_matches", 12))
    h_matches = hist.recent_matches(home, before_date=match_date, max_matches=lookback)
    a_matches = hist.recent_matches(away, before_date=match_date, max_matches=lookback)

    h_ou, h_ou_d = ou_form_elo_delta(home_elo, h_matches)
    a_ou, a_ou_d = ou_form_elo_delta(away_elo, a_matches)
    h_mom, h_mom_d = momentum_elo_delta(h_matches)
    a_mom, a_mom_d = momentum_elo_delta(a_matches)

    w_ou = _dcfg("ou_form.weight", 0.65)
    w_mom = _dcfg("momentum.weight", 0.35)
    h_delta = w_ou * h_ou + w_mom * h_mom
    a_delta = w_ou * a_ou + w_mom * a_mom

    cap = _dcfg("combined_max_elo_delta", 130.0)
    h_delta = max(-cap, min(cap, h_delta))
    a_delta = max(-cap, min(cap, a_delta))

    detail = " | ".join(x for x in (h_ou_d, h_mom_d, a_ou_d, a_mom_d) if x)
    return h_delta, a_delta, detail


def outcome_entropy(p_home: float, p_draw: float, p_away: float) -> float:
    """Normalized Shannon entropy of 1X2 (0 = certain, 1 = max uncertainty)."""
    eps = 1e-12
    probs = [max(eps, p) for p in (p_home, p_draw, p_away)]
    s = sum(probs)
    probs = [p / s for p in probs]
    h = -sum(p * math.log(p) for p in probs)
    h_max = math.log(3.0)
    return h / h_max if h_max > 0 else 1.0


def entropy_market_blend_k(
    p_home: float,
    p_draw: float,
    p_away: float,
    base_k: Optional[float] = None,
) -> float:
    """Dynamic market weight: trust books more when model is uncertain."""
    if not _dcfg_bool("entropy_blend.enabled", True):
        return float(base_k if base_k is not None else get_config("odds.blend_k", 0.25))
    base = float(base_k if base_k is not None else _dcfg("entropy_blend.base_k", 0.20))
    entropy_w = _dcfg("entropy_blend.entropy_weight", 0.18)
    k = base + entropy_w * outcome_entropy(p_home, p_draw, p_away)
    k_min = _dcfg("entropy_blend.k_min", 0.05)
    k_max = _dcfg("entropy_blend.k_max", 0.45)
    return max(k_min, min(k_max, k))
