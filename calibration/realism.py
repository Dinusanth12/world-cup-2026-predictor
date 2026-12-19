"""Soft caps so expected goals and scorelines stay realistic for internationals."""

from __future__ import annotations

from utils import get_config


def _cfg(key: str, default):
    return get_config(f"goal_model.realism.{key}", default)


def realistic_mus(
    mu_h: float,
    mu_a: float,
    home_elo: float | None = None,
    away_elo: float | None = None,
) -> tuple[float, float]:
    """Compress extreme xG tails while preserving who is favoured."""
    if not bool(_cfg("enabled", True)):
        return mu_h, mu_a

    knee = float(_cfg("knee_per_team", 2.15))
    compress = float(_cfg("compress_above_knee", 0.32))
    cap = float(_cfg("max_mu_per_team", 2.75))
    max_total = float(_cfg("max_total_goals", 4.2))

    def _soft(m: float) -> float:
        m = max(m, 0.15)
        if m <= knee:
            return m
        return min(cap, knee + (m - knee) * compress)

    mu_h, mu_a = _soft(mu_h), _soft(mu_a)

    if home_elo is not None and away_elo is not None:
        dr = abs(home_elo - away_elo) / 400.0
        tight_thr = float(_cfg("elo_tight_threshold", 0.35))
        if dr < tight_thr:
            mid = 0.5 * (mu_h + mu_a)
            gap = 0.5 * (mu_h - mu_a)
            shrink = float(_cfg("tight_match_gap_shrink", 0.55))
            mu_h = mid + gap * shrink
            mu_a = mid - gap * shrink

    total = mu_h + mu_a
    if total > max_total:
        scale = max_total / total
        mu_h *= scale
        mu_a *= scale

    return float(mu_h), float(mu_a)
