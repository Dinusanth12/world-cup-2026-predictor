"""Monte Carlo simulation for same-game parlays (3–4 legs).

Ranks combos by simulated hit rate in a configurable band — safe enough to
return profit sometimes, not so safe that odds are worthless.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils import get_config


def _parlay_cfg(key: str, default: Any) -> Any:
    return get_config(f"betting.parlay.{key}", default)


def _parse_ou_line(market: str, selection: str) -> Optional[float]:
    for src in (selection, market):
        m = re.search(r"(\d+(?:\.\d+)?)", str(src))
        if m:
            return float(m.group(1))
    return None


def leg_wins_from_score(
    pick: Any,
    home: str,
    away: str,
    h: int,
    a: int,
) -> bool:
    """Whether a pick wins given full-time score (h=home, a=away)."""
    market = str(getattr(pick, "market", "") or "")
    sel = str(getattr(pick, "selection", "") or "").strip()
    sl = sel.lower()

    if market == "1X2":
        if sel == home:
            return h > a
        if sel == away:
            return a > h
        return h == a

    if market.startswith("O/U") or "o/u" in market.lower():
        line = _parse_ou_line(market, sel)
        if line is None:
            return False
        total = h + a
        if "under" in sl:
            return total < line if float(line).is_integer() else total <= int(line)
        return total > line if float(line).is_integer() else total > int(line)

    if market == "BTTS":
        both = h >= 1 and a >= 1
        return both if "yes" in sl else not both

    if market == "Double chance":
        if sel == "1X":
            return h >= a
        if sel == "X2":
            return a >= h
        if sel == "12":
            return h != a
        return False

    if market.startswith("Player "):
        # Player props: Bernoulli with model_prob (handled in MC loop).
        return False

    if market == "Correct score":
        m = re.match(r"(\d+)\s*[-–]\s*(\d+)", sel)
        if m:
            return h == int(m.group(1)) and a == int(m.group(2))
        return False

    return False


def simulate_same_game_parlay(
    legs: List[Tuple[str, str, Any]],
    *,
    score_matrix: Optional[np.ndarray],
    n_sims: int = 8000,
    rng: Optional[np.random.Generator] = None,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
) -> float:
    """Estimated probability all legs win (same fixture)."""
    if not legs:
        return 0.0

    home, away = legs[0][0], legs[0][1]
    rng = rng or np.random.default_rng()

    player_legs = [(h, a, p) for h, a, p in legs if str(p.market).startswith("Player ")]
    score_legs = [(h, a, p) for h, a, p in legs if not str(p.market).startswith("Player ")]

    if (score_matrix is not None and score_matrix.size > 0) or (
        mu_home is not None and mu_away is not None
    ):
        from models.timeline_sim import resolve_goal_rates, simulate_final_scores

        mu_h, mu_a = resolve_goal_rates(mu_home=mu_home, mu_away=mu_away, score_matrix=score_matrix)
        hh, aa = simulate_final_scores(
            n_sims,
            mu_home=mu_h,
            mu_away=mu_a,
            home_goals=home_goals,
            away_goals=away_goals,
            minute=minute,
            rng=rng,
        )
    else:
        # Fallback: independent Poisson-ish from leg probs (crude).
        hh = rng.poisson(1.2, n_sims)
        aa = rng.poisson(1.0, n_sims)

    hits = np.ones(n_sims, dtype=bool)
    for _, _, pick in score_legs:
        wins = np.array([leg_wins_from_score(pick, home, away, int(h), int(a)) for h, a in zip(hh, aa)])
        hits &= wins

    for _, _, pick in player_legs:
        p = float(getattr(pick, "model_prob", 0) or 0)
        p = max(0.05, min(0.95, p))
        hits &= rng.random(n_sims) < p

    return float(hits.mean())


def _target_band(n_legs: int) -> Tuple[float, float, float]:
    """(min, max, ideal) simulated hit rate for n legs."""
    if n_legs >= 4:
        lo = float(_parlay_cfg("same_game_sim_target_4leg_min", 0.16))
        hi = float(_parlay_cfg("same_game_sim_target_4leg_max", 0.32))
        mid = float(_parlay_cfg("same_game_sim_target_4leg_ideal", 0.24))
    else:
        lo = float(_parlay_cfg("same_game_sim_target_3leg_min", 0.22))
        hi = float(_parlay_cfg("same_game_sim_target_3leg_max", 0.42))
        mid = float(_parlay_cfg("same_game_sim_target_3leg_ideal", 0.32))
    return lo, hi, mid


def score_parlay_for_sgp(
    sim_prob: float,
    n_legs: int,
    *,
    model_prob: float,
) -> float:
    """Higher = better fit in the sweet spot (not too safe, not too risky)."""
    lo, hi, mid = _target_band(n_legs)
    if sim_prob < lo or sim_prob > hi:
        # Penalize outside band but keep sortable.
        dist = min(abs(sim_prob - lo), abs(sim_prob - hi))
        return -dist - 0.5
    # Inside band: prefer center, slight boost for higher model_prob legs.
    return 1.0 - abs(sim_prob - mid) + 0.05 * model_prob


def annotate_parlay_sim(
    parlay: Any,
    *,
    home: str,
    away: str,
    score_matrix: Optional[np.ndarray],
    picks_by_key: Optional[Dict[Tuple[str, str], Any]] = None,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
) -> Dict[str, Any]:
    """Add sim_prob and sim_fair_odds to parlay dict."""
    n_sims = int(_parlay_cfg("same_game_sim_n", 8000))
    legs_tuples: List[Tuple[str, str, Any]] = []
    for leg in parlay.legs:
        key = (leg.get("market"), leg.get("selection"))
        pick = picks_by_key.get(key) if picks_by_key else None
        if pick is None:
            from models.betting_analysis import BettingPick
            pick = BettingPick(
                market=leg.get("market", ""),
                selection=leg.get("selection", ""),
                model_prob=float(leg.get("model_prob", 0.5)),
                market_prob=0.0,
                decimal_odds=float(leg.get("odds", 2)),
                edge_pct=0.0,
                ev_per_unit=0.0,
            )
        legs_tuples.append((home, away, pick))

    sim_p = simulate_same_game_parlay(
        legs_tuples,
        score_matrix=score_matrix,
        n_sims=n_sims,
        mu_home=mu_home,
        mu_away=mu_away,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
    )
    lo, hi, _ = _target_band(parlay.n_legs)
    in_band = lo <= sim_p <= hi
    return {
        "sim_prob": round(sim_p, 4),
        "sim_fair_odds": round(1.0 / sim_p, 2) if sim_p > 0 else 0.0,
        "sim_in_band": in_band,
        "sim_band": f"{lo:.0%}–{hi:.0%}",
    }
