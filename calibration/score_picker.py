"""Scoreline selection and Dixon-Coles rho helpers.

Research note (walk-forward on ~21k internationals): pure matrix argmax (modal)
beats rounded-xG, outcome-conditional modal, and nearest-to-mean pickers on
exact-score hit rate (~13.3%). Total-goal accuracy improves most by calibrating
mu (expected goals), not by changing the picker.

We still expose helpers here so ``wc_goals`` can apply literature-backed tweaks:
  * dynamic rho — less draw inflation at 1-1 when the match total mu is high
    (see footballhacking.com Poisson Preds; validated +0.09pp exact-score OOS)
  * optional market-total blend — anchor lam toward de-vigged O/U lines
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from utils import get_config


def dynamic_rho(mu_h: float, mu_a: float, base_rho: float) -> float:
    """Match-adaptive Dixon-Coles rho: weaker low-score correlation when mu is high."""
    if not bool(get_config("goal_model.dynamic_rho.enabled", True)):
        return base_rho
    total = float(mu_h) + float(mu_a)
    hi = float(get_config("goal_model.dynamic_rho.high_total", 3.0))
    lo = float(get_config("goal_model.dynamic_rho.low_total", 2.4))
    rho_hi = float(get_config("goal_model.dynamic_rho.rho_high", -0.02))
    if total >= hi:
        return rho_hi
    if total <= lo:
        return base_rho
    t = (total - lo) / max(hi - lo, 1e-6)
    return base_rho + t * (rho_hi - base_rho)


def blend_total_mu(
    mu_h: float,
    mu_a: float,
    market_lam: Optional[float],
    blend_k: float,
) -> Tuple[float, float]:
    """Blend expected total goals toward a market-implied lambda, keeping the split."""
    if market_lam is None or blend_k <= 0:
        return mu_h, mu_a
    cur = mu_h + mu_a
    if cur <= 1e-9:
        return mu_h, mu_a
    sigma = mu_h / cur
    lam = (1.0 - blend_k) * cur + blend_k * float(market_lam)
    lam = max(lam, 0.5)
    return lam * sigma, lam * (1.0 - sigma)


def pick_modal_score(matrix: np.ndarray) -> Tuple[int, int]:
    """Most probable scoreline from a normalized score matrix."""
    idx = int(np.argmax(matrix))
    h, a = np.unravel_index(idx, matrix.shape)
    return int(h), int(a)


def pick_modal_score_for_outcome(matrix: np.ndarray, outcome: str) -> Tuple[int, int]:
    """Most probable scoreline within a 1X2 bucket (home / draw / away)."""
    masked = np.array(matrix, dtype=float, copy=True)
    h_idx, a_idx = np.indices(masked.shape)
    if outcome == "home":
        valid = h_idx > a_idx
    elif outcome == "away":
        valid = h_idx < a_idx
    else:
        valid = h_idx == a_idx
    masked[~valid] = -1.0
    idx = int(np.argmax(masked))
    hh, aa = np.unravel_index(idx, masked.shape)
    if masked[hh, aa] < 0:
        return pick_modal_score(matrix)
    return int(hh), int(aa)


def _is_close_match(
    p_home: float,
    p_draw: float,
    p_away: float,
    mu_h: Optional[float],
    mu_a: Optional[float],
    *,
    toss_up: bool = False,
) -> bool:
    """Tight games keep matrix draw score (e.g. 1-1) — do not force rounded xG."""
    if toss_up:
        return True
    modal = max(
        (("home", p_home), ("draw", p_draw), ("away", p_away)),
        key=lambda x: x[1],
    )[0]
    if modal == "draw":
        return True
    if mu_h is None or mu_a is None:
        return False
    max_xg_gap = float(get_config("goal_model.score_pick.close_match_max_xg_gap", 0.45))
    if abs(float(mu_h) - float(mu_a)) >= max_xg_gap:
        return False
    gap = float(get_config("goal_model.score_pick.draw_lead_gap", 0.12))
    top_side = max(p_home, p_away)
    return float(p_draw) >= top_side - gap


def pick_display_score(
    matrix: np.ndarray,
    p_home: float,
    p_draw: float,
    p_away: float,
    *,
    toss_up: bool = False,
    tournament_draw_rate: float = 0.0,
    wc_strength: float = 0.0,
    home_elo: float = 0.0,
    away_elo: float = 0.0,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
) -> Tuple[int, int, str]:
    """Pick scoreline aligned with 1X2 and xG.

  * Close / draw-leaning matches → modal draw score (usually 1-1).
  * Clear favourites → rounded xG line when it matches the winning side.
    """
    gap = float(get_config("goal_model.score_pick.draw_lead_gap", 0.14))
    min_dr = float(get_config("goal_model.score_pick.min_tournament_draw_rate", 0.42))
    min_strength = float(get_config("goal_model.score_pick.min_wc_strength", 0.50))
    min_draw_p = float(get_config("goal_model.score_pick.min_draw_prob", 0.28))
    min_xg_gap = float(get_config("goal_model.score_pick.min_xg_gap_for_winner", 0.50))

    top_val = max(p_home, p_draw, p_away)
    modal_outcome = max(
        (("home", p_home), ("draw", p_draw), ("away", p_away)),
        key=lambda x: x[1],
    )[0]

    pick_draw = False
    xg_favorite: Optional[str] = None
    if mu_home is not None and mu_away is not None:
        mu_h, mu_a = float(mu_home), float(mu_away)
        if abs(mu_h - mu_a) >= min_xg_gap:
            if mu_a > mu_h and p_away >= max(p_home, p_draw) - 0.04:
                xg_favorite = "away"
            elif mu_h > mu_a and p_home >= max(p_draw, p_away) - 0.04:
                xg_favorite = "home"

    if toss_up and p_draw >= max(p_home, p_away) - 0.03:
        pick_draw = True
    elif modal_outcome == "draw":
        pick_draw = True
    elif xg_favorite is not None:
        pick_draw = False
    elif (
        wc_strength >= min_strength
        and tournament_draw_rate >= min_dr
        and p_draw >= min_draw_p
        and p_draw >= top_val - gap
        and modal_outcome == "draw"
    ):
        pick_draw = True
    elif (
        wc_strength >= min_strength
        and min(float(home_elo), float(away_elo))
        >= float(get_config("goal_model.score_pick.min_both_elo", 1840))
        and p_draw >= min_draw_p - 0.02
        and p_draw >= top_val - gap * 1.35
        and modal_outcome == "draw"
    ):
        pick_draw = True

    if not pick_draw and mu_home is not None and mu_away is not None:
        xg_gap = abs(float(mu_home) - float(mu_away))
        tight_xg = float(get_config("goal_model.score_pick.tight_draw_xg_gap", 0.32))
        tight_prob = float(get_config("goal_model.score_pick.tight_draw_prob_gap", 0.05))
        if (
            xg_gap <= tight_xg
            and p_draw >= top_val - tight_prob
            and p_draw >= 0.30
            and (modal_outcome == "draw" or p_draw >= top_val - 0.01)
        ):
            pick_draw = True

    if pick_draw:
        h, a = pick_modal_score_for_outcome(matrix, "draw")
        return h, a, "draw"

    prefer_xg = bool(get_config("goal_model.score_pick.prefer_xg_whole", False))
    if bool(get_config("goal_model.align_score_with_pick", True)):
        if prefer_xg and xg_favorite and not pick_draw:
            outcome = xg_favorite
        else:
            outcome = modal_outcome
        h, a = pick_modal_score_for_outcome(matrix, outcome)
    else:
        h, a = pick_modal_score(matrix)
        if h > a:
            outcome = "home"
        elif h < a:
            outcome = "away"
        else:
            outcome = "draw"

    mu_h = float(mu_home) if mu_home is not None else None
    mu_a = float(mu_away) if mu_away is not None else None
    close = _is_close_match(p_home, p_draw, p_away, mu_h, mu_a, toss_up=toss_up)

    if (
        prefer_xg
        and not close
        and mu_h is not None
        and mu_a is not None
        and bool(get_config("goal_model.xg_display.snap_pick_to_rounded_xg", True))
    ):
        from calibration.xg_utils import rounded_scoreline_for_pick

        max_gap = float(get_config("goal_model.xg_display.snap_max_gap", 0.40))
        rh, ra = rounded_scoreline_for_pick(mu_h, mu_a)

        def _snap_side_ok(mu: float, rounded: int) -> bool:
            if mu < 0.75:
                return rounded == int(mu)
            return abs(rounded - mu) <= max_gap

        if _snap_side_ok(mu_h, rh) and _snap_side_ok(mu_a, ra):
            if outcome == "draw" and rh == ra:
                return rh, ra, "draw"
            if outcome == "home" and rh > ra:
                return rh, ra, "home"
            if outcome == "away" and ra > rh:
                return rh, ra, "away"

    return h, a, outcome
