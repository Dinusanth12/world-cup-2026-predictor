"""Single headline bundle for score, xG, and 1X2 — one source for GUI/CLI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MatchHeadline:
    """Aligned display fields derived once from ``PredictionResult``."""

    xg_home: float
    xg_away: float
    xg_total: float
    pred_home: int
    pred_away: int
    pred_score: str
    xg_whole: str
    pick_outcome: str  # home | draw | away — from pred score
    pick_label: str  # team name or "Draw"
    outcome_prob: float  # 1X2 bucket prob for pick_outcome
    exact_prob: float  # matrix P(exact pred_score)
    modal_outcome: str
    modal_label: str
    modal_prob: float
    summary: str


def _outcome_from_score(h: int, a: int) -> str:
    if h > a:
        return "home"
    if h < a:
        return "away"
    return "draw"


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def build_match_headline(home: str, away: str, pred: Any) -> MatchHeadline:
    """Build the canonical headline used across GUI, CLI, and betting alignment."""
    from calibration.xg_utils import round_xg, rounded_scoreline_for_pick, xg_total
    from models.stats_display import pick_name_from_score, pick_prob_from_score

    mu_h = float(getattr(pred, "expected_score_home", 0) or 0)
    mu_a = float(getattr(pred, "expected_score_away", 0) or 0)
    ph = int(getattr(pred, "pred_score_home", 0) or 0)
    pa = int(getattr(pred, "pred_score_away", 0) or 0)

    xg_h = round_xg(mu_h)
    xg_a = round_xg(mu_a)
    xg_tot = xg_total(mu_h, mu_a)

    p_home = float(
        pred.p_home_model if pred.p_home_model is not None else pred.p_home_win or 0
    )
    p_draw = float(
        pred.p_draw_model if pred.p_draw_model is not None else pred.p_draw or 0
    )
    p_away = float(
        pred.p_away_model if pred.p_away_model is not None else pred.p_away_win or 0
    )

    rh, ra = rounded_scoreline_for_pick(mu_h, mu_a)
    pred_score = f"{ph}-{pa}"
    xg_whole = f"{rh}-{ra}"

    pick_outcome = _outcome_from_score(ph, pa)
    pick_label = pick_name_from_score(home, away, ph, pa)
    outcome_prob = pick_prob_from_score(ph, pa, p_home, p_draw, p_away)

    exact_prob = 0.0
    matrix = getattr(pred, "score_matrix", None)
    if matrix is not None:
        try:
            exact_prob = float(matrix[int(ph), int(pa)])
        except Exception:
            exact_prob = 0.0

    modal_map = {"home": (home, p_home), "draw": ("Draw", p_draw), "away": (away, p_away)}
    modal_outcome = max(modal_map, key=lambda k: modal_map[k][1])
    modal_label, modal_prob = modal_map[modal_outcome]

    summary = (
        f"Draw {pred_score} ({_pct(outcome_prob)}) · xG {xg_h:.1f}–{xg_a:.1f}"
        if pick_label == "Draw"
        else f"{pick_label} {pred_score} ({_pct(outcome_prob)}) · xG {xg_h:.1f}–{xg_a:.1f}"
    )

    return MatchHeadline(
        xg_home=xg_h,
        xg_away=xg_a,
        xg_total=xg_tot,
        pred_home=ph,
        pred_away=pa,
        pred_score=pred_score,
        xg_whole=xg_whole,
        pick_outcome=pick_outcome,
        pick_label=pick_label,
        outcome_prob=outcome_prob,
        exact_prob=exact_prob,
        modal_outcome=modal_outcome,
        modal_label=modal_label,
        modal_prob=modal_prob,
        summary=summary,
    )
