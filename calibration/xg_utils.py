"""xG formatting and light calibration helpers."""

from __future__ import annotations

from typing import Tuple

from utils import get_config


def _cfg(key: str, default):
    return get_config(f"goal_model.xg_display.{key}", default)


def round_xg(mu: float) -> float:
    """Round expected goals to one decimal (display + near-integer picks)."""
    decimals = int(_cfg("decimals", 1))
    return round(float(mu), decimals)


def format_xg(mu: float) -> str:
    return f"{round_xg(mu):.{int(_cfg('decimals', 1))}f}"


def _conservative_goal_count(mu: float) -> int:
    """Whole goals for one side — low xG (<0.75) floors to 0 to avoid 0.6→1 inflation."""
    mu = float(mu)
    if mu < 0.75:
        return int(mu)
    return int(round(mu))


def rounded_scoreline(mu_h: float, mu_a: float) -> Tuple[int, int]:
    """Whole-goal line from raw xG (each side rounded independently)."""
    return _conservative_goal_count(mu_h), _conservative_goal_count(mu_a)


def rounded_scoreline_for_pick(mu_h: float, mu_a: float) -> Tuple[int, int]:
    """Score snap target — conservative on sub-1.0 xG so 0.6 does not become 1."""
    return _conservative_goal_count(mu_h), _conservative_goal_count(mu_a)


def xg_score_explain(
    mu_h: float,
    mu_a: float,
    pick_h: int,
    pick_a: int,
    *,
    pick_prob: float = 0.0,
    p_draw: float = 0.0,
) -> str:
    """User-facing note when whole-goal xG and likeliest scoreline differ."""
    rh, ra = rounded_scoreline(mu_h, mu_a)
    whole = f"{rh}-{ra}"
    pick = f"{pick_h}-{pick_a}"
    if whole == pick:
        return ""

    prob_txt = f" ({100 * pick_prob:.0f}%)" if pick_prob > 0 else ""
    if pick_h == pick_a and (rh != ra or p_draw >= 0.30):
        return (
            f"xG averages to ~{mu_h:.1f}–{mu_a:.1f} (whole-goal round: {whole}), "
            f"but {pick} is the likeliest exact score{prob_txt} in a tight match."
        )
    if rh != ra and pick_h == pick_a:
        return (
            f"Likeliest exact score is {pick}{prob_txt}; rounding xG to whole goals gives {whole}."
        )
    return f"Whole-goal xG round: {whole}; likeliest exact score: {pick}{prob_txt}."


def xg_total(mu_h: float, mu_a: float) -> float:
    return round_xg(mu_h) + round_xg(mu_a)
