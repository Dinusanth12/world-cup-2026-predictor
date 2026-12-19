"""Headline-aligned O/U picks for goals, corners, shots, SOT, and cards."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.stats import nbinom, poisson

from models.betting_analysis import BettingPick, ModelPrediction, _make_pick, fair_odds
from utils import get_config


def _cfg(key: str, default):
    return get_config(f"betting.stat_markets.{key}", default)


def _lines_for(stat_key: str) -> List[float]:
    raw = _cfg(f"{stat_key}_lines", None)
    if raw:
        return [float(x) for x in raw]
    defaults = {
        "goals": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
        "team_goals": [0.5, 1.5, 2.5],
        "corners": [4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5],
        "shots": [18.5, 20.5, 22.5, 24.5, 26.5, 28.5],
        "sot": [6.5, 7.5, 8.5, 9.5, 10.5, 11.5],
        "cards": [2.5, 3.5, 4.5, 5.5, 6.5],
        "tackles": [28.5, 32.5, 36.5, 40.5],
        "saves": [4.5, 5.5, 6.5, 7.5, 8.5, 9.5],
    }
    return defaults.get(stat_key, [0.5, 1.5, 2.5])


def poisson_over_prob(expected: float, line: float) -> float:
    lam = max(float(expected), 0.05)
    ln = float(line)
    if ln == int(ln):
        return float(1.0 - poisson.cdf(int(ln), lam))
    return float(1.0 - poisson.cdf(int(np.floor(ln)), lam))


def _corners_dispersion() -> float:
    return float(_cfg("corners_dispersion", 1.45))


def _negbin_over_prob(mu: float, line: float, dispersion: float) -> float:
    mu = max(float(mu), 0.4)
    disp = max(float(dispersion), 1.05)
    if disp <= 1.08:
        return poisson_over_prob(mu, line)
    r = max(mu / (disp - 1.0), 0.25)
    p = r / (r + mu)
    k = int(line) if float(line) == int(line) else int(np.floor(float(line)))
    return float(1.0 - nbinom.cdf(k, r, p))


def _shrink_prob(prob: float, shrink: float) -> float:
    s = max(0.0, min(0.45, float(shrink)))
    return 0.5 + (prob - 0.5) * (1.0 - s)


def best_line_pick(
    expected: float,
    candidates: List[float],
    *,
    stat_key: str = "generic",
    use_negbin: bool = False,
    dispersion: float = 1.0,
) -> Tuple[float, str, float]:
    """Pick the O/U line and direction with the highest model probability."""
    min_edge = float(_cfg(f"{stat_key}_min_edge", _cfg("generic_min_edge", 0.06)))
    min_prob = float(_cfg(f"{stat_key}_min_pick_prob", _cfg("generic_min_pick_prob", 0.54)))
    max_prob = float(_cfg(f"{stat_key}_max_pick_prob", _cfg("generic_max_pick_prob", 0.76)))
    shrink = float(_cfg(f"{stat_key}_prob_shrink", _cfg("generic_prob_shrink", 0.12)))

    over_fn = _negbin_over_prob if use_negbin else poisson_over_prob
    disp = dispersion if use_negbin else 1.0

    best: Optional[Tuple[float, float, float, str, float]] = None
    for line in candidates:
        p_over = over_fn(expected, line, disp) if use_negbin else over_fn(expected, line)
        for direction, raw in (("over", p_over), ("under", 1.0 - p_over)):
            prob = min(_shrink_prob(raw, shrink), max_prob)
            edge = abs(prob - 0.5)
            if edge < min_edge or prob < min_prob:
                continue
            # Max prob first; tie-break by proximity to forecast.
            cand = (prob, -abs(expected - line), line, direction, prob)
            if best is None or cand[:2] > best[:2]:
                best = cand

    if best is not None:
        _, _, line, direction, prob = best
        return line, direction, prob

    # Fallback: best prob on any line even if below thresholds.
    fallback: Optional[Tuple[float, float, float, str, float]] = None
    for line in candidates:
        p_over = over_fn(expected, line, disp) if use_negbin else over_fn(expected, line)
        for direction, raw in (("over", p_over), ("under", 1.0 - p_over)):
            prob = min(_shrink_prob(raw, shrink), max_prob)
            cand = (prob, -abs(expected - line), line, direction, prob)
            if fallback is None or cand[:2] > fallback[:2]:
                fallback = cand
    if fallback is not None:
        _, _, line, direction, prob = fallback
        return line, direction, max(prob, 0.52)

    line = min(candidates, key=lambda ln: abs(expected - ln))
    direction = "over" if expected > line else "under"
    p_over = over_fn(expected, line, disp) if use_negbin else over_fn(expected, line)
    raw = p_over if direction == "over" else 1.0 - p_over
    prob = min(_shrink_prob(raw, shrink), max_prob)
    return line, direction, max(prob, 0.52)


def best_corner_pick(expected: float, candidates: List[float]) -> Tuple[float, str, float]:
    return best_line_pick(
        expected, candidates, stat_key="corners",
        use_negbin=True, dispersion=_corners_dispersion(),
    )


def aligned_stat_line(expected: float, candidates: List[float]) -> Tuple[float, str]:
    line = min(candidates, key=lambda ln: abs(expected - ln))
    direction = "over" if expected > line else "under"
    return line, direction


def _stat_pick(
    *,
    label: str,
    expected: float,
    line: float,
    direction: str,
    note: str,
    prob_override: Optional[float] = None,
) -> Optional[BettingPick]:
    if prob_override is not None:
        prob = float(prob_override)
    else:
        p_over = poisson_over_prob(expected, line)
        prob = p_over if direction == "over" else 1.0 - p_over
    sel = f"Over {line:g}" if direction == "over" else f"Under {line:g}"
    return _make_pick(
        market=label,
        selection=sel,
        model_prob=prob,
        market_prob=prob,
        decimal_odds=0.0,
        alignment_note=note,
    )


def _estimated_saves(match_stats: Any) -> float:
    gk_rate = float(get_config("betting.player_props.gk_save_rate", 0.68))
    sot = float(getattr(match_stats, "total_sot", 0) or 0)
    return max(sot * gk_rate, 0.0)


def _append_stat_pick(
    picks: List[BettingPick],
    *,
    label: str,
    expected: float,
    stat_key: str,
    pred_note: str,
    use_negbin: bool = False,
    dispersion: float = 1.0,
    min_expected: float = 0.05,
) -> None:
    if expected <= min_expected:
        return
    line, direction, prob = best_line_pick(
        expected, _lines_for(stat_key),
        stat_key=stat_key, use_negbin=use_negbin, dispersion=dispersion,
    )
    pick = _stat_pick(
        label=label,
        expected=expected,
        line=line,
        direction=direction,
        note=f"{pred_note}; forecast {expected:.1f}",
        prob_override=prob,
    )
    if pick:
        picks.append(pick)


def build_stat_market_picks(
    match_stats: Any,
    model: ModelPrediction,
) -> List[BettingPick]:
    """O/U picks for goals, corners, shots, SOT, cards (config-gated)."""
    if not bool(_cfg("enabled", True)) or match_stats is None:
        return []

    picks: List[BettingPick] = []
    pred_note = f"aligned to {model.pred_home}-{model.pred_away} forecast"

    if bool(_cfg("team_goals_enabled", True)):
        for side, label in (
            ("home", "Home goals O/U"),
            ("away", "Away goals O/U"),
        ):
            exp = float(getattr(match_stats, f"{side}_goals", 0) or 0)
            _append_stat_pick(
                picks, label=label, expected=exp, stat_key="team_goals",
                pred_note=pred_note, min_expected=0.15,
            )

    if bool(_cfg("corners_enabled", True)):
        _append_stat_pick(
            picks,
            label="Corners O/U",
            expected=float(getattr(match_stats, "total_corners", 0) or 0),
            stat_key="corners",
            pred_note=f"{pred_note}; NB σ={_corners_dispersion():.2f}",
            use_negbin=True,
            dispersion=_corners_dispersion(),
        )

    if bool(_cfg("team_corners_enabled", False)) and model.outcome in ("home", "away"):
        side = "home" if model.outcome == "home" else "away"
        exp = float(getattr(match_stats, f"{side}_corners", 0) or 0)
        if exp > 0:
            line, direction, prob = best_corner_pick(exp, [2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
            team_label = "Home corners O/U" if side == "home" else "Away corners O/U"
            pick = _stat_pick(
                label=team_label,
                expected=exp,
                line=line,
                direction=direction,
                note=f"{pred_note}; {side} side forecast {exp:.1f}",
                prob_override=prob,
            )
            if pick:
                picks.append(pick)

    stat_defs = (
        ("shots_enabled", "shots", "Shots O/U", "total_shots", False, 1.0),
        ("sot_enabled", "sot", "SOT O/U", "total_sot", False, 1.0),
        ("cards_enabled", "cards", "Cards O/U", "total_yellow", True, 1.35),
        ("tackles_enabled", "tackles", "Tackles O/U", "total_tackles", False, 1.0),
    )
    for cfg_key, stat_key, label, attr, negbin, disp in stat_defs:
        if not bool(_cfg(cfg_key, False)):
            continue
        expected = float(getattr(match_stats, attr, 0) or 0)
        if stat_key == "cards":
            expected += float(getattr(match_stats, "total_red", 0) or 0)
        _append_stat_pick(
            picks,
            label=label,
            expected=expected,
            stat_key=stat_key,
            pred_note=pred_note,
            use_negbin=negbin,
            dispersion=disp,
            min_expected=0.2 if stat_key != "cards" else 0.5,
        )

    if bool(_cfg("saves_enabled", False)):
        expected = _estimated_saves(match_stats)
        _append_stat_pick(
            picks, label="Saves O/U", expected=expected, stat_key="saves",
            pred_note=pred_note,
        )

    picks.sort(key=lambda p: -p.model_prob)
    return picks


def stat_rows_for_gui(
    match_stats: Any,
    model: ModelPrediction,
) -> List[dict]:
    """GUI stat prop rows for all enabled markets."""
    rows: List[dict] = []
    if match_stats is None or not bool(_cfg("enabled", True)):
        return rows

    defs = [
        ("team_goals_enabled", "Home goals", "home_goals", "team_goals", "Home goals O/U", False, 1.0),
        ("team_goals_enabled", "Away goals", "away_goals", "team_goals", "Away goals O/U", False, 1.0),
        ("corners_enabled", "Corners", "total_corners", "corners", "Corners O/U", True, _corners_dispersion()),
        ("shots_enabled", "Shots", "total_shots", "shots", "Shots O/U", False, 1.0),
        ("sot_enabled", "SOT", "total_sot", "sot", "SOT O/U", False, 1.0),
        ("cards_enabled", "Cards", "total_yellow", "cards", "Cards O/U", True, 1.35),
    ]

    for cfg_key, stat_label, attr, line_key, market_label, negbin, disp in defs:
        if not bool(_cfg(cfg_key, False)):
            continue
        expected = float(getattr(match_stats, attr, 0) or 0)
        if stat_label == "Cards":
            expected += float(getattr(match_stats, "total_red", 0) or 0)
        if expected <= 0:
            continue
        line, direction, prob = best_line_pick(
            expected, _lines_for(line_key),
            stat_key=line_key, use_negbin=negbin, dispersion=disp,
        )
        pick = f"Over {line:g}" if direction == "over" else f"Under {line:g}"
        rows.append({
            "Stat": stat_label,
            "Forecast": round(expected, 1),
            "Pick": pick,
            "Market": market_label,
            "Model": f"{100 * prob:.0f}%",
            "Fair": f"{fair_odds(prob):.2f}",
        })
    return rows
