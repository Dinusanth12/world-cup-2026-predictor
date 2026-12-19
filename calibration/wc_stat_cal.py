"""Calibrate secondary stats (corners, cards) vs finished WC ESPN actuals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import List, Optional

from utils import get_config


def _cfg(key: str, default):
    return get_config(f"match_stats.wc_cal.{key}", default)


@dataclass(frozen=True)
class WcStatCalibration:
    corners_mult: float = 1.0
    cards_mult: float = 1.0
    shots_mult: float = 1.0
    n_games: int = 0
    mae_corners: float = 0.0
    mae_cards: float = 0.0


def _trimmed_mean(values: List[float], trim: int = 1) -> float:
    if not values:
        return 0.0
    if len(values) <= trim * 2 + 1:
        return sum(values) / len(values)
    s = sorted(values)
    core = s[trim:-trim] if trim > 0 else s
    return sum(core) / len(core)


@lru_cache(maxsize=32)
def wc_stat_calibration(before_date: date) -> WcStatCalibration:
    """Observed / model ratio for corners and cards from finished WC games."""
    if not bool(_cfg("enabled", True)):
        return WcStatCalibration()

    from ingestion.worldcup import WorldCupFetcher
    from models.match_stats import _model_stats
    from calibration.wc_goals import load_calibration, predict_scoreline, _elo_pair

    min_games = int(_cfg("min_games", 4))
    wc = WorldCupFetcher()
    params = load_calibration()

    corner_ratios: List[float] = []
    card_ratios: List[float] = []
    corner_err: List[float] = []
    card_err: List[float] = []

    for g in wc.all_fixtures(finished_only=True) or []:
        home = g.get("home_team_name_en", "")
        away = g.get("away_team_name_en", "")
        ctx = wc.fixture_context(home, away)
        md = ctx.get("match_date")
        if not isinstance(md, date) or md >= before_date:
            continue
        try:
            from ingestion.espn_stats import fetch_actual_stats

            actual = fetch_actual_stats(home, away, md)
            if actual is None:
                continue
        except Exception:
            continue

        try:
            h_elo, a_elo = _elo_pair(home, away)
            result = predict_scoreline(
                h_elo, a_elo, home, away, params, use_profiles=True, match_date=md,
            )
            # Base model stats only — never call predict_match_stats here (recursive wc_cal).
            forecast = _model_stats(
                result["mu_home"],
                result["mu_away"],
                result["p_home_win"],
                result["p_draw"],
                result["p_away_win"],
                is_knockout=bool(ctx.get("is_knockout")),
            )
        except Exception:
            continue

        act_c = float(actual.total_corners)
        act_y = float(actual.total_yellow)
        fc_c = max(float(forecast.total_corners), 0.5)
        fc_y = max(float(forecast.total_yellow), 0.3)
        if act_c > 0:
            corner_ratios.append(act_c / fc_c)
            corner_err.append(abs(act_c - fc_c))
        if act_y > 0:
            card_ratios.append(act_y / fc_y)
            card_err.append(abs(act_y - fc_y))

    n = len(corner_ratios)
    if n < min_games:
        return WcStatCalibration(n_games=n)

    c_mult = _trimmed_mean(corner_ratios, trim=1)
    y_mult = _trimmed_mean(card_ratios, trim=1)
    c_lo, c_hi = float(_cfg("corners_mult_min", 0.88)), float(_cfg("corners_mult_max", 1.18))
    y_lo, y_hi = float(_cfg("cards_mult_min", 0.72)), float(_cfg("cards_mult_max", 1.05))
    return WcStatCalibration(
        corners_mult=max(c_lo, min(c_hi, c_mult)),
        cards_mult=max(y_lo, min(y_hi, y_mult)),
        n_games=n,
        mae_corners=sum(corner_err) / len(corner_err) if corner_err else 0.0,
        mae_cards=sum(card_err) / len(card_err) if card_err else 0.0,
    )


def apply_stat_calibration(est, cal: WcStatCalibration):
    """Scale corners/cards toward observed WC rates."""
    from models.match_stats import MatchStatsEstimate

    if cal.n_games <= 0:
        return est
    return MatchStatsEstimate(
        home_goals=est.home_goals,
        away_goals=est.away_goals,
        home_shots=est.home_shots,
        away_shots=est.away_shots,
        home_sot=est.home_sot,
        away_sot=est.away_sot,
        home_corners=est.home_corners * cal.corners_mult,
        away_corners=est.away_corners * cal.corners_mult,
        home_tackles=est.home_tackles,
        away_tackles=est.away_tackles,
        home_yellow=est.home_yellow * cal.cards_mult,
        away_yellow=est.away_yellow * cal.cards_mult,
        home_red=est.home_red * cal.cards_mult,
        away_red=est.away_red * cal.cards_mult,
        source=f"{est.source}+wc_cal",
        kind=est.kind,
    )
