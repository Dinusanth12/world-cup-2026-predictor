"""Secondary match-stat forecasts: goals, shots, corners, cards.

No free historical feed covers international corners/shots/cards at scale, so
these are **model estimates** anchored on typical senior-international rates
and scaled by each side's expected goals, attacking form, and match
competitiveness (draw pressure / knockout intensity).

Optional API-Football team profiles (when ``API_FOOTBALL_KEY`` is set) blend in
recent national-team fixture averages.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

from utils import get_config

logger = logging.getLogger(__name__)


@dataclass
class MatchStatsEstimate:
    """Per-team expected counts for secondary match statistics."""

    home_goals: float
    away_goals: float
    home_shots: float
    away_shots: float
    home_sot: float
    away_sot: float
    home_corners: float
    away_corners: float
    home_tackles: float
    away_tackles: float
    home_yellow: float
    away_yellow: float
    home_red: float
    away_red: float
    source: str = "model"
    kind: str = "forecast"  # forecast | actual

    @property
    def total_goals(self) -> float:
        return self.home_goals + self.away_goals

    @property
    def total_shots(self) -> float:
        return self.home_shots + self.away_shots

    @property
    def total_sot(self) -> float:
        return self.home_sot + self.away_sot

    @property
    def total_tackles(self) -> float:
        return self.home_tackles + self.away_tackles

    @property
    def total_corners(self) -> float:
        return self.home_corners + self.away_corners

    @property
    def total_yellow(self) -> float:
        return self.home_yellow + self.away_yellow

    @property
    def total_red(self) -> float:
        return self.home_red + self.away_red

    def to_dict(self) -> dict:
        return {
            "home": {
                "goals": round(self.home_goals, 2),
                "shots": round(self.home_shots, 1),
                "sot": round(self.home_sot, 1),
                "corners": round(self.home_corners, 1),
                "tackles": round(self.home_tackles, 1),
                "yellow_cards": round(self.home_yellow, 2),
                "red_cards": round(self.home_red, 2),
            },
            "away": {
                "goals": round(self.away_goals, 2),
                "shots": round(self.away_shots, 1),
                "sot": round(self.away_sot, 1),
                "corners": round(self.away_corners, 1),
                "tackles": round(self.away_tackles, 1),
                "yellow_cards": round(self.away_yellow, 2),
                "red_cards": round(self.away_red, 2),
            },
            "total": {
                "goals": round(self.total_goals, 2),
                "shots": round(self.total_shots, 1),
                "sot": round(self.total_sot, 1),
                "corners": round(self.total_corners, 1),
                "tackles": round(self.total_tackles, 1),
                "yellow_cards": round(self.total_yellow, 2),
                "red_cards": round(self.total_red, 2),
            },
            "source": self.source,
            "kind": self.kind,
        }


def _cfg(key: str, default):
    return get_config(f"match_stats.{key}", default)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _model_stats(
    mu_h: float,
    mu_a: float,
    p_home: float,
    p_draw: float,
    p_away: float,
    *,
    is_knockout: bool = False,
    home_attack_ratio: float = 1.0,
    away_attack_ratio: float = 1.0,
) -> MatchStatsEstimate:
    lam = max(mu_h + mu_a, 0.5)
    share_h = mu_h / lam

    base_shots = float(_cfg("base_shots_per_team", 9.0))
    shots_intercept = float(_cfg("shots_intercept", 3.5))
    shots_per_xg = float(_cfg("shots_per_xg", 5.0))
    base_corners = float(_cfg("base_corners_per_team", 4.6))
    corners_shot_weight = float(_cfg("corners_shot_weight", 0.28))
    corners_chase_weight = float(_cfg("corners_chase_weight", 0.14))
    base_tackles = float(_cfg("base_tackles_per_team", 16.0))
    sot_rate = float(_cfg("sot_per_shot", 0.34))
    base_yellow = float(_cfg("base_yellow_per_team", 1.55))
    base_red = float(_cfg("base_red_per_team", 0.11))

    pace = 1.0 + float(_cfg("pace_per_goal_above", 0.04)) * max(0.0, lam - 2.6)

    def _shots(mu: float) -> float:
        # International norm: ~7-10 shots at low xG, ~12-14 at high xG (not club levels).
        raw = shots_intercept + shots_per_xg * max(float(mu), 0.2)
        return raw * pace

    shots_h = _shots(mu_h)
    shots_a = _shots(mu_a)
    sot_h = shots_h * sot_rate * (0.92 + 0.16 * share_h)
    sot_a = shots_a * sot_rate * (0.92 + 0.16 * (1.0 - share_h))

    press_on_h = mu_a / lam
    press_on_a = mu_h / lam

    def _tackles(opp_shots: float, defending: float) -> float:
        return base_tackles * (0.85 + 0.15 * (opp_shots / base_shots)) * (0.9 + 0.2 * defending)

    tackles_h = _tackles(shots_a, press_on_h)
    tackles_a = _tackles(shots_h, press_on_a)

    def _corners(shots: float, share_adj: float, mu: float, opp_mu: float) -> float:
        vol = 0.72 + corners_shot_weight * (shots / base_shots)
        lam = max(mu + opp_mu, 0.5)
        chase = 1.0 + corners_chase_weight * max(0.0, (opp_mu - mu) / lam)
        return base_corners * vol * share_adj * chase

    corners_h = _corners(shots_h, 1.0 + 0.10 * (share_h - 0.5), mu_h, mu_a)
    corners_a = _corners(shots_a, 1.0 - 0.10 * (share_h - 0.5), mu_a, mu_h)

    closeness = p_draw + 2.0 * min(p_home, p_away)
    card_mult = 1.0 + float(_cfg("card_closeness_weight", 0.14)) * closeness
    if is_knockout:
        card_mult *= float(_cfg("knockout_card_mult", 1.10))

    # More cards when defending a stronger attack (not identical per side).
    card_asym = float(_cfg("card_attack_pressure_weight", 0.24))
    yellow_h = base_yellow * card_mult * (0.88 + card_asym * press_on_h)
    yellow_a = base_yellow * card_mult * (0.88 + card_asym * press_on_a)
    red_mult = card_mult * (1.15 if is_knockout else 1.0)
    red_asym = float(_cfg("card_red_pressure_weight", 0.30))
    red_h = base_red * red_mult * (0.85 + red_asym * press_on_h)
    red_a = base_red * red_mult * (0.85 + red_asym * press_on_a)

    return MatchStatsEstimate(
        home_goals=mu_h,
        away_goals=mu_a,
        home_shots=_clip(shots_h, 3.0, 18.0),
        away_shots=_clip(shots_a, 3.0, 18.0),
        home_sot=_clip(sot_h, 0.0, 10.0),
        away_sot=_clip(sot_a, 0.0, 10.0),
        home_corners=_clip(corners_h, 1.0, 12.0),
        away_corners=_clip(corners_a, 1.0, 12.0),
        home_tackles=_clip(tackles_h, 4.0, 28.0),
        away_tackles=_clip(tackles_a, 4.0, 28.0),
        home_yellow=_clip(yellow_h, 0.3, 5.0),
        away_yellow=_clip(yellow_a, 0.3, 5.0),
        home_red=_clip(red_h, 0.0, 1.2),
        away_red=_clip(red_a, 0.0, 1.2),
        source="model",
    )


def _blend_profile(
    model: MatchStatsEstimate,
    profile: dict,
    weight: float,
) -> MatchStatsEstimate:
    w = _clip(weight, 0.0, 1.0)
    if w <= 0:
        return model

    def b(side: str, key: str, fallback: float) -> float:
        return float(profile.get(side, {}).get(key, fallback))

    def corners_side(side: str, opp: str, fallback: float) -> float:
        prof = profile.get(side) or {}
        opp_prof = profile.get(opp) or {}
        cf = prof.get("corners_for") or prof.get("corners")
        ca = opp_prof.get("corners_against") or opp_prof.get("corners")
        if cf and ca:
            return (1 - w) * fallback + w * (0.62 * float(cf) + 0.38 * float(ca))
        if cf:
            return (1 - w) * fallback + w * float(cf)
        legacy = prof.get("corners")
        if legacy:
            return (1 - w) * fallback + w * float(legacy)
        return fallback

    return MatchStatsEstimate(
        home_goals=model.home_goals,
        away_goals=model.away_goals,
        home_shots=(1 - w) * model.home_shots + w * b("home", "shots", model.home_shots),
        away_shots=(1 - w) * model.away_shots + w * b("away", "shots", model.away_shots),
        home_sot=(1 - w) * model.home_sot + w * b("home", "sot", model.home_sot),
        away_sot=(1 - w) * model.away_sot + w * b("away", "sot", model.away_sot),
        home_corners=corners_side("home", "away", model.home_corners),
        away_corners=corners_side("away", "home", model.away_corners),
        home_tackles=(1 - w) * model.home_tackles + w * b("home", "tackles", model.home_tackles),
        away_tackles=(1 - w) * model.away_tackles + w * b("away", "tackles", model.away_tackles),
        home_yellow=(1 - w) * model.home_yellow + w * b("home", "yellow", model.home_yellow),
        away_yellow=(1 - w) * model.away_yellow + w * b("away", "yellow", model.away_yellow),
        home_red=(1 - w) * model.home_red + w * b("home", "red", model.home_red),
        away_red=(1 - w) * model.away_red + w * b("away", "red", model.away_red),
        source=model.source,
        kind=model.kind,
    )


def _anchor_goals(est: MatchStatsEstimate, mu_h: float, mu_a: float) -> MatchStatsEstimate:
    """Keep xG in stats table aligned with the headline model mus."""
    return MatchStatsEstimate(
        home_goals=float(mu_h),
        away_goals=float(mu_a),
        home_shots=est.home_shots,
        away_shots=est.away_shots,
        home_sot=est.home_sot,
        away_sot=est.away_sot,
        home_corners=est.home_corners,
        away_corners=est.away_corners,
        home_tackles=est.home_tackles,
        away_tackles=est.away_tackles,
        home_yellow=est.home_yellow,
        away_yellow=est.away_yellow,
        home_red=est.home_red,
        away_red=est.away_red,
        source=est.source,
        kind=est.kind,
    )


def predict_match_stats(
    home: str,
    away: str,
    mu_h: float,
    mu_a: float,
    p_home: float,
    p_draw: float,
    p_away: float,
    *,
    is_knockout: bool = False,
    home_attack_ratio: float = 1.0,
    away_attack_ratio: float = 1.0,
    match_date=None,
    finished: bool = False,
    referee_card_mult: float = 1.0,
) -> MatchStatsEstimate:
    """Forecast or fetch actual goals, shots, corners, and cards."""
    if not bool(_cfg("enabled", True)):
        return MatchStatsEstimate(
            home_goals=mu_h, away_goals=mu_a,
            home_shots=0, away_shots=0,
            home_sot=0, away_sot=0,
            home_corners=0, away_corners=0,
            home_tackles=0, away_tackles=0,
            home_yellow=0, away_yellow=0,
            home_red=0, away_red=0,
            source="disabled",
        )

    if finished and match_date is not None and bool(get_config("match_stats.espn.enabled", True)):
        try:
            from ingestion.espn_stats import fetch_actual_stats
            from ingestion.referees import lookup_referee, update_profile_from_match

            actual = fetch_actual_stats(home, away, match_date)
            if actual is not None:
                ref = lookup_referee(home, away, match_date)
                if ref:
                    fouls_total = None
                    try:
                        from ingestion.espn_stats import _team_for_against_on_date
                        for team in (home, away):
                            row = _team_for_against_on_date(team, match_date)
                            if row:
                                fouls_total = (fouls_total or 0.0) + float(row[0].get("fouls", 0.0))
                    except Exception:
                        pass
                    update_profile_from_match(
                        ref,
                        actual.total_yellow,
                        actual.total_red,
                        fouls_total=fouls_total,
                    )
                return _anchor_goals(actual, mu_h, mu_a)
        except Exception as e:
            logger.debug("ESPN actual stats skipped: %s", e)

    model = _model_stats(
        mu_h, mu_a, p_home, p_draw, p_away,
        is_knockout=is_knockout,
        home_attack_ratio=home_attack_ratio,
        away_attack_ratio=away_attack_ratio,
    )

    if abs(referee_card_mult - 1.0) > 1e-4:
        rc = referee_card_mult
        model = MatchStatsEstimate(
            home_goals=model.home_goals,
            away_goals=model.away_goals,
            home_shots=model.home_shots,
            away_shots=model.away_shots,
            home_sot=model.home_sot,
            away_sot=model.away_sot,
            home_corners=model.home_corners,
            away_corners=model.away_corners,
            home_tackles=model.home_tackles,
            away_tackles=model.away_tackles,
            home_yellow=_clip(model.home_yellow * rc, 0.3, 6.0),
            away_yellow=_clip(model.away_yellow * rc, 0.3, 6.0),
            home_red=_clip(model.home_red * rc, 0.0, 1.5),
            away_red=_clip(model.away_red * rc, 0.0, 1.5),
            source=model.source,
            kind=model.kind,
        )

    espn_w = float(_cfg("espn_blend_weight", 0.55))
    skip_espn = False
    skip_api = False
    try:
        from runtime_perf import is_fast_predict, fast_cfg
        if is_fast_predict():
            skip_espn = bool(fast_cfg("skip_match_stats_espn", False))
            skip_api = bool(fast_cfg("skip_match_stats_api", True))
    except Exception:
        pass
    if espn_w > 0 and match_date is not None and not skip_espn:
        try:
            from ingestion.espn_stats import team_profile_pair
            from ingestion.history import HistoricalResultsFetcher

            hist = HistoricalResultsFetcher()
            profile = team_profile_pair(home, away, match_date, hist)
            if profile:
                blended = _blend_profile(model, profile, espn_w)
                blended.source = "model+espn"
                blended.kind = "forecast"
                return _anchor_goals(blended, mu_h, mu_a)
        except Exception as e:
            logger.debug("ESPN profile blend skipped: %s", e)

    blend_w = float(_cfg("api_blend_weight", 0.45))
    if blend_w > 0 and not skip_api:
        try:
            from ingestion.match_stats import team_profile_pair

            profile = team_profile_pair(home, away, before_date=match_date)
            if profile:
                blended = _blend_profile(model, profile, blend_w)
                blended.source = "model+api"
                return _anchor_goals(blended, mu_h, mu_a)
        except Exception as e:
            logger.debug("Match-stats API profile skipped: %s", e)

    if not finished and match_date is not None and bool(get_config("goal_model.wc_pace.enabled", True)):
        try:
            from datetime import date as date_cls
            from calibration.wc_pace import apply_pace_to_stats, wc_tournament_pace

            as_of = date_cls.today()
            pace = wc_tournament_pace(as_of)
            if pace.n_games >= int(get_config("goal_model.wc_pace.min_games", 4)):
                model = apply_pace_to_stats(model, pace)
                model.source = f"{model.source}+wc_pace"
        except Exception as e:
            logger.debug("WC pace stats blend skipped: %s", e)

    if not finished and match_date is not None and bool(get_config("match_stats.wc_cal.enabled", True)):
        try:
            from datetime import date as date_cls
            from calibration.wc_stat_cal import apply_stat_calibration, wc_stat_calibration

            as_of = date_cls.today()
            cal = wc_stat_calibration(as_of)
            if cal.n_games >= int(get_config("match_stats.wc_cal.min_games", 4)):
                model = apply_stat_calibration(model, cal)
        except Exception as e:
            logger.debug("WC stat calibration skipped: %s", e)

    return _anchor_goals(model, mu_h, mu_a)


def format_stats_log(home: str, away: str, stats: MatchStatsEstimate) -> str:
    from models.stats_display import format_stats_log as _fmt
    return _fmt(home, away, stats)
