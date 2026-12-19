"""Single, coherent match predictor: calibrated Elo -> Poisson score model.

This is the one and only prediction path. It maps Elo ratings (plus the WC
calibration fit on finished games) into a Dixon-Coles adjusted Poisson score
matrix and derives 1X2 probabilities, expected goals, the most likely
scorelines, and a confidence rating.
"""

import logging
import math
from typing import Optional

import numpy as np

from domain_types import FeatureVector, PredictionResult
from calibration.wc_goals import load_calibration, predict_scoreline, with_forward_decoupled
from utils import get_config

logger = logging.getLogger(__name__)


def _outcome_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


def _confidence(
    p_home: float,
    p_draw: float,
    p_away: float,
    *,
    toss_up: bool = False,
) -> tuple:
    """Calibrated confidence in the headline 1X2 call.

    The primary quantity is ``top`` = P(most likely outcome), i.e. the model's
    own probability that its headline pick is correct — an honest, calibrated
    number. A small, configurable decisiveness term (how clear the top outcome
    is over the second-best) is added and the result is capped below 100% so we
    never report false certainty.

    The previous formula added 0.5*(top-second) uncapped, which inflated
    confidence well above the actual outcome probability (e.g. ~100% reported
    when the win probability was only ~86%). The decisiveness weight defaults to
    0.15 (down from 0.5) and is tunable via config.

    Returns (pct, label).
    """
    w = float(get_config("confidence.decisiveness_weight", 0.15))
    cap = float(get_config("confidence.max_pct", 99.0))
    low_thr = float(get_config("confidence.low_threshold", 45.0))
    high_thr = float(get_config("confidence.high_threshold", 60.0))

    probs = sorted([p_home, p_draw, p_away], reverse=True)
    top, second = probs[0], probs[1]
    pct = 100.0 * (top + w * (top - second))
    pct = min(cap, pct)
    if toss_up:
        label = "Low"
        pct = min(pct, high_thr - 1.0)
    elif pct < low_thr:
        label = "Low"
    elif pct < high_thr:
        label = "Medium"
    else:
        label = "High"
    return round(pct, 1), label


class MatchPredictor:
    """Calibrated Elo->Poisson predictor (the single prediction path)."""

    def __init__(self):
        self.params = load_calibration()
        n = self.params.get("n_training_games", 0)
        logger.debug(
            "MatchPredictor ready (Elo->Poisson, base_mu=%.3f, elo_coef=%.3f, "
            "%d WC training games)",
            self.params.get("base_mu", 0.0),
            self.params.get("elo_coef", 0.0),
            n,
        )

    def refresh(self) -> None:
        self.params = load_calibration()

    def predict(
        self,
        feature_vector: FeatureVector,
        team_a: Optional[str] = None,
        team_b: Optional[str] = None,
        home_elo: Optional[float] = None,
        away_elo: Optional[float] = None,
        n_home_wc: int = 0,
        n_away_wc: int = 0,
        adjustments=None,
        venue_country: Optional[str] = None,
        home_elo_raw: Optional[float] = None,
        away_elo_raw: Optional[float] = None,
        squad_value_home: Optional[dict] = None,
        squad_value_away: Optional[dict] = None,
        market_probs: Optional[dict] = None,
        market_lines: Optional[dict] = None,
        market_total_lam: Optional[float] = None,
        is_knockout: bool = False,
        match_date=None,
        finished: bool = False,
        use_profiles: Optional[bool] = None,
        referee_card_mult: float = 1.0,
    ) -> PredictionResult:
        h_elo = home_elo if home_elo is not None else 1500.0
        a_elo = away_elo if away_elo is not None else 1500.0

        mu_mult = None
        if adjustments is not None:
            mu_mult = (adjustments.mu_home_mult, adjustments.mu_away_mult)

        params = self.params
        if not use_profiles:
            params = with_forward_decoupled(params)

        # Point-in-time World Cup recency calibration (no-lookahead).
        # Blends tournament draw/total rates with long-run history calibration.
        total_mu_mult = None
        tournament_as_of = None
        if (not bool(use_profiles)) and match_date is not None:
            try:
                from datetime import date as date_cls
                today = date_cls.today()
                if isinstance(match_date, date_cls):
                    tournament_as_of = today if not finished else match_date
                if not finished:
                    from calibration.wc_recent import wc_recent_adjustments
                    from calibration.wc_goals import _blend_forward_draw_bias

                    adj = wc_recent_adjustments(tournament_as_of or match_date)
                    dec = dict((params.get("decoupled") or {}))
                    dec["draw_bias"] = _blend_forward_draw_bias(dec, float(adj.draw_bias))
                    params = {**params, "decoupled": dec}
                    if bool(get_config("goal_model.wc_pace.enabled", True)):
                        from calibration.wc_pace import wc_tournament_pace

                        pace = wc_tournament_pace(tournament_as_of or match_date)
                        if pace.n_games >= int(get_config("goal_model.wc_pace.min_games", 4)):
                            total_mu_mult = float(pace.goals_mult)
                        else:
                            total_mu_mult = float(adj.lam_mult)
                    elif bool(get_config("goal_model.wc_recent.enabled", True)):
                        total_mu_mult = float(adj.lam_mult)
            except Exception:
                pass

        result = predict_scoreline(
            h_elo, a_elo, team_a or "Home", team_b or "Away", params,
            n_home_wc=n_home_wc, n_away_wc=n_away_wc, mu_mult=mu_mult,
            venue_country=venue_country,
            market_total_lam=market_total_lam,
            total_mu_mult=total_mu_mult,
            use_profiles=bool(use_profiles),
            match_date=match_date,
            tournament_as_of=tournament_as_of,
        )

        # Model 1X2 (Elo/effective-rating path).
        p_home_m = result["p_home_win"]
        p_draw_m = result["p_draw"]
        p_away_m = result["p_away_win"]

        lines = market_lines or market_probs
        p_home_v, p_draw_v, p_away_v = p_home_m, p_draw_m, p_away_m

        # Optional probability-level market anchor: p = (1-k)*model + k*market.
        p_home, p_draw, p_away = p_home_m, p_draw_m, p_away_m
        blend_k = 0.0
        if market_probs is not None:
            from calibration.dynamics import entropy_market_blend_k

            blend_k = entropy_market_blend_k(p_home_m, p_draw_m, p_away_m)
            mh = float(market_probs.get("p_home", p_home_m))
            md = float(market_probs.get("p_draw", p_draw_m))
            ma = float(market_probs.get("p_away", p_away_m))
            s = mh + md + ma
            if s > 0:
                mh, md, ma = mh / s, md / s, ma / s
                p_home = (1 - blend_k) * p_home_m + blend_k * mh
                p_draw = (1 - blend_k) * p_draw_m + blend_k * md
                p_away = (1 - blend_k) * p_away_m + blend_k * ma

        pick_ph, pick_pd, pick_pa = p_home_m, p_draw_m, p_away_m
        pick_reason = "model"
        if not bool(get_config("odds.score_pick_uses_model", True)) and blend_k > 0:
            pick_ph, pick_pd, pick_pa = p_home, p_draw, p_away
            pick_reason = "blend"

        pred_h, pred_a = int(result["pred_home_goals"]), int(result["pred_away_goals"])
        matrix = result.get("score_matrix")
        used_profile = bool(result.get("used_profile"))
        score_matrix_out = None
        outcome_key = _outcome_from_score(int(pred_h), int(pred_a))
        if matrix is not None:
            score_matrix_out = np.array(matrix, dtype=float)
        if matrix is not None and not used_profile:
            pred_prob = float(matrix[pred_h, pred_a])
            scores = [
                (int(i), int(j), float(matrix[i, j]))
                for i in range(matrix.shape[0])
                for j in range(matrix.shape[1])
                if matrix[i, j] > 0
            ]
            scores.sort(key=lambda x: -x[2])
            result["most_likely_scores"] = [(pred_h, pred_a, pred_prob)] + [
                s for s in scores if (s[0], s[1]) != (pred_h, pred_a)
            ][:9]

        toss_up = bool(result.get("toss_up"))
        elo_dr = result.get("elo_dr")
        pct, label = _confidence(p_home, p_draw, p_away, toss_up=toss_up)

        breakdown = None
        home_atk_ratio = away_atk_ratio = 1.0
        if adjustments is not None and adjustments.breakdown:
            breakdown = [
                {
                    "name": fb.name,
                    "home_mult": fb.home_mult,
                    "away_mult": fb.away_mult,
                    "detail": fb.detail,
                }
                for fb in adjustments.breakdown
            ]
            for fb in adjustments.breakdown:
                if fb.name == "form":
                    home_atk_ratio = float(fb.home_mult)
                    away_atk_ratio = float(fb.away_mult)

        from models.match_stats import predict_match_stats

        match_stats = predict_match_stats(
            team_a or "Home",
            team_b or "Away",
            result["mu_home"],
            result["mu_away"],
            p_home_m,
            p_draw_m,
            p_away_m,
            is_knockout=is_knockout,
            match_date=match_date,
            finished=finished,
            home_attack_ratio=home_atk_ratio,
            away_attack_ratio=away_atk_ratio,
            referee_card_mult=referee_card_mult,
        )

        return PredictionResult(
            p_home_win=p_home,
            p_draw=p_draw,
            p_away_win=p_away,
            expected_score_home=result["mu_home"],
            expected_score_away=result["mu_away"],
            expected_score_home_base=result.get("mu_home_base"),
            expected_score_away_base=result.get("mu_away_base"),
            mu_home_mult=result.get("mu_home_mult", 1.0),
            mu_away_mult=result.get("mu_away_mult", 1.0),
            factor_breakdown=breakdown,
            most_likely_scores=result["most_likely_scores"],
            data_completeness=feature_vector.data_completeness,
            confidence_label=label,
            confidence_pct=pct,
            model_name="calibrated_poisson",
            home_elo_raw=home_elo_raw,
            away_elo_raw=away_elo_raw,
            home_elo_eff=h_elo,
            away_elo_eff=a_elo,
            squad_value_home=squad_value_home,
            squad_value_away=squad_value_away,
            market_probs=market_probs,
            market_blend_k=blend_k,
            p_home_model=p_home_m,
            p_draw_model=p_draw_m,
            p_away_model=p_away_m,
            p_home_value=p_home_v,
            p_draw_value=p_draw_v,
            p_away_value=p_away_v,
            pick_outcome_key=outcome_key,
            pick_reason=pick_reason,
            pred_score_home=int(pred_h),
            pred_score_away=int(pred_a),
            used_profile=bool(result.get("used_profile")),
            toss_up=toss_up,
            elo_dr=float(elo_dr) if elo_dr is not None else None,
            match_stats=match_stats,
            score_matrix=score_matrix_out,
        )
