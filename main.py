"""Main entry point for FIFA prediction system."""

import logging
from datetime import date
from typing import Optional

from domain_types import MatchContext
from ingestion.results import RecentResultsFetcher
from ingestion.elo import EloRatingFetcher
from ingestion.worldcup import WorldCupFetcher
from features.pipeline import build_feature_vector
from models.predictor import MatchPredictor
from utils import setup_logger, get_config

logger = setup_logger(__name__)

_predictor: Optional[MatchPredictor] = None


def get_predictor() -> MatchPredictor:
    global _predictor
    if _predictor is None:
        _predictor = MatchPredictor()
    return _predictor


def gather_match_context(
    team_a: str,
    team_b: str,
    match_date: Optional[date] = None,
    form_before: Optional[date] = None,
) -> MatchContext:
    logger.debug(f"Gathering data for {team_a} vs {team_b}...")

    wc = WorldCupFetcher()
    home, away, _ = wc.resolve_home_away(team_a, team_b)
    team_a, team_b = home, away

    wc_ctx = wc.fixture_context(team_a, team_b)
    if match_date is None:
        match_date = wc_ctx.get("match_date", date.today())
    if form_before is None:
        form_before = match_date

    from ingestion.history import HistoricalResultsFetcher
    from ingestion.match_calendar import rest_days_for_team
    from ingestion.venues import get_stadium

    hist = HistoricalResultsFetcher()
    rest_h = rest_days_for_team(team_a, match_date, wc, hist)
    rest_a = rest_days_for_team(team_b, match_date, wc, hist)
    stadium = get_stadium(wc_ctx.get("stadium_id"))
    altitude_m = int(stadium["altitude_m"]) if stadium else None

    results_fetcher = RecentResultsFetcher()
    team_a_results = results_fetcher.fetch_cached(
        team_a,
        ttl_hours=get_config("cache.ttl_hours.results", 6),
        before_date=form_before,
    )
    team_b_results = results_fetcher.fetch_cached(
        team_b,
        ttl_hours=get_config("cache.ttl_hours.results", 6),
        before_date=form_before,
    )

    elo_fetcher = EloRatingFetcher()
    team_a_elo_data = elo_fetcher.fetch_cached(
        team_a, ttl_hours=get_config("cache.ttl_hours.elo", 24)
    )
    team_b_elo_data = elo_fetcher.fetch_cached(
        team_b, ttl_hours=get_config("cache.ttl_hours.elo", 24)
    )

    context = MatchContext(
        team_a=team_a,
        team_b=team_b,
        match_date=match_date,
        team_a_elo=team_a_elo_data.get("elo"),
        team_b_elo=team_b_elo_data.get("elo"),
        team_a_recent_matches=team_a_results.get("matches", []),
        team_b_recent_matches=team_b_results.get("matches", []),
        team_a_rest_days=rest_h if rest_h is not None else 4,
        team_b_rest_days=rest_a if rest_a is not None else 4,
        venue_city=wc_ctx.get("venue_city", "Unknown"),
        venue_country=wc_ctx.get("venue_country", "Unknown"),
        altitude_m=altitude_m,
        is_neutral_venue=wc_ctx.get("is_neutral_venue", True),
        is_knockout=wc_ctx.get("is_knockout", False),
    )

    logger.debug(
        f"Match context (worldcup26.ir): {len(context.team_a_recent_matches)} home WC games, "
        f"{len(context.team_b_recent_matches)} away WC games, "
        f"Elo {context.team_a_elo or 'n/a'} vs {context.team_b_elo or 'n/a'}"
    )
    return context


def predict(
    team_a: str,
    team_b: str,
    match_date: Optional[date] = None,
    verbose: bool = False,
    use_profiles: Optional[bool] = None,
) -> dict:
    try:
        if verbose:
            logger.setLevel(logging.DEBUG)

        logger.debug(f"=== Predicting {team_a} vs {team_b} ({match_date}) ===")

        try:
            from runtime_perf import warm_runtime_caches, _WARMED

            if bool(get_config("runtime.warm_caches_at_start", True)) and not _WARMED:
                warm_runtime_caches()
        except Exception:
            pass

        skip_injury = False
        try:
            from runtime_perf import is_fast_predict, fast_cfg
            skip_injury = is_fast_predict() and bool(fast_cfg("skip_injury_refresh", True))
        except Exception:
            pass

        if not skip_injury:
            try:
                try:
                    from ingestion.injury_refresh import ensure_injuries_fresh
                except ImportError:
                    from ingestion.squad_news import ensure_injuries_fresh

                ensure_injuries_fresh([team_a, team_b], force=False)
            except Exception as e:
                logger.debug("Injury refresh skipped: %s", e)
        raw_context = gather_match_context(team_a, team_b, match_date=match_date)
        features = build_feature_vector(raw_context)
        predictor = get_predictor()
        n_home_wc = len(raw_context.team_a_recent_matches or [])
        n_away_wc = len(raw_context.team_b_recent_matches or [])

        wc = WorldCupFetcher()
        wc_ctx = wc.fixture_context(team_a, team_b)
        if use_profiles is None:
            use_profiles = bool(wc_ctx.get("finished"))

        _hist = None
        try:
            from ingestion.history import HistoricalResultsFetcher

            _hist = HistoricalResultsFetcher()
        except Exception:
            pass

        from factors import compute_adjustments
        adjustments = compute_adjustments(
            team_a,
            team_b,
            match_date=raw_context.match_date,
            stadium_id=wc_ctx.get("stadium_id"),
            home_elo=raw_context.team_a_elo,
            away_elo=raw_context.team_b_elo,
            is_knockout=raw_context.is_knockout,
            is_wc_group=not raw_context.is_knockout,
            hist=_hist,
            wc=wc,
        )

        # Effective rating = Elo tilted (capped) by Transfermarkt squad value.
        from ingestion.squad_value import effective_elo
        h_eff, sv_home = effective_elo(team_a, raw_context.team_a_elo, as_of=raw_context.match_date)
        a_eff, sv_away = effective_elo(team_b, raw_context.team_b_elo, as_of=raw_context.match_date)

        # Bayesian Kalman + OU/momentum dynamics on effective Elo.
        if _hist is not None:
            try:
                from calibration.bayesian_elo import bayesian_elo_adjustments

                h_b, a_b, _ = bayesian_elo_adjustments(
                    team_a, team_b, h_eff, a_eff, _hist, raw_context.match_date,
                )
                h_eff += h_b
                a_eff += a_b
            except Exception as e:
                logger.debug("Bayesian Elo skipped: %s", e)

            try:
                from calibration.dynamics import dynamics_elo_adjustments

                h_dyn, a_dyn, _ = dynamics_elo_adjustments(
                    team_a, team_b, h_eff, a_eff, _hist, raw_context.match_date,
                )
                h_eff += h_dyn
                a_eff += a_dyn
            except Exception as e:
                logger.debug("Dynamics Elo adjustment skipped: %s", e)

        # Optional market-odds probability anchor (skipped when odds.enabled=false).
        market_probs = None
        market_total_lam = None
        lines = None
        if bool(get_config("odds.enabled", False)):
            try:
                from ingestion.odds import market_probabilities, market_total_goals, market_lines

                market_probs = market_probabilities(team_a, team_b)
                lines = market_lines(team_a, team_b)
                totals = market_total_goals(team_a, team_b)
                if totals:
                    market_total_lam = float(totals["implied_lambda"])
            except Exception as e:
                logger.debug(f"Odds lookup skipped: {e}")
                lines = None

        prediction = predictor.predict(
            features,
            raw_context.team_a,
            raw_context.team_b,
            home_elo=h_eff,
            away_elo=a_eff,
            n_home_wc=n_home_wc,
            n_away_wc=n_away_wc,
            adjustments=adjustments,
            venue_country=raw_context.venue_country,
            home_elo_raw=raw_context.team_a_elo,
            away_elo_raw=raw_context.team_b_elo,
            squad_value_home=sv_home,
            squad_value_away=sv_away,
            market_probs=market_probs,
            market_lines=lines,
            market_total_lam=market_total_lam,
            is_knockout=raw_context.is_knockout,
            match_date=raw_context.match_date,
            finished=bool(wc_ctx.get("finished")),
            use_profiles=use_profiles,
            referee_card_mult=getattr(adjustments, "referee_card_mult", 1.0),
        )

        try:
            from ingestion.squad_news import get_team_availability

            h_av = get_team_availability(team_a, as_of=raw_context.match_date)
            a_av = get_team_availability(team_b, as_of=raw_context.match_date)
            prediction.unavailable_home = [
                p.get("name", "?") for p in (h_av.get("players_out") or [])
            ] or None
            prediction.unavailable_away = [
                p.get("name", "?") for p in (a_av.get("players_out") or [])
            ] or None
        except Exception:
            pass

        prediction.market_lines = lines
        if prediction.p_home_model is not None:
            try:
                from models.betting_analysis import analyze_betting

                prediction.betting_analysis = analyze_betting(
                    raw_context.team_a,
                    raw_context.team_b,
                    p_home_model=prediction.p_home_model,
                    p_draw_model=prediction.p_draw_model,
                    p_away_model=prediction.p_away_model,
                    market_lines=lines,
                    score_matrix=prediction.score_matrix,
                    pred_score_home=prediction.pred_score_home,
                    pred_score_away=prediction.pred_score_away,
                    match_stats=prediction.match_stats,
                    toss_up=bool(getattr(prediction, "toss_up", False)),
                    elo_dr=getattr(prediction, "elo_dr", None),
                )
            except Exception as e:
                logger.debug("Betting analysis skipped: %s", e)

        try:
            from models.betting_analysis import BettingAnalysis, determine_model_prediction, refresh_analysis_recommended
            from models.player_props import build_player_prop_picks, merge_player_props_into_analysis

            model_pred = None
            if prediction.betting_analysis and prediction.betting_analysis.model_prediction:
                model_pred = prediction.betting_analysis.model_prediction
            elif prediction.p_home_model is not None:
                model_pred = determine_model_prediction(
                    raw_context.team_a,
                    raw_context.team_b,
                    pred_score_home=prediction.pred_score_home,
                    pred_score_away=prediction.pred_score_away,
                    p_home_model=prediction.p_home_model,
                    p_draw_model=prediction.p_draw_model,
                    p_away_model=prediction.p_away_model,
                )
            if model_pred and prediction.match_stats is not None:
                skip_props = True
                try:
                    from runtime_perf import should_include_player_props
                    skip_props = not should_include_player_props()
                except Exception:
                    pass
                if not skip_props:
                    prop_picks = build_player_prop_picks(
                        raw_context.team_a,
                        raw_context.team_b,
                        model=model_pred,
                        match_stats=prediction.match_stats,
                        mu_home=prediction.expected_score_home,
                        mu_away=prediction.expected_score_away,
                        unavailable_home=prediction.unavailable_home,
                        unavailable_away=prediction.unavailable_away,
                        match_date=raw_context.match_date,
                    )
                    if prop_picks:
                        if prediction.betting_analysis is None:
                            prediction.betting_analysis = BettingAnalysis(
                                model_prediction=model_pred,
                                note="Player prop picks from squad data (no match odds).",
                            )
                        merge_player_props_into_analysis(prediction.betting_analysis, prop_picks)
                        refresh_analysis_recommended(
                            prediction.betting_analysis,
                            home=raw_context.team_a,
                            away=raw_context.team_b,
                            toss_up=bool(getattr(prediction, "toss_up", False)),
                            elo_dr=getattr(prediction, "elo_dr", None),
                        )
        except Exception as e:
            logger.debug("Player prop picks skipped: %s", e)

        if prediction.match_stats is not None:
            from models.match_stats import format_stats_log
            logger.info(
                "Match stats forecast %s vs %s: %s",
                team_a, team_b, format_stats_log(team_a, team_b, prediction.match_stats),
            )

        logger.debug(
            "Prediction: %s vs %s -> %d-%d, P=%.0f/%.0f/%.0f%%, conf=%.0f%%",
            team_a, team_b,
            prediction.pred_score_home, prediction.pred_score_away,
            prediction.p_home_win * 100, prediction.p_draw * 100, prediction.p_away_win * 100,
            prediction.confidence_pct,
        )
        return {
            "prediction": prediction,
            "features": features,
            "raw_data": raw_context,
            "status": "success",
        }
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    from cli import main as cli_main
    raise SystemExit(cli_main())
