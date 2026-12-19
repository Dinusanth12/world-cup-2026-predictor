"""Structured match presentation — shared by CLI helpers and GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, List, Optional, Tuple


@dataclass
class OutcomeRow:
    label: str
    model_pct: float
    odds: Optional[float] = None
    book: str = "-"
    market: str = "1X2"


@dataclass
class BetRow:
    """Model pick row — fair odds from model probability (no book required)."""
    bet: str
    bet_type: str
    market: str
    selection: str
    model_pct: float
    fair_odds: float
    odds: float
    book: str
    aligned: bool = True
    alignment_note: str = ""
    edge_pct: float = 0.0
    roi_at_fair: float = 0.0
    win_return_at_fair: float = 0.0
    confidence_tier: str = ""


# Backwards-compatible alias
BestBetRow = BetRow


@dataclass
class ScoreOddsRow:
    score: str
    model_pct: float
    fair_odds: float
    market_odds: Optional[float] = None
    book: str = "-"


@dataclass
class MatchView:
    home: str
    away: str
    group: str = "?"
    match_date: Optional[date] = None
    status: str = "UPCOMING"
    finished: bool = False
    model_rec: str = ""
    pred_score: str = ""
    pred_score_prob: float = 0.0
    xg_whole: str = ""
    pick_outcome: str = ""
    pick_label: str = ""
    outcome_prob: float = 0.0
    modal_label: str = ""
    modal_prob: float = 0.0
    xg_home: float = 0.0
    xg_away: float = 0.0
    xg_total: float = 0.0
    xg_note: str = ""
    outcomes: List[OutcomeRow] = field(default_factory=list)
    totals_rows: List[OutcomeRow] = field(default_factory=list)
    btts_rows: List[OutcomeRow] = field(default_factory=list)
    dc_rows: List[OutcomeRow] = field(default_factory=list)
    score_odds: List[ScoreOddsRow] = field(default_factory=list)
    best_bets: List[BetRow] = field(default_factory=list)
    top_pick: Optional[BetRow] = None
    top_value: Optional[BetRow] = None  # alias for top_pick (legacy)
    bets_note: str = ""
    model_supports: str = ""
    contrarian_bets: List[BetRow] = field(default_factory=list)
    player_prop_bets: List[BetRow] = field(default_factory=list)
    all_picks: List[Any] = field(default_factory=list)
    unavailable_home: List[str] = field(default_factory=list)
    unavailable_away: List[str] = field(default_factory=list)
    injury_note: str = ""
    game_parlays: List[dict] = field(default_factory=list)
    team_stats_rows: List[dict] = field(default_factory=list)
    side_stats_rows: List[dict] = field(default_factory=list)
    stat_market_rows: List[dict] = field(default_factory=list)
    betting_takeaways: List[str] = field(default_factory=list)
    referee_context: Optional[dict] = None
    event_timeline: Optional[dict] = None
    team_intel: List[dict] = field(default_factory=list)
    factor_breakdown: List[dict] = field(default_factory=list)
    inplay: Optional[dict] = None
    actual_score: Optional[str] = None
    live_score_line: Optional[str] = None
    n_books: int = 0


def _price(
    home: str,
    away: str,
    market: str,
    selection: str,
    ml: dict,
    fallback: float,
) -> tuple[float, str]:
    try:
        from ingestion.odds import price_from_lines

        return price_from_lines(ml, market, selection, home=home, away=away, fallback=fallback)
    except Exception:
        return fallback, "-"


def _bet_row(home: str, away: str, pick: Any, ml: dict) -> BetRow:
    from models.betting_analysis import describe_pick, fair_odds, roi_at_fair_odds, win_return_at_fair

    detail = describe_pick(home, away, pick)
    model_pct = pick.model_prob
    fair = fair_odds(model_pct)
    return BetRow(
        bet=detail["bet"],
        bet_type=detail["type"],
        market=pick.market,
        selection=pick.selection,
        model_pct=model_pct,
        fair_odds=fair,
        odds=fair,
        book="model",
        aligned=getattr(pick, "aligned", True),
        alignment_note=getattr(pick, "alignment_note", ""),
        roi_at_fair=roi_at_fair_odds(model_pct),
        win_return_at_fair=win_return_at_fair(model_pct),
        confidence_tier=getattr(pick, "rating", "") or "",
    )


def _top_scores_from_matrix(matrix, n: int = 3) -> List[tuple]:
    flat = []
    for h in range(matrix.shape[0]):
        for a in range(matrix.shape[1]):
            p = float(matrix[h, a])
            if p > 0:
                flat.append((h, a, p))
    flat.sort(key=lambda x: -x[2])
    return flat[:n]


def build_match_view(
    home: str,
    away: str,
    pred: Any,
    wc_ctx: Optional[dict] = None,
    *,
    include_timeline: bool = True,
) -> MatchView:
    wc_ctx = wc_ctx or {}
    from models.headline import build_match_headline

    headline = build_match_headline(home, away, pred)
    ph, pa = headline.pred_home, headline.pred_away
    ml = pred.market_lines or {}
    p_home = pred.p_home_model if pred.p_home_model is not None else pred.p_home_win
    p_draw = pred.p_draw_model if pred.p_draw_model is not None else pred.p_draw
    p_away = pred.p_away_model if pred.p_away_model is not None else pred.p_away_win

    status = "FINAL" if wc_ctx.get("finished") else "UPCOMING"
    if wc_ctx.get("finished") and wc_ctx.get("score_line"):
        status = f"FINAL {wc_ctx['score_line']}"
    elif wc_ctx.get("score") and wc_ctx.get("finished"):
        status = f"FINAL {wc_ctx['score']}"
    try:
        from ingestion.live_scores import is_in_progress, match_status_text

        if is_in_progress(wc_ctx):
            status = match_status_text(wc_ctx, home, away)
    except Exception:
        pass

    outcomes: List[OutcomeRow] = []
    for label, prob, key, sel in (
        (home, p_home or 0, "home", home),
        ("Draw", p_draw or 0, "draw", "Draw"),
        (away, p_away or 0, "away", away),
    ):
        fair = 1.0 / prob if prob > 0 else None
        outcomes.append(
            OutcomeRow(label=label, model_pct=float(prob or 0), odds=fair, book="model")
        )

    totals_rows: List[OutcomeRow] = []
    tline = ml.get("totals_line")
    matrix = getattr(pred, "score_matrix", None)
    if matrix is not None:
        if tline is None:
            from models.betting_analysis import headline_aligned_totals, _prob_over_line

            tline, direction = headline_aligned_totals(ph, pa)
        else:
            from models.betting_analysis import _prob_over_line, headline_aligned_totals

            _, direction = headline_aligned_totals(ph, pa)
        p_over = _prob_over_line(matrix, float(tline))
        p_under = 1.0 - p_over
        for label, prob, sel in (
            (f"Over {tline:g}", p_over, f"Over {tline:g}"),
            (f"Under {tline:g}", p_under, f"Under {tline:g}"),
        ):
            fair = 1.0 / prob if prob > 0 else None
            totals_rows.append(
                OutcomeRow(label=label, model_pct=float(prob), odds=fair, book="model", market="O/U")
            )

    btts_rows: List[OutcomeRow] = []
    if matrix is not None:
        from models.betting_analysis import _prob_btts

        p_yes = _prob_btts(matrix)
        for label, prob, sel in (
            ("BTTS Yes", p_yes, "Yes"),
            ("BTTS No", 1.0 - p_yes, "No"),
        ):
            fair = 1.0 / prob if prob > 0 else None
            btts_rows.append(
                OutcomeRow(label=label, model_pct=float(prob), odds=fair, book="model", market="BTTS")
            )

    dc_rows: List[OutcomeRow] = []
    dc_model = {
        "1X": (p_home or 0) + (p_draw or 0),
        "X2": (p_draw or 0) + (p_away or 0),
        "12": (p_home or 0) + (p_away or 0),
    }
    for sel, prob in dc_model.items():
        fair = 1.0 / prob if prob > 0 else None
        dc_rows.append(
            OutcomeRow(label=sel, model_pct=float(prob), odds=fair, book="model", market="DC")
        )

    score_odds: List[ScoreOddsRow] = []
    if matrix is not None:
        seen: set = set()
        try:
            ep = float(matrix[int(ph), int(pa)])
            if ep > 0:
                fair = 1.0 / ep
                score_odds.append(
                    ScoreOddsRow(
                        score=f"{ph}-{pa}",
                        model_pct=ep,
                        fair_odds=fair,
                        market_odds=fair,
                        book="model",
                    )
                )
                seen.add((int(ph), int(pa)))
        except Exception:
            pass
        for h, a, p in _top_scores_from_matrix(matrix, 5):
            if (h, a) in seen:
                continue
            sel = f"{h}-{a}"
            fair = 1.0 / p if p > 0 else 0.0
            score_odds.append(
                ScoreOddsRow(score=sel, model_pct=p, fair_odds=fair, market_odds=fair, book="model")
            )
            seen.add((h, a))
            if len(score_odds) >= 4:
                break

    best_bets: List[BetRow] = []
    contrarian_bets: List[BetRow] = []
    player_prop_bets: List[BetRow] = []
    top_pick: Optional[BetRow] = None
    bets_note = ""
    model_supports = ""
    analysis = getattr(pred, "betting_analysis", None)

    if analysis is None:
        bets_note = "Model picks unavailable."
        all_picks = []
    else:
        mp = getattr(analysis, "model_prediction", None)
        if mp is not None:
            model_supports = getattr(mp, "supports_text", "") or getattr(mp, "label", "")
        rec = getattr(analysis, "recommended", None) or []
        contra = getattr(analysis, "contrarian", None) or []
        if not rec:
            bets_note = getattr(analysis, "note", "") or "No model picks above confidence threshold."
        else:
            bets_note = getattr(analysis, "note", "") or model_supports
        for p in rec:
            row = _bet_row(home, away, p, ml)
            best_bets.append(row)
            if p.market.startswith("Player "):
                player_prop_bets.append(row)
        for p in contra:
            contrarian_bets.append(_bet_row(home, away, p, ml))
        if not player_prop_bets:
            for p in getattr(analysis, "picks", None) or []:
                if p.market.startswith("Player "):
                    player_prop_bets.append(_bet_row(home, away, p, ml))
        # Every stat O/U market (best-prob line each) — always in match picks.
        stats_early = getattr(pred, "match_stats", None)
        if stats_early is not None and analysis is not None:
            try:
                from models.stat_markets import build_stat_market_picks

                mp_stat = getattr(analysis, "model_prediction", None)
                if mp_stat is None and ph is not None and pa is not None:
                    from models.betting_analysis import determine_model_prediction

                    mp_stat = determine_model_prediction(
                        home, away,
                        pred_score_home=ph, pred_score_away=pa,
                        p_home_model=p_home or 0, p_draw_model=p_draw or 0, p_away_model=p_away or 0,
                    )
                if mp_stat is not None:
                    seen = {(b.market, b.selection) for b in best_bets}
                    for p in build_stat_market_picks(stats_early, mp_stat):
                        key = (p.market, p.selection)
                        if key in seen:
                            continue
                        best_bets.append(_bet_row(home, away, p, ml))
                        seen.add(key)
            except Exception:
                pass
        all_picks = list(getattr(analysis, "picks", None) or rec)
        if best_bets:
            top_pick = max(best_bets, key=lambda b: b.model_pct)

    game_parlays: List[dict] = []
    team_stats_rows: List[dict] = []
    inplay: Optional[dict] = None
    mu_home = getattr(pred, "expected_score_home", None)
    mu_away = getattr(pred, "expected_score_away", None)
    live_hg, live_ag, live_minute = 0, 0, 0
    if analysis is not None:
        from models.betting_analysis import build_same_game_parlays
        from models.sgp_sim import annotate_parlay_sim

        all_picks = list(getattr(analysis, "picks", None) or [])
        picks_map = {(p.market, p.selection): p for p in all_picks}
        try:
            from models.inplay_sim import parse_live_from_wc_ctx

            live_parsed = parse_live_from_wc_ctx(wc_ctx)
            if live_parsed:
                live_hg, live_ag, live_minute = live_parsed
        except Exception:
            pass
        for pl in build_same_game_parlays(
            home, away, all_picks,
            score_matrix=matrix,
            mu_home=mu_home,
            mu_away=mu_away,
            home_goals=live_hg,
            away_goals=live_ag,
            minute=live_minute,
        ):
            row = {
                "n_legs": pl.n_legs,
                "combined_odds": pl.combined_odds,
                "model_prob": pl.model_prob,
                "edge_pct": pl.edge_pct,
                "legs": pl.legs,
                "same_game": True,
            }
            if matrix is not None or (mu_home is not None and mu_away is not None):
                row.update(annotate_parlay_sim(
                    pl, home=home, away=away, score_matrix=matrix, picks_by_key=picks_map,
                    mu_home=mu_home, mu_away=mu_away,
                    home_goals=live_hg, away_goals=live_ag, minute=live_minute,
                ))
            game_parlays.append(row)

    stats = getattr(pred, "match_stats", None)
    home_prof = away_prof = None
    betting_takeaways: List[str] = []
    referee_ctx = None
    match_date = wc_ctx.get("match_date")
    try:
        from ingestion.history import HistoricalResultsFetcher
        from ingestion.team_profiles import betting_takeaways as _takeaways, profile_pair

        hist = HistoricalResultsFetcher()
        profiles = profile_pair(home, away, match_date, hist)
        home_prof = profiles.get("home")
        away_prof = profiles.get("away")
        betting_takeaways = _takeaways(home, away, home_prof, away_prof)
    except Exception:
        pass
    try:
        if match_date is not None:
            from ingestion.referees import referee_context as _ref_ctx
            from datetime import date as date_cls
            if isinstance(match_date, date_cls):
                referee_ctx = _ref_ctx(home, away, match_date)
    except Exception:
        pass

    stat_market_rows: List[dict] = []
    if stats is not None:
        from models.stats_display import build_team_intel, side_by_side_stats, team_stats_rows as _tsr

        team_stats_rows = _tsr(
            home, away, stats,
            p_home=p_home or 0, p_draw=p_draw or 0, p_away=p_away or 0,
            pred_home=ph, pred_away=pa,
        )
        side_stats_rows = side_by_side_stats(
            home, away, stats,
            home_profile=home_prof,
            away_profile=away_prof,
            xg_home=float(mu_home) if mu_home is not None else None,
            xg_away=float(mu_away) if mu_away is not None else None,
        )
        try:
            from models.betting_analysis import determine_model_prediction
            from models.stat_markets import stat_rows_for_gui

            mp = None
            if analysis and getattr(analysis, "model_prediction", None):
                mp = analysis.model_prediction
            elif ph is not None and pa is not None:
                mp = determine_model_prediction(
                    home, away,
                    pred_score_home=ph, pred_score_away=pa,
                    p_home_model=p_home or 0, p_draw_model=p_draw or 0, p_away_model=p_away or 0,
                )
            if mp is not None:
                stat_market_rows = stat_rows_for_gui(stats, mp)
        except Exception:
            stat_market_rows = []
    else:
        from models.stats_display import build_team_intel

    team_intel = build_team_intel(
        home, away, pred, match_date=wc_ctx.get("match_date"),
    )

    inplay = None
    live = None
    try:
        from models.inplay_sim import inplay_outcome_probs, parse_live_from_wc_ctx

        live = parse_live_from_wc_ctx(wc_ctx)
        if live and (matrix is not None or (mu_home is not None and mu_away is not None)):
            hg, ag, minute = live
            inplay = inplay_outcome_probs(
                matrix, home=home, away=away,
                home_goals=hg, away_goals=ag, minute=minute,
                mu_home=mu_home, mu_away=mu_away,
            )
    except Exception:
        pass

    event_timeline = None
    if include_timeline:
        try:
            if stats is not None and (mu_home is not None or matrix is not None):
                from models.timeline_sim import build_event_timeline

                tl_hg, tl_ag, tl_min = live_hg, live_ag, live_minute
                if live:
                    tl_hg, tl_ag, tl_min = live
                card_mult = float((referee_ctx or {}).get("card_mult", 1.0))
                event_timeline = build_event_timeline(
                    home=home,
                    away=away,
                    mu_home=mu_home,
                    mu_away=mu_away,
                    score_matrix=matrix,
                    match_stats=stats,
                    home_goals=tl_hg,
                    away_goals=tl_ag,
                    minute=tl_min,
                    card_multiplier=card_mult,
                    goals_only=(tl_min == 0),
                    target_home=int(ph),
                    target_away=int(pa),
                    pick_outcome=getattr(pred, "pick_outcome_key", None),
                )
        except Exception:
            pass

    actual = None
    live_score_line = wc_ctx.get("score_line")
    if wc_ctx.get("home_goals") is not None:
        if live_score_line:
            actual = live_score_line
        else:
            from ingestion.live_scores import format_score_line

            actual = format_score_line(home, away, wc_ctx["home_goals"], wc_ctx["away_goals"])

    unavailable_home = list(getattr(pred, "unavailable_home", None) or [])
    unavailable_away = list(getattr(pred, "unavailable_away", None) or [])
    injury_note = ""
    factor_breakdown = list(getattr(pred, "factor_breakdown", None) or [])
    for fb in factor_breakdown:
        if fb.get("name") == "injuries":
            injury_note = str(fb.get("detail", ""))
            break

    xg_note = ""
    if headline.pred_score != headline.xg_whole and not wc_ctx.get("finished"):
        xg_note = (
            f"Score pick {headline.pred_score} follows model xG; "
            f"nearest whole-goal xG is {headline.xg_whole}."
        )

    return MatchView(
        home=home,
        away=away,
        group=str(wc_ctx.get("group", "?")),
        match_date=match_date if isinstance(match_date, date) else None,
        status=status,
        finished=bool(wc_ctx.get("finished")),
        model_rec=headline.summary,
        pred_score=headline.pred_score,
        pred_score_prob=headline.exact_prob,
        xg_whole=headline.xg_whole,
        pick_outcome=headline.pick_outcome,
        pick_label=headline.pick_label,
        outcome_prob=headline.outcome_prob,
        modal_label=headline.modal_label,
        modal_prob=headline.modal_prob,
        xg_home=headline.xg_home,
        xg_away=headline.xg_away,
        xg_total=headline.xg_total,
        xg_note=xg_note,
        outcomes=outcomes,
        totals_rows=totals_rows,
        btts_rows=btts_rows,
        dc_rows=dc_rows,
        score_odds=score_odds,
        best_bets=best_bets,
        top_value=top_pick,
        top_pick=top_pick,
        bets_note=bets_note,
        model_supports=model_supports,
        contrarian_bets=contrarian_bets,
        player_prop_bets=player_prop_bets,
        all_picks=all_picks,
        unavailable_home=unavailable_home,
        unavailable_away=unavailable_away,
        injury_note=injury_note,
        game_parlays=game_parlays,
        team_stats_rows=team_stats_rows,
        side_stats_rows=side_stats_rows,
        stat_market_rows=stat_market_rows,
        betting_takeaways=betting_takeaways,
        referee_context=referee_ctx,
        event_timeline=event_timeline,
        team_intel=team_intel,
        factor_breakdown=factor_breakdown,
        inplay=inplay,
        actual_score=actual,
        live_score_line=live_score_line or actual,
        n_books=0,
    )


def build_parlay_views(entries: List[tuple]) -> Tuple[List[dict], List[dict]]:
    """Cross-match parlays and same-game parlay bundles."""
    from models.betting_analysis import build_parlays, build_parlays_per_game

    cross = [
        {
            "n_legs": p.n_legs,
            "combined_odds": p.combined_odds,
            "model_prob": p.model_prob,
            "edge_pct": p.edge_pct,
            "legs": p.legs,
            "same_game": False,
        }
        for p in build_parlays(entries)
    ]
    per_game = build_parlays_per_game(entries)
    return cross, per_game
