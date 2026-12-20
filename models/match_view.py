"""Structured match presentation — shared by CLI helpers and GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, List, Optional


@dataclass
class OutcomeRow:
    label: str
    model_pct: float


@dataclass
class ScoreRow:
    score: str
    model_pct: float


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
    goals_rows: List[OutcomeRow] = field(default_factory=list)
    likely_scores: List[ScoreRow] = field(default_factory=list)
    unavailable_home: List[str] = field(default_factory=list)
    unavailable_away: List[str] = field(default_factory=list)
    injury_note: str = ""
    team_stats_rows: List[dict] = field(default_factory=list)
    side_stats_rows: List[dict] = field(default_factory=list)
    profile_notes: List[str] = field(default_factory=list)
    referee_context: Optional[dict] = None
    event_timeline: Optional[dict] = None
    team_intel: List[dict] = field(default_factory=list)
    factor_breakdown: List[dict] = field(default_factory=list)
    inplay: Optional[dict] = None
    actual_score: Optional[str] = None
    live_score_line: Optional[str] = None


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

    outcomes = [
        OutcomeRow(label=home, model_pct=float(p_home or 0)),
        OutcomeRow(label="Draw", model_pct=float(p_draw or 0)),
        OutcomeRow(label=away, model_pct=float(p_away or 0)),
    ]

    matrix = getattr(pred, "score_matrix", None)
    goals_rows: List[OutcomeRow] = []
    likely_scores: List[ScoreRow] = []
    if matrix is not None:
        from models.score_probs import goals_profile, top_scores

        goals_rows = [OutcomeRow(label=lbl, model_pct=p) for lbl, p in goals_profile(matrix, home, away)]
        seen: set = set()
        try:
            ep = float(matrix[int(ph), int(pa)])
            if ep > 0:
                likely_scores.append(ScoreRow(score=f"{ph}-{pa}", model_pct=ep))
                seen.add((int(ph), int(pa)))
        except Exception:
            pass
        for h, a, p in top_scores(matrix, 6):
            if (h, a) in seen:
                continue
            likely_scores.append(ScoreRow(score=f"{h}-{a}", model_pct=p))
            seen.add((h, a))
            if len(likely_scores) >= 5:
                break
        likely_scores.sort(key=lambda r: -r.model_pct)

    team_stats_rows: List[dict] = []
    side_stats_rows: List[dict] = []
    mu_home = getattr(pred, "expected_score_home", None)
    mu_away = getattr(pred, "expected_score_away", None)
    live_hg, live_ag, live_minute = 0, 0, 0
    try:
        from models.inplay_sim import parse_live_from_wc_ctx

        live_parsed = parse_live_from_wc_ctx(wc_ctx)
        if live_parsed:
            live_hg, live_ag, live_minute = live_parsed
    except Exception:
        pass

    stats = getattr(pred, "match_stats", None)
    home_prof = away_prof = None
    profile_notes: List[str] = []
    referee_ctx = None
    match_date = wc_ctx.get("match_date")
    try:
        from ingestion.history import HistoricalResultsFetcher
        from ingestion.team_profiles import profile_notes as _takeaways, profile_pair

        hist = HistoricalResultsFetcher()
        profiles = profile_pair(home, away, match_date, hist)
        home_prof = profiles.get("home")
        away_prof = profiles.get("away")
        profile_notes = _takeaways(home, away, home_prof, away_prof)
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
        goals_rows=goals_rows,
        likely_scores=likely_scores,
        unavailable_home=unavailable_home,
        unavailable_away=unavailable_away,
        injury_note=injury_note,
        team_stats_rows=team_stats_rows,
        side_stats_rows=side_stats_rows,
        profile_notes=profile_notes,
        referee_context=referee_ctx,
        event_timeline=event_timeline,
        team_intel=team_intel,
        factor_breakdown=factor_breakdown,
        inplay=inplay,
        actual_score=actual,
        live_score_line=live_score_line or actual,
    )
