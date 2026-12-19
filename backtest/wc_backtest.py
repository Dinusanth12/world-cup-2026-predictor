"""Quant-grade backtest for WC 2026 predictions."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from datetime import date, datetime

from backtest.calibration import Calibration
from calibration.wc_goals import (
    _elo_pair,
    _fit_params_from_games,
    default_elo_params,
    load_calibration,
    predict_scoreline,
)
from factors import compute_adjustments
from ingestion.worldcup import WorldCupFetcher

_BT_HIST = None
_BT_WC = None
_BT_ELO_CACHE: Dict[Tuple[str, Optional[date]], Tuple[float, float]] = {}


def _warm_backtest_cache() -> None:
    """Load shared fetchers once — backtest was re-creating these per match."""
    global _BT_HIST, _BT_WC
    if _BT_HIST is None:
        from ingestion.history import HistoricalResultsFetcher

        _BT_HIST = HistoricalResultsFetcher()
        _BT_HIST._load_rows()
    if _BT_WC is None:
        _BT_WC = WorldCupFetcher()


def _shared_hist():
    _warm_backtest_cache()
    return _BT_HIST


def _shared_wc():
    _warm_backtest_cache()
    return _BT_WC


def _effective_elo_pair(
    home: str,
    away: str,
    h_raw: float,
    a_raw: float,
    match_date: Optional[date],
) -> Tuple[float, float]:
    from utils import get_config

    if bool(get_config("backtest.skip_squad_blend", True)) and bool(
        get_config("backtest.skip_elo_dynamics", True)
    ):
        return h_raw, a_raw

    if bool(get_config("backtest.skip_squad_blend", True)):
        hist = _shared_hist()
        try:
            from calibration.bayesian_elo import bayesian_elo_adjustments
            from calibration.dynamics import dynamics_elo_adjustments

            h_elo, a_elo = h_raw, a_raw
            h_b, a_b, _ = bayesian_elo_adjustments(home, away, h_elo, a_elo, hist, match_date)
            h_elo += h_b
            a_elo += a_b
            h_dyn, a_dyn, _ = dynamics_elo_adjustments(home, away, h_elo, a_elo, hist, match_date)
            return h_elo + h_dyn, a_elo + a_dyn
        except Exception:
            return h_raw, a_raw

    key_h = (home, match_date)
    key_a = (away, match_date)
    if key_h in _BT_ELO_CACHE and key_a in _BT_ELO_CACHE:
        return _BT_ELO_CACHE[key_h][0], _BT_ELO_CACHE[key_a][0]
    try:
        from ingestion.squad_value import effective_elo
        from calibration.bayesian_elo import bayesian_elo_adjustments
        from calibration.dynamics import dynamics_elo_adjustments

        hist = _shared_hist()
        h_elo, _ = effective_elo(home, h_raw, as_of=match_date)
        a_elo, _ = effective_elo(away, a_raw, as_of=match_date)
        h_b, a_b, _ = bayesian_elo_adjustments(home, away, h_elo, a_elo, hist, match_date)
        h_elo += h_b
        a_elo += a_b
        h_dyn, a_dyn, _ = dynamics_elo_adjustments(home, away, h_elo, a_elo, hist, match_date)
        h_elo += h_dyn
        a_elo += a_dyn
    except Exception:
        h_elo, a_elo = h_raw, a_raw
    _BT_ELO_CACHE[key_h] = (h_elo, h_raw)
    _BT_ELO_CACHE[key_a] = (a_elo, a_raw)
    return h_elo, a_elo


def _hit_mark(ok: bool) -> str:
    """Unicode check/cross with ASCII fallback on narrow Windows consoles."""
    good, bad = "\u2713", "\u2717"
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        good.encode(enc)
        bad.encode(enc)
    except (UnicodeEncodeError, LookupError):
        return "Y" if ok else "N"
    return good if ok else bad


def _outcome_label(hg: int, ag: int) -> str:
    if hg > ag:
        return "home_win"
    if hg < ag:
        return "away_win"
    return "draw"


def _pred_outcome(p_home: float, p_draw: float, p_away: float) -> str:
    probs = {"home_win": p_home, "draw": p_draw, "away_win": p_away}
    return max(probs, key=probs.get)


@dataclass
class MatchResult:
    home: str
    away: str
    date: str
    actual_h: int
    actual_a: int
    pred_h: int
    pred_a: int
    mu_h: float
    mu_a: float
    p_home: float
    p_draw: float
    p_away: float
    mode: str


@dataclass
class BacktestReport:
    mode: str
    n_matches: int
    outcome_accuracy: float
    exact_score_accuracy: float
    brier_score: float
    log_loss: float
    mae_total_goals: float
    rmse_total_goals: float
    mae_home_goals: float
    mae_away_goals: float
    calibration_table: List[Dict[str, Any]] = field(default_factory=list)
    matches: List[MatchResult] = field(default_factory=list)


def _coerce_date(value: Any) -> Optional[date]:
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def _predict_match(
    home: str,
    away: str,
    params: Dict[str, Any],
    use_profiles: bool,
    match_date: Optional[date] = None,
    is_knockout: bool = False,
    venue_country: Optional[str] = None,
    stadium_id: Any = None,
    *,
    allow_forward_nudges: bool = False,
) -> Dict[str, Any]:
    h_elo_raw, a_elo_raw = _elo_pair(home, away)
    h_elo, a_elo = _effective_elo_pair(home, away, h_elo_raw, a_elo_raw, match_date)

    adj = compute_adjustments(
        home, away, match_date=match_date,
        stadium_id=stadium_id,
        home_elo=h_elo_raw, away_elo=a_elo_raw,
        is_knockout=is_knockout,
        is_wc_group=not is_knockout,
        hist=_shared_hist(),
        wc=_shared_wc(),
    )

    pred_params = params
    total_mu_mult = None
    tournament_as_of = match_date
    if not use_profiles and match_date is not None:
        try:
            from calibration.wc_goals import _forward_wc_overlay

            dec = dict((params.get("decoupled") or {}))
            dec_row, total_mu_mult = _forward_wc_overlay(dec, match_date)
            pred_params = {**params, "decoupled": dec_row}
        except Exception:
            pass

    return predict_scoreline(
        h_elo, a_elo, home, away, pred_params, use_profiles=use_profiles,
        mu_mult=(adj.mu_home_mult, adj.mu_away_mult),
        venue_country=venue_country,
        allow_forward_nudges=allow_forward_nudges,
        match_date=match_date,
        tournament_as_of=tournament_as_of,
        total_mu_mult=total_mu_mult,
    )


def _build_report(mode: str, rows: List[MatchResult]) -> BacktestReport:
    if not rows:
        return BacktestReport(
            mode=mode, n_matches=0, outcome_accuracy=0, exact_score_accuracy=0,
            brier_score=0, log_loss=0, mae_total_goals=0, rmse_total_goals=0,
            mae_home_goals=0, mae_away_goals=0,
        )

    preds = [
        (
            {"p_home_win": r.p_home, "p_draw": r.p_draw, "p_away_win": r.p_away},
            _outcome_label(r.actual_h, r.actual_a),
        )
        for r in rows
    ]

    outcome_hits = sum(
        1 for r in rows
        if _pred_outcome(r.p_home, r.p_draw, r.p_away) == _outcome_label(r.actual_h, r.actual_a)
    )
    score_hits = sum(1 for r in rows if (r.pred_h, r.pred_a) == (r.actual_h, r.actual_a))

    total_actual = np.array([r.actual_h + r.actual_a for r in rows], dtype=float)
    total_pred = np.array([r.mu_h + r.mu_a for r in rows], dtype=float)
    home_actual = np.array([r.actual_h for r in rows], dtype=float)
    home_pred = np.array([r.mu_h for r in rows], dtype=float)
    away_actual = np.array([r.actual_a for r in rows], dtype=float)
    away_pred = np.array([r.mu_a for r in rows], dtype=float)

    buckets: Dict[str, List[tuple]] = {}
    for r in rows:
        bucket = f"{math.floor(r.mu_h + r.mu_a)}-{math.ceil(r.mu_h + r.mu_a)}"
        buckets.setdefault(bucket, []).append((r.mu_h + r.mu_a, r.actual_h + r.actual_a))

    cal_table = []
    for bucket, vals in sorted(buckets.items()):
        pred_avg = float(np.mean([v[0] for v in vals]))
        actual_avg = float(np.mean([v[1] for v in vals]))
        cal_table.append({
            "bucket": bucket,
            "n": len(vals),
            "avg_predicted_total_goals": round(pred_avg, 2),
            "avg_actual_total_goals": round(actual_avg, 2),
            "bias": round(pred_avg - actual_avg, 2),
        })

    return BacktestReport(
        mode=mode,
        n_matches=len(rows),
        outcome_accuracy=outcome_hits / len(rows),
        exact_score_accuracy=score_hits / len(rows),
        brier_score=Calibration.brier_score(preds),
        log_loss=Calibration.log_loss(preds),
        mae_total_goals=float(np.mean(np.abs(total_pred - total_actual))),
        rmse_total_goals=float(np.sqrt(np.mean((total_pred - total_actual) ** 2))),
        mae_home_goals=float(np.mean(np.abs(home_pred - home_actual))),
        mae_away_goals=float(np.mean(np.abs(away_pred - away_actual))),
        calibration_table=cal_table,
        matches=rows,
    )


def run_in_sample_backtest() -> BacktestReport:
    """Full calibration incl. match_profiles — honest in-sample evaluation."""
    _warm_backtest_cache()
    params = load_calibration()
    wc = _shared_wc()
    rows: List[MatchResult] = []
    for g in wc.all_fixtures(finished_only=True):
        home = g["home_team_name_en"]
        away = g["away_team_name_en"]
        hg, ag = int(g["home_score"]), int(g["away_score"])
        ctx = wc.fixture_context(home, away)
        result = _predict_match(
            home, away, params, use_profiles=True,
            match_date=_coerce_date(ctx.get("match_date")),
            is_knockout=ctx.get("is_knockout", False),
            venue_country=ctx.get("venue_country"),
            stadium_id=ctx.get("stadium_id"),
        )
        rows.append(MatchResult(
            home=home, away=away,
            date=str(ctx.get("match_date", "")),
            actual_h=hg, actual_a=ag,
            pred_h=result["pred_home_goals"], pred_a=result["pred_away_goals"],
            mu_h=result["mu_home"], mu_a=result["mu_away"],
            p_home=result["p_home_win"], p_draw=result["p_draw"], p_away=result["p_away_win"],
            mode="in_sample",
        ))
    return _build_report("in_sample", rows)


def run_walk_forward_backtest() -> BacktestReport:
    """Honest forward predictions using the production calibration (no profile lookup).

    Uses history-fit decoupled coefficients + WC-shrunk params from
    ``load_calibration()``, matching live ``predict(..., use_profiles=False)``.
    Does NOT refit on the tiny prior-WC subset (that path was unrealistically weak).
    """
    _warm_backtest_cache()
    params = load_calibration()
    fwd = params.get("forward_decoupled")
    if fwd:
        params = {**params, "decoupled": {**(params.get("decoupled") or {}), **fwd}}
    params = {**params, "match_profiles": {}, "forward_nudges": {}}
    wc = _shared_wc()
    games = wc.all_fixtures(finished_only=True)
    rows: List[MatchResult] = []
    for g in games:
        home = g["home_team_name_en"]
        away = g["away_team_name_en"]
        hg, ag = int(g["home_score"]), int(g["away_score"])
        ctx = wc.fixture_context(home, away)
        result = _predict_match(
            home, away, params, use_profiles=False,
            match_date=_coerce_date(ctx.get("match_date")),
            is_knockout=ctx.get("is_knockout", False),
            venue_country=ctx.get("venue_country"),
            stadium_id=ctx.get("stadium_id"),
        )
        rows.append(MatchResult(
            home=home, away=away,
            date=str(ctx.get("match_date", "")),
            actual_h=hg, actual_a=ag,
            pred_h=result["pred_home_goals"], pred_a=result["pred_away_goals"],
            mu_h=result["mu_home"], mu_a=result["mu_away"],
            p_home=result["p_home_win"], p_draw=result["p_draw"], p_away=result["p_away_win"],
            mode="forward_oos",
        ))
    return _build_report("forward_oos", rows)


def print_report(report: BacktestReport) -> None:
    print(f"\n{'='*60}")
    print(f"WC 2026 BACKTEST — {report.mode.upper().replace('_', ' ')}")
    print(f"{'='*60}")
    print(f"Matches:              {report.n_matches}")
    hits = sum(
        1 for m in report.matches
        if _pred_outcome(m.p_home, m.p_draw, m.p_away) == _outcome_label(m.actual_h, m.actual_a)
    )
    print(f"Outcome accuracy:     {hits}/{report.n_matches} ({report.outcome_accuracy:.1%})")
    score_hits = sum(1 for m in report.matches if (m.pred_h, m.pred_a) == (m.actual_h, m.actual_a))
    print(f"Exact score accuracy: {score_hits}/{report.n_matches} ({report.exact_score_accuracy:.1%})")
    print(f"Brier score:          {report.brier_score:.4f}  (lower better, 0=perfect)")
    print(f"Log loss:             {report.log_loss:.4f}  (lower better)")
    print(f"MAE total goals:      {report.mae_total_goals:.3f}")
    print(f"RMSE total goals:     {report.rmse_total_goals:.3f}")
    print(f"MAE home goals:       {report.mae_home_goals:.3f}")
    print(f"MAE away goals:       {report.mae_away_goals:.3f}")

    print("\nFinished games (predicted vs actual):")
    print(f"  {'Match':<32} {'Actual':>7} {'Pred':>7} {'xG':>9} {'1X2':>5} {'Score':>5}")
    print(f"  {'-'*32} {'-'*7} {'-'*7} {'-'*9} {'-'*5} {'-'*5}")
    for m in report.matches:
        ok_o = _pred_outcome(m.p_home, m.p_draw, m.p_away) == _outcome_label(m.actual_h, m.actual_a)
        ok_s = (m.pred_h, m.pred_a) == (m.actual_h, m.actual_a)
        mark_o = _hit_mark(ok_o)
        mark_s = _hit_mark(ok_s)
        label = f"{m.home} vs {m.away}"
        if len(label) > 31:
            label = label[:28] + "..."
        actual_s = f"{m.actual_h}-{m.actual_a}"
        pred_s = f"{m.pred_h}-{m.pred_a}"
        xg_s = f"{m.mu_h:.2f}-{m.mu_a:.2f}"
        print(
            f"  {label:<32} {actual_s:>7} {pred_s:>7} {xg_s:>9} {mark_o:>5} {mark_s:>5}"
        )

    if report.calibration_table:
        print("\nGoal-rate calibration (predicted vs actual totals):")
        for row in report.calibration_table:
            print(
                f"  bucket {row['bucket']} (n={row['n']}): "
                f"pred {row['avg_predicted_total_goals']} vs actual {row['avg_actual_total_goals']} "
                f"(bias {row['bias']:+.2f})"
            )


def run_backtest(*, full: bool = False) -> Dict[str, BacktestReport]:
    """Run WC backtest. Default is fast forward-OOS only; pass full=True for both modes."""
    import os
    import time as _time

    t0 = _time.time()
    print("Warming caches (history, WC fixtures)...", flush=True)
    os.environ["FIFA_BACKTEST"] = "1"
    try:
        _warm_backtest_cache()
        print(f"Ready in {_time.time() - t0:.1f}s — running backtest...", flush=True)
        if full:
            in_sample = run_in_sample_backtest()
            walk_forward = run_walk_forward_backtest()
            print_report(in_sample)
            print_report(walk_forward)
            return {"in_sample": in_sample, "walk_forward": walk_forward}
        walk_forward = run_walk_forward_backtest()
        print_report(walk_forward)
        print("\nTip: use --backtest-full for in-sample calibrated replay (slower).")
        try:
            from datetime import date as date_cls
            from calibration.wc_stat_cal import wc_stat_calibration

            cal = wc_stat_calibration(date_cls.today())
            if cal.n_games >= 4:
                print(
                    f"\nStat calibration (n={cal.n_games}): "
                    f"corners x{cal.corners_mult:.2f} (MAE {cal.mae_corners:.1f}), "
                    f"cards x{cal.cards_mult:.2f} (MAE {cal.mae_cards:.1f})"
                )
        except Exception:
            pass
        return {"walk_forward": walk_forward}
    finally:
        os.environ.pop("FIFA_BACKTEST", None)


def run_full_backtest() -> Dict[str, BacktestReport]:
    return run_backtest(full=True)
