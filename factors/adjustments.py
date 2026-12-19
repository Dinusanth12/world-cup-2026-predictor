"""Regularized multiplicative adjustments layered on the Elo->goals baseline.

Every factor here is a small, shrink-to-neutral nudge on the baseline expected
goals (mu_home, mu_away).  The guiding principle is quant humility: with little
data each factor must *gracefully fall back* to 1.0 (no change), so the Elo
baseline always dominates.  Effects are shrunk by sample size and hard-capped.

Factors (all toggleable / tunable via the ``factors`` block in config.yaml):

  * head_to_head  - recency-weighted historical goal-diff between the two teams,
                    shrunk by sample size (noisy, partly redundant with Elo, so
                    weighted very lightly).
  * form          - each team's recent attack/defense rate over its last N
                    internationals vs a league baseline, shrunk and capped.
  * unbeaten_streak - consecutive internationals without a loss (W or D);
                    long runs nudge expected goals toward the hotter side.
  * rest          - small fatigue penalty when a team has fewer rest days than a
                    sensible baseline (derived from the fixture calendar).
  * injuries      - MANUAL hook (data/injuries.json); no fake data, no effect
                    unless the user populates it.
  * stage         - modest goal dampening in knockout matches.
  * squad_tm      - Transfermarkt player market data -> direct goal-rate nudge
                    (forward value, finisher goals/90, intl production).
  * coach         - national-team manager quality (tenure, WC experience, intl record).
  * weather       - Open-Meteo match-day heat/rain at the venue.
  * altitude      - thin-air penalty at high-altitude stadiums.
  * travel        - distance + timezone shift fatigue beyond calendar rest.
  * referee       - card tendency (ESPN assignment; scales card forecast).

Output is an :class:`Adjustments` with the combined ``mu_home_mult`` /
``mu_away_mult`` and a per-factor breakdown for transparency.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils import get_config

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent


@dataclass
class FactorBreakdown:
    name: str
    home_mult: float
    away_mult: float
    detail: str


@dataclass
class Adjustments:
    mu_home_mult: float = 1.0
    mu_away_mult: float = 1.0
    breakdown: List[FactorBreakdown] = field(default_factory=list)
    referee_name: Optional[str] = None
    referee_card_mult: float = 1.0

    @property
    def is_neutral(self) -> bool:
        return abs(self.mu_home_mult - 1.0) < 1e-6 and abs(self.mu_away_mult - 1.0) < 1e-6


def _fcfg(key: str, default: Any) -> Any:
    return get_config(f"factors.{key}", default)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _recency_weights(n: int, half_life: float) -> List[float]:
    """Newest-first exponential weights (index 0 = most recent)."""
    if n <= 0:
        return []
    return [math.exp(-i / max(half_life, 1e-6)) for i in range(n)]


# --------------------------------------------------------------------------
# Individual factors
# --------------------------------------------------------------------------
def _h2h_factor(home: str, away: str, match_date: Optional[date], hist) -> Optional[FactorBreakdown]:
    if not _fcfg("h2h.enabled", True) or hist is None:
        return None
    lookback = int(_fcfg("h2h.lookback_matches", 10))
    min_samples = int(_fcfg("h2h.min_samples", 2))
    half_life = float(_fcfg("h2h.half_life_matches", 5))
    weight = float(_fcfg("h2h.weight", 0.05))
    shrink_k = float(_fcfg("h2h.shrink_k", 4))
    max_abs_log = float(_fcfg("h2h.max_abs_log", 0.10))

    matches = hist.head_to_head(home, away, before_date=match_date, max_matches=lookback)
    n = len(matches)
    if n < min_samples:
        return None

    weights = _recency_weights(n, half_life)
    wsum = sum(weights) or 1.0
    gd = sum(w * (m["gf"] - m["ga"]) for w, m in zip(weights, matches)) / wsum
    gd = _clip(gd, -3.0, 3.0)
    lam = n / (n + shrink_k)
    log_h = _clip(weight * lam * gd, -max_abs_log, max_abs_log)
    return FactorBreakdown(
        name="h2h",
        home_mult=math.exp(log_h),
        away_mult=math.exp(-log_h),
        detail=f"{n} meetings, recency gd {gd:+.2f}/g (shrink {lam:.2f})",
    )


def _team_form_ratios(team: str, match_date: Optional[date], hist) -> Optional[Tuple[float, float, int]]:
    lookback = int(_fcfg("form.lookback_matches", 10))
    half_life = float(_fcfg("form.half_life_matches", 6))
    ratio_min = float(_fcfg("form.ratio_min", 0.6))
    ratio_max = float(_fcfg("form.ratio_max", 1.7))
    mu0 = float(get_config("goal_model.base_mu", 1.35))

    matches = hist.recent_matches(team, before_date=match_date, max_matches=lookback)
    n = len(matches)
    if n == 0:
        return None
    weights = _recency_weights(n, half_life)
    wsum = sum(weights) or 1.0
    gf = sum(w * m["gf"] for w, m in zip(weights, matches)) / wsum
    ga = sum(w * m["ga"] for w, m in zip(weights, matches)) / wsum
    attack_ratio = _clip(gf / mu0, ratio_min, ratio_max)
    defense_ratio = _clip(ga / mu0, ratio_min, ratio_max)
    return attack_ratio, defense_ratio, n


def _form_factor(home: str, away: str, match_date: Optional[date], hist) -> Optional[FactorBreakdown]:
    if not _fcfg("form.enabled", True) or hist is None:
        return None
    weight = float(_fcfg("form.weight", 0.30))
    shrink_k = float(_fcfg("form.shrink_k", 5))
    max_abs_log = float(_fcfg("form.max_abs_log", 0.15))

    home_r = _team_form_ratios(home, match_date, hist)
    away_r = _team_form_ratios(away, match_date, hist)
    if home_r is None and away_r is None:
        return None

    def shrunk(ratio: float, n: int) -> float:
        lam = weight * (n / (n + shrink_k))
        return 1.0 + lam * (ratio - 1.0)

    h_atk, h_def, h_n = home_r if home_r else (1.0, 1.0, 0)
    a_atk, a_def, a_n = away_r if away_r else (1.0, 1.0, 0)

    h_atk_s, h_def_s = shrunk(h_atk, h_n), shrunk(h_def, h_n)
    a_atk_s, a_def_s = shrunk(a_atk, a_n), shrunk(a_def, a_n)

    # Home scoring driven by home attack + away (leakier) defense; geometric
    # mean keeps the combined magnitude modest. Away symmetric.
    log_home = _clip(0.5 * (math.log(h_atk_s) + math.log(a_def_s)), -max_abs_log, max_abs_log)
    log_away = _clip(0.5 * (math.log(a_atk_s) + math.log(h_def_s)), -max_abs_log, max_abs_log)

    return FactorBreakdown(
        name="form",
        home_mult=math.exp(log_home),
        away_mult=math.exp(log_away),
        detail=(
            f"H[{h_n}] atk {h_atk:.2f}/conc {h_def:.2f}, "
            f"A[{a_n}] atk {a_atk:.2f}/conc {a_def:.2f}"
        ),
    )


def _wc_team_results(
    team: str,
    match_date: date,
    wc,
    lookback: int,
) -> List[dict]:
    """Finished WC tournament results for one side, newest first."""
    from ingestion.worldcup import _names_match

    rows: List[dict] = []
    for g in wc.all_fixtures(finished_only=True) or []:
        home = g.get("home_team_name_en", "")
        away = g.get("away_team_name_en", "")
        if not (_names_match(home, team) or _names_match(away, team)):
            continue
        ctx = wc.fixture_context(home, away)
        md = ctx.get("match_date")
        if not isinstance(md, date) or md >= match_date:
            continue
        try:
            hg = int(g.get("home_score"))
            ag = int(g.get("away_score"))
        except Exception:
            continue
        if _names_match(home, team):
            rows.append({"date": md, "gf": hg, "ga": ag})
        else:
            rows.append({"date": md, "gf": ag, "ga": hg})
    rows.sort(key=lambda x: x["date"], reverse=True)
    return rows[:lookback]


def _wc_tournament_form_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    wc,
    *,
    is_wc_group: bool,
) -> Optional[FactorBreakdown]:
    """Form from finished WC 2026 games only — heavier weight than intl history."""
    if not is_wc_group or wc is None or match_date is None:
        return None
    if not _fcfg("wc_form.enabled", True):
        return None

    lookback = int(_fcfg("wc_form.lookback_matches", 6))
    half_life = float(_fcfg("wc_form.half_life_matches", 2.0))
    weight = float(_fcfg("wc_form.weight", 0.52))
    shrink_k = float(_fcfg("wc_form.shrink_k", 3.0))
    max_abs_log = float(_fcfg("wc_form.max_abs_log", 0.14))
    ratio_min = float(_fcfg("wc_form.ratio_min", 0.55))
    ratio_max = float(_fcfg("wc_form.ratio_max", 1.65))
    mu0 = float(get_config("goal_model.base_mu", 1.35))

    def ratios(team: str) -> Optional[Tuple[float, float, int]]:
        matches = _wc_team_results(team, match_date, wc, lookback)
        n = len(matches)
        if n == 0:
            return None
        weights = _recency_weights(n, half_life)
        wsum = sum(weights) or 1.0
        gf = sum(w * m["gf"] for w, m in zip(weights, matches)) / wsum
        ga = sum(w * m["ga"] for w, m in zip(weights, matches)) / wsum
        return (
            _clip(gf / mu0, ratio_min, ratio_max),
            _clip(ga / mu0, ratio_min, ratio_max),
            n,
        )

    home_r = ratios(home)
    away_r = ratios(away)
    if home_r is None and away_r is None:
        return None

    def shrunk(ratio: float, n: int) -> float:
        lam = weight * (n / (n + shrink_k))
        return 1.0 + lam * (ratio - 1.0)

    h_atk, h_def, h_n = home_r if home_r else (1.0, 1.0, 0)
    a_atk, a_def, a_n = away_r if away_r else (1.0, 1.0, 0)
    h_atk_s, h_def_s = shrunk(h_atk, h_n), shrunk(h_def, h_n)
    a_atk_s, a_def_s = shrunk(a_atk, a_n), shrunk(a_def, a_n)
    log_home = _clip(0.5 * (math.log(h_atk_s) + math.log(a_def_s)), -max_abs_log, max_abs_log)
    log_away = _clip(0.5 * (math.log(a_atk_s) + math.log(h_def_s)), -max_abs_log, max_abs_log)

    return FactorBreakdown(
        name="wc_form",
        home_mult=math.exp(log_home),
        away_mult=math.exp(log_away),
        detail=f"WC tournament H[{h_n}] atk {h_atk:.2f}/conc {h_def:.2f}, A[{a_n}] atk {a_atk:.2f}/conc {a_def:.2f}",
    )


def _streak_score(streak: int, min_streak: int, scale: float) -> float:
    """Diminishing-returns score for an unbeaten run (0 if below min_streak)."""
    if streak < min_streak:
        return 0.0
    return math.log1p((streak - min_streak + 1) / max(scale, 1.0))


def _unbeaten_streak_factor(
    home: str, away: str, match_date: Optional[date], hist
) -> Optional[FactorBreakdown]:
    if not _fcfg("unbeaten_streak.enabled", True) or hist is None:
        return None
    max_scan = int(_fcfg("unbeaten_streak.max_scan", 80))
    min_streak = int(_fcfg("unbeaten_streak.min_streak", 3))
    scale = float(_fcfg("unbeaten_streak.scale", 8.0))
    weight = float(_fcfg("unbeaten_streak.weight", 0.35))
    shrink_k = float(_fcfg("unbeaten_streak.shrink_k", 10.0))
    max_abs_log = float(_fcfg("unbeaten_streak.max_abs_log", 0.12))

    home_s = hist.unbeaten_streak(home, before_date=match_date, max_scan=max_scan)
    away_s = hist.unbeaten_streak(away, before_date=match_date, max_scan=max_scan)
    if max(home_s, away_s) < min_streak:
        return None

    h_score = _streak_score(home_s, min_streak, scale)
    a_score = _streak_score(away_s, min_streak, scale)
    delta = h_score - a_score
    if abs(delta) < 1e-6:
        return None

    lead = abs(home_s - away_s)
    conf = lead / (lead + shrink_k)
    lam = weight * conf
    log_home = _clip(lam * delta, -max_abs_log, max_abs_log)
    log_away = _clip(-lam * delta, -max_abs_log, max_abs_log)

    return FactorBreakdown(
        name="unbeaten_streak",
        home_mult=math.exp(log_home),
        away_mult=math.exp(log_away),
        detail=f"H {home_s} unbeaten, A {away_s} unbeaten (score diff {delta:+.2f})",
    )


def _resilient_underdog_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
    home_elo: Optional[float],
    away_elo: Optional[float],
) -> Optional[FactorBreakdown]:
    """Long unbeaten underdog vs moderate Elo favourite -> tighter game, more draw risk."""
    if not _fcfg("resilient_underdog.enabled", True) or hist is None:
        return None
    min_streak = int(_fcfg("resilient_underdog.min_streak", 15))
    gap_min = float(_fcfg("resilient_underdog.elo_gap_min", 70))
    gap_max = float(_fcfg("resilient_underdog.elo_gap_max", 240))
    scale = float(_fcfg("resilient_underdog.strength_scale", 20.0))
    home_pen = float(_fcfg("resilient_underdog.home_penalty", 0.08))
    away_boost = float(_fcfg("resilient_underdog.away_boost", 0.07))
    max_abs_log = float(_fcfg("resilient_underdog.max_abs_log", 0.10))

    h_elo = float(home_elo or 1500.0)
    a_elo = float(away_elo or 1500.0)
    gap = h_elo - a_elo
    h_s = hist.unbeaten_streak(home, before_date=match_date)
    a_s = hist.unbeaten_streak(away, before_date=match_date)

    if gap_min <= gap <= gap_max and a_s >= min_streak:
        strength = min(1.0, math.log1p(a_s - min_streak + 1) / max(scale, 1.0))
        log_h = _clip(-home_pen * strength, -max_abs_log, max_abs_log)
        log_a = _clip(away_boost * strength, -max_abs_log, max_abs_log)
        return FactorBreakdown(
            name="resilient_underdog",
            home_mult=math.exp(log_h),
            away_mult=math.exp(log_a),
            detail=f"Away {a_s} unbeaten vs +{gap:.0f} Elo gap (strength {strength:.2f})",
        )
    if -gap_max <= gap <= -gap_min and h_s >= min_streak:
        strength = min(1.0, math.log1p(h_s - min_streak + 1) / max(scale, 1.0))
        log_h = _clip(home_pen * strength, -max_abs_log, max_abs_log)
        log_a = _clip(-away_boost * strength, -max_abs_log, max_abs_log)
        return FactorBreakdown(
            name="resilient_underdog",
            home_mult=math.exp(log_h),
            away_mult=math.exp(log_a),
            detail=f"Home {h_s} unbeaten vs +{abs(gap):.0f} Elo gap (strength {strength:.2f})",
        )
    return None


def _parse_wc_date(local_date: str) -> Optional[date]:
    from ingestion.match_calendar import parse_wc_date

    return parse_wc_date(local_date)


def _last_match_before(team: str, match_date: Optional[date], wc, hist) -> Optional[date]:
    from ingestion.match_calendar import last_match_before

    return last_match_before(team, match_date, wc, hist)


def _rest_factor(home: str, away: str, match_date: Optional[date], wc, hist) -> Optional[FactorBreakdown]:
    if not _fcfg("rest.enabled", True):
        return None
    baseline = float(_fcfg("rest.baseline_days", 4))
    per_day = float(_fcfg("rest.per_day", 0.02))
    max_deficit = float(_fcfg("rest.max_deficit_days", 3))

    last_h = _last_match_before(home, match_date, wc, hist)
    last_a = _last_match_before(away, match_date, wc, hist)
    if last_h is None and last_a is None:
        return None

    def deficit(last: Optional[date]) -> Tuple[float, Optional[int]]:
        if last is None:
            return 0.0, None
        days = (match_date - last).days
        return _clip(baseline - days, 0.0, max_deficit), days

    def_h, days_h = deficit(last_h)
    def_a, days_a = deficit(last_a)
    if def_h == 0.0 and def_a == 0.0:
        return None

    return FactorBreakdown(
        name="rest",
        home_mult=math.exp(-per_day * def_h),
        away_mult=math.exp(-per_day * def_a),
        detail=(
            f"H {days_h if days_h is not None else '?'}d "
            f"(-{def_h:.0f}), A {days_a if days_a is not None else '?'}d (-{def_a:.0f})"
        ),
    )


def _injury_factor(
    home: str,
    away: str,
    match_date: Optional[date] = None,
) -> Optional[FactorBreakdown]:
    if not _fcfg("injuries.enabled", True):
        return None
    try:
        from ingestion.squad_news import get_team_availability

        h = get_team_availability(home, as_of=match_date)
        a = get_team_availability(away, as_of=match_date)
    except Exception as e:
        logger.debug("Injury factor skipped: %s", e)
        return None

    h_atk = float(h.get("attack_mult", 1.0))
    h_conc = float(h.get("concede_mult", 1.0))
    a_atk = float(a.get("attack_mult", 1.0))
    a_conc = float(a.get("concede_mult", 1.0))

    home_mult = h_atk * a_conc
    away_mult = a_atk * h_conc
    if abs(home_mult - 1.0) < 1e-9 and abs(away_mult - 1.0) < 1e-9:
        return None

    bits = []
    for side, info in ((home, h), (away, a)):
        outs = info.get("players_out") or []
        if outs:
            names = ", ".join(p.get("name", "?") for p in outs[:4])
            if len(outs) > 4:
                names += f" +{len(outs) - 4}"
            src = info.get("source", "")
            bits.append(f"{side} out: {names}" + (f" [{src}]" if src else ""))
        elif info.get("detail"):
            bits.append(f"{side}: {info['detail']}")
    detail = "; ".join(bits) if bits else "squad availability"
    return FactorBreakdown(name="injuries", home_mult=home_mult, away_mult=away_mult, detail=detail)


def _squad_tm_factor(
    home: str,
    away: str,
    match_date: Optional[date] = None,
) -> Optional[FactorBreakdown]:
    """Transfermarkt roster goal-scoring profile -> mu multipliers."""
    if not _fcfg("squad_tm.enabled", True):
        return None
    max_abs_log = float(_fcfg("squad_tm.max_abs_log", 0.12))
    try:
        from ingestion.squad_value import squad_goal_ratios

        h = squad_goal_ratios(home, as_of=match_date)
        a = squad_goal_ratios(away, as_of=match_date)
    except Exception as e:
        logger.debug("Squad TM factor skipped: %s", e)
        return None
    if h is None and a is None:
        return None

    def _ratios(r):
        if r is None:
            return 1.0, 1.0, ""
        return r["attack_ratio"], r["defense_ratio"], r.get("detail", "")

    h_atk, h_def, h_det = _ratios(h)
    a_atk, a_def, a_det = _ratios(a)

    log_home = _clip(0.5 * (math.log(h_atk) + math.log(a_def)), -max_abs_log, max_abs_log)
    log_away = _clip(0.5 * (math.log(a_atk) + math.log(h_def)), -max_abs_log, max_abs_log)
    detail = " | ".join(x for x in (h_det, a_det) if x) or "TM squad goal profile"
    return FactorBreakdown(
        name="squad_tm",
        home_mult=math.exp(log_home),
        away_mult=math.exp(log_away),
        detail=detail,
    )


def _wc_group_factor(is_wc_group: bool) -> Optional[FactorBreakdown]:
    if not is_wc_group or not _fcfg("wc_group.enabled", True):
        return None
    mult = float(_fcfg("wc_group.mu_mult", 1.05))
    if abs(mult - 1.0) < 1e-9:
        return None
    return FactorBreakdown(
        name="wc_group",
        home_mult=mult,
        away_mult=mult,
        detail=f"WC group stage x{mult:.2f}",
    )


def _quality_gap_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
) -> Optional[FactorBreakdown]:
    """Roster + form attack mismatch beyond what Elo encodes."""
    if not _fcfg("quality_gap.enabled", True):
        return None
    min_signal = float(_fcfg("quality_gap.min_signal", 0.75))
    z_w = float(_fcfg("quality_gap.z_weight", 0.55))
    form_w = float(_fcfg("quality_gap.form_weight", 0.45))
    scale = float(_fcfg("quality_gap.scale", 0.34))
    max_abs_log = float(_fcfg("quality_gap.max_abs_log", 0.42))
    weak_damp = float(_fcfg("quality_gap.weak_side_damp", 0.35))

    z_h = z_a = None
    try:
        from ingestion.squad_value import squad_goal_ratios

        h = squad_goal_ratios(home)
        a = squad_goal_ratios(away)
        if h is not None:
            z_h = float(h.get("goal_attack_z", 0.0))
        if a is not None:
            z_a = float(a.get("goal_attack_z", 0.0))
    except Exception as e:
        logger.debug("Quality gap squad lookup skipped: %s", e)

    form_sig = 0.0
    if hist is not None:
        home_r = _team_form_ratios(home, match_date, hist)
        away_r = _team_form_ratios(away, match_date, hist)
        if home_r is not None and away_r is not None:
            h_atk, _, _ = home_r
            _, a_def, _ = away_r
            form_sig = math.log(max(h_atk, 0.55) / max(a_def, 0.55))

    z_gap = 0.0
    if z_h is not None and z_a is not None:
        z_gap = z_h - z_a
    elif z_h is not None:
        z_gap = z_h
    elif z_a is not None:
        z_gap = -z_a
    else:
        z_gap = 0.0

    if z_h is None and z_a is None and hist is None:
        return None

    signal = z_w * z_gap + form_w * _clip(form_sig, -1.5, 1.5)
    if abs(signal) < min_signal:
        return None

    if home_elo is not None and away_elo is not None:
        elo_dr = (home_elo - away_elo) / 400.0
        contra = float(_fcfg("quality_gap.elo_contradict_shrink", 0.40))
        tight = float(_fcfg("quality_gap.elo_tight_shrink", 0.60))
        if signal > 0 and elo_dr < -0.10:
            signal *= contra
        elif signal < 0 and elo_dr > 0.10:
            signal *= contra
        elif abs(elo_dr) < float(_fcfg("quality_gap.elo_tight_threshold", 0.35)):
            signal *= tight

    x = _clip(scale * math.tanh(signal / 1.35), -max_abs_log, max_abs_log)
    if signal > 0:
        home_mult = math.exp(x)
        away_mult = math.exp(-weak_damp * x)
        fav, opp = home, away
    else:
        home_mult = math.exp(weak_damp * x)
        away_mult = math.exp(-x)
        fav, opp = away, home
    detail = (
        f"signal {signal:+.2f} (z {z_gap:+.2f}, form {form_sig:+.2f}) "
        f"fav {fav} atk x{max(home_mult, away_mult):.2f}"
    )
    return FactorBreakdown(
        name="quality_gap",
        home_mult=home_mult,
        away_mult=away_mult,
        detail=detail,
    )


def _stage_factor(is_knockout: bool) -> Optional[FactorBreakdown]:
    if not _fcfg("stage.enabled", True) or not is_knockout:
        return None
    mult = float(_fcfg("stage.knockout_mu_mult", 0.97))
    if abs(mult - 1.0) < 1e-9:
        return None
    return FactorBreakdown(
        name="stage", home_mult=mult, away_mult=mult, detail=f"knockout x{mult:.2f}"
    )


def _coach_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    hist,
) -> Optional[FactorBreakdown]:
    if not _fcfg("coach.enabled", True):
        return None
    max_abs_log = float(_fcfg("coach.max_abs_log", 0.08))
    scale = float(_fcfg("coach.score_scale", 0.18))
    try:
        from ingestion.coaches import coach_profile

        h = coach_profile(home, match_date, hist)
        a = coach_profile(away, match_date, hist)
    except Exception as e:
        logger.debug("Coach factor skipped: %s", e)
        return None
    if h is None and a is None:
        return None
    h_score = float(h["score"]) if h else 0.45
    a_score = float(a["score"]) if a else 0.45
    diff = _clip(scale * (h_score - a_score), -max_abs_log, max_abs_log)
    if abs(diff) < 1e-4:
        return None
    return FactorBreakdown(
        name="coach",
        home_mult=math.exp(diff),
        away_mult=math.exp(-diff),
        detail=" | ".join(x["detail"] for x in (h, a) if x),
    )


def _weather_factor(stadium_id: Any, match_date: Optional[date]) -> Optional[FactorBreakdown]:
    if not _fcfg("weather.enabled", True) or match_date is None or stadium_id is None:
        return None
    try:
        from ingestion.venues import get_stadium
        from ingestion.weather import weather_for_stadium

        stadium = get_stadium(stadium_id)
        wx = weather_for_stadium(stadium, match_date) if stadium else None
    except Exception as e:
        logger.debug("Weather factor skipped: %s", e)
        return None
    if not wx:
        return None

    heat_thresh = float(_fcfg("weather.heat_temp_c", 32.0))
    rain_thresh = float(_fcfg("weather.rain_mm", 8.0))
    per_heat = float(_fcfg("weather.heat_penalty", 0.025))
    per_rain = float(_fcfg("weather.rain_penalty", 0.02))
    max_pen = float(_fcfg("weather.max_penalty", 0.05))

    penalty = 0.0
    if wx["temp_c"] >= heat_thresh and wx.get("humidity_pct", 0) >= 60:
        penalty += per_heat * min(2.0, (wx["temp_c"] - heat_thresh) / 4.0)
    if wx["precip_mm"] >= rain_thresh:
        penalty += per_rain * min(2.0, wx["precip_mm"] / rain_thresh)
    penalty = _clip(penalty, 0.0, max_pen)
    if penalty < 0.003:
        return None

    mult = 1.0 - penalty
    detail = (
        f"{wx['temp_c']:.0f}C, {wx['precip_mm']:.1f}mm rain, "
        f"{wx['humidity_pct']:.0f}% humidity -> x{mult:.3f}"
    )
    return FactorBreakdown(name="weather", home_mult=mult, away_mult=mult, detail=detail)


def _altitude_factor(home: str, away: str, stadium_id: Any) -> Optional[FactorBreakdown]:
    if not _fcfg("altitude.enabled", True) or stadium_id is None:
        return None
    threshold = float(_fcfg("altitude.threshold_m", 1200))
    max_pen = float(_fcfg("altitude.max_penalty", 0.06))
    try:
        from ingestion.venues import altitude_acclimatized, get_stadium

        stadium = get_stadium(stadium_id)
    except Exception as e:
        logger.debug("Altitude factor skipped: %s", e)
        return None
    if not stadium:
        return None
    alt = int(stadium.get("altitude_m", 0))
    if alt < threshold:
        return None

    def side_mult(team: str) -> float:
        if altitude_acclimatized(team, alt):
            return 1.0
        excess = (alt - threshold) / 1000.0
        return 1.0 - _clip(max_pen * excess, 0.0, max_pen)

    h_m, a_m = side_mult(home), side_mult(away)
    if abs(h_m - 1.0) < 1e-4 and abs(a_m - 1.0) < 1e-4:
        return None
    return FactorBreakdown(
        name="altitude",
        home_mult=h_m,
        away_mult=a_m,
        detail=f"{stadium.get('name', '?')} {alt}m",
    )


def _travel_factor(
    home: str,
    away: str,
    match_date: Optional[date],
    stadium_id: Any,
    wc,
    hist,
) -> Optional[FactorBreakdown]:
    if not _fcfg("travel.enabled", True) or match_date is None or stadium_id is None:
        return None
    per_1000km = float(_fcfg("travel.per_1000km", 0.012))
    per_jet_hour = float(_fcfg("travel.per_jet_hour", 0.008))
    max_pen = float(_fcfg("travel.max_penalty", 0.06))
    try:
        from ingestion.venues import last_match_stadium_id, travel_context

        last_h = last_match_stadium_id(home, match_date, wc, hist)
        last_a = last_match_stadium_id(away, match_date, wc, hist)
        ctx_h = travel_context(home, stadium_id, match_date, last_venue_stadium_id=last_h)
        ctx_a = travel_context(away, stadium_id, match_date, last_venue_stadium_id=last_a)
    except Exception as e:
        logger.debug("Travel factor skipped: %s", e)
        return None
    if ctx_h is None and ctx_a is None:
        return None

    def burden(ctx: Optional[dict]) -> float:
        if not ctx:
            return 0.0
        km = float(ctx.get("distance_km", 0))
        jet = float(ctx.get("jet_lag_hours", 0))
        return per_1000km * (km / 1000.0) + per_jet_hour * max(0.0, jet - 1.0)

    b_h, b_a = burden(ctx_h), burden(ctx_a)
    pen_h = _clip(b_h, 0.0, max_pen)
    pen_a = _clip(b_a, 0.0, max_pen)
    if pen_h == 0.0 and pen_a == 0.0:
        return None

    parts = []
    if ctx_h:
        parts.append(f"H {ctx_h['distance_km']:.0f}km, {ctx_h['jet_lag_hours']:.0f}h TZ")
    if ctx_a:
        parts.append(f"A {ctx_a['distance_km']:.0f}km, {ctx_a['jet_lag_hours']:.0f}h TZ")
    return FactorBreakdown(
        name="travel",
        home_mult=1.0 - pen_h,
        away_mult=1.0 - pen_a,
        detail="; ".join(parts),
    )


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def compute_adjustments(
    home: str,
    away: str,
    match_date: Optional[date] = None,
    *,
    stadium_id: Any = None,
    home_elo: Optional[float] = None,
    away_elo: Optional[float] = None,
    is_knockout: bool = False,
    is_wc_group: bool = False,
    hist=None,
    wc=None,
) -> Adjustments:
    """Compute the combined, clamped mu multipliers and a per-factor breakdown.

    Any individual factor that errors or lacks data is skipped (neutral), so
    this never breaks the prediction path and always degrades to the Elo
    baseline.
    """
    if not _fcfg("enabled", True):
        return Adjustments()

    # Lazily create fetchers so callers don't have to.
    if hist is None:
        try:
            from ingestion.history import HistoricalResultsFetcher

            hist = HistoricalResultsFetcher()
        except Exception as e:
            logger.debug("History fetcher unavailable: %s", e)
            hist = None
    if wc is None:
        try:
            from ingestion.worldcup import WorldCupFetcher

            wc = WorldCupFetcher()
        except Exception:
            wc = None

    import os
    minimal = os.environ.get("FIFA_BACKTEST") == "1"
    try:
        from runtime_perf import is_fast_predict
        fast = is_fast_predict()
    except Exception:
        fast = False

    if minimal:
        factor_fns = [
            lambda: _form_factor(home, away, match_date, hist),
            lambda: _wc_tournament_form_factor(
                home, away, match_date, wc, is_wc_group=is_wc_group,
            ),
            lambda: _rest_factor(home, away, match_date, wc, hist),
            lambda: _altitude_factor(home, away, stadium_id),
            lambda: _travel_factor(home, away, match_date, stadium_id, wc, hist),
            lambda: _injury_factor(home, away, match_date),
            lambda: _wc_group_factor(is_wc_group),
        ]
    elif fast:
        factor_fns = [
            lambda: _form_factor(home, away, match_date, hist),
            lambda: _wc_tournament_form_factor(
                home, away, match_date, wc, is_wc_group=is_wc_group,
            ),
            lambda: _rest_factor(home, away, match_date, wc, hist),
            lambda: _altitude_factor(home, away, stadium_id),
            lambda: _travel_factor(home, away, match_date, stadium_id, wc, hist),
            lambda: _injury_factor(home, away, match_date),
            lambda: _h2h_factor(home, away, match_date, hist),
            lambda: _squad_tm_factor(home, away, match_date),
            lambda: _stage_factor(is_knockout),
            lambda: _wc_group_factor(is_wc_group),
            lambda: _quality_gap_factor(home, away, match_date, hist, home_elo, away_elo),
        ]
        try:
            from factors.squad_age import squad_age_factor
            factor_fns.append(
                lambda: squad_age_factor(
                    home, away, home_elo=home_elo, away_elo=away_elo,
                )
            )
        except Exception:
            pass
        try:
            from runtime_perf import fast_cfg
            if not bool(fast_cfg("skip_squad_player_attack", True)):
                from factors.squad_player_attack import squad_player_attack_factor
                factor_fns.append(lambda: squad_player_attack_factor(home, away, match_date))
        except Exception:
            pass
    else:
        factor_fns = [
            lambda: _form_factor(home, away, match_date, hist),
            lambda: _wc_tournament_form_factor(
                home, away, match_date, wc, is_wc_group=is_wc_group,
            ),
            lambda: _unbeaten_streak_factor(home, away, match_date, hist),
            lambda: _resilient_underdog_factor(
                home, away, match_date, hist, home_elo, away_elo
            ),
            lambda: _squad_tm_factor(home, away, match_date),
            lambda: _wc_group_factor(is_wc_group),
            lambda: _rest_factor(home, away, match_date, wc, hist),
            lambda: _injury_factor(home, away, match_date),
            lambda: _stage_factor(is_knockout),
            lambda: _h2h_factor(home, away, match_date, hist),
            lambda: _quality_gap_factor(home, away, match_date, hist, home_elo, away_elo),
            lambda: _coach_factor(home, away, match_date, hist),
            lambda: _weather_factor(stadium_id, match_date),
            lambda: _altitude_factor(home, away, stadium_id),
            lambda: _travel_factor(home, away, match_date, stadium_id, wc, hist),
        ]

        try:
            from factors.squad_age import squad_age_factor
            from factors.squad_player_attack import squad_player_attack_factor

            factor_fns.extend([
                lambda: squad_age_factor(
                    home, away, home_elo=home_elo, away_elo=away_elo,
                ),
                lambda: squad_player_attack_factor(home, away, match_date),
            ])
        except Exception as e:
            logger.debug("Squad age/player-rate factors skipped: %s", e)

        try:
            from factors.mental_signals import (
                big_match_factor,
                bounce_back_factor,
                clutch_factor,
                favorite_pressure_factor,
            )
            from factors.team_signals import (
                opponent_weighted_form_factor,
                squad_chemistry_factor,
                squad_experience_factor,
                upset_risk_factor,
            )

            factor_fns.extend([
                lambda: opponent_weighted_form_factor(
                    home, away, match_date, hist, home_elo, away_elo,
                ),
                lambda: squad_chemistry_factor(home, away),
                lambda: squad_experience_factor(home, away),
                lambda: upset_risk_factor(
                    home, away, match_date, hist, home_elo, away_elo,
                ),
                lambda: clutch_factor(home, away, match_date, hist),
                lambda: big_match_factor(
                    home, away, match_date, hist, home_elo, away_elo,
                ),
                lambda: bounce_back_factor(home, away, match_date, hist),
                lambda: favorite_pressure_factor(
                    home, away, match_date, hist, home_elo, away_elo,
                ),
            ])
        except Exception as e:
            logger.debug("Extended team signals unavailable: %s", e)

    breakdown: List[FactorBreakdown] = []
    for fn in factor_fns:
        try:
            fb = fn()
        except Exception as e:  # never let a factor crash a prediction
            logger.debug("Factor skipped due to error: %s", e)
            fb = None
        if fb is not None:
            breakdown.append(fb)

    mu_h = 1.0
    mu_a = 1.0
    for fb in breakdown:
        mu_h *= fb.home_mult
        mu_a *= fb.away_mult

    # Pull compounded factor product toward neutral so many small nudges cannot
    # flip an Elo favourite (common failure mode on the tiny WC sample).
    damp = float(_fcfg("global_dampening", 0.42))
    if damp < 1.0:
        mu_h = 1.0 + damp * (mu_h - 1.0)
        mu_a = 1.0 + damp * (mu_a - 1.0)

    lo = float(_fcfg("clamp.mu_mult_min", 0.7))
    hi = float(_fcfg("clamp.mu_mult_max", 1.45))
    mu_h = _clip(mu_h, lo, hi)
    mu_a = _clip(mu_a, lo, hi)

    ref_name = None
    ref_card_mult = 1.0
    if match_date is not None and bool(_fcfg("referee.enabled", True)):
        try:
            from ingestion.referees import card_multiplier, lookup_referee

            ref_name = lookup_referee(home, away, match_date)
            ref_card_mult = card_multiplier(ref_name)
            if ref_name:
                breakdown.append(
                    FactorBreakdown(
                        name="referee",
                        home_mult=1.0,
                        away_mult=1.0,
                        detail=f"{ref_name} (cards x{ref_card_mult:.2f})",
                    )
                )
        except Exception as e:
            logger.debug("Referee signal skipped: %s", e)

    return Adjustments(
        mu_home_mult=mu_h,
        mu_away_mult=mu_a,
        breakdown=breakdown,
        referee_name=ref_name,
        referee_card_mult=ref_card_mult,
    )
