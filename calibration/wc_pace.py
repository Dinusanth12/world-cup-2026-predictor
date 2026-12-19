"""Tournament pace from finished WC 2026 games (ESPN + scores).

Calibrates goals, shots, corners, and cards toward what the tournament has
actually produced — avoids the median-goals shrink that pushed Unders (e.g.
France vs Senegal Under 2.5 while event totals are high).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import List, Optional, Tuple

from ingestion.worldcup import WorldCupFetcher
from utils import get_config


def _cfg(key: str, default):
    return get_config(f"goal_model.wc_pace.{key}", default)


@dataclass(frozen=True)
class WcTournamentPace:
    goals_mult: float = 1.0
    shots_mult: float = 1.0
    corners_mult: float = 1.0
    cards_mult: float = 1.0
    saves_mult: float = 1.0
    sot_mult: float = 1.0
    over25_rate: float = 0.0
    avg_goals: float = 0.0
    avg_shots: float = 0.0
    strength: float = 0.0
    n_games: int = 0


def _blend(base: float, obs: float, strength: float) -> float:
    s = max(0.0, min(1.0, float(strength)))
    return (1.0 - s) * float(base) + s * float(obs)


def _trimmed_mean(values: List[float], trim: int = 1) -> float:
    if not values:
        return 0.0
    if len(values) <= trim * 2 + 1:
        return float(statistics.mean(values))
    s = sorted(values)
    core = s[trim:-trim] if trim > 0 else s
    return float(statistics.mean(core))


@lru_cache(maxsize=64)
def wc_tournament_pace(before_date: date) -> WcTournamentPace:
    """Point-in-time tournament pace (games strictly before before_date)."""
    if not bool(_cfg("enabled", True)):
        return WcTournamentPace()

    ref_goals = float(_cfg("ref_total_goals", 2.55))
    ref_shots = float(_cfg("ref_total_shots", 18.0))
    ref_corners = float(_cfg("ref_total_corners", 9.2))
    ref_cards = float(_cfg("ref_total_yellows", 3.1))
    min_games = int(_cfg("min_games", 4))
    max_strength = float(_cfg("max_strength", 0.85))
    full_games = int(_cfg("full_strength_games", 10))

    wc = WorldCupFetcher()
    goal_totals: List[float] = []
    espn_goal_totals: List[float] = []
    shots_totals: List[float] = []
    corner_totals: List[float] = []
    card_totals: List[float] = []
    over25 = 0

    for g in wc.all_fixtures(finished_only=True) or []:
        home = g.get("home_team_name_en", "")
        away = g.get("away_team_name_en", "")
        ctx = wc.fixture_context(home, away)
        md = ctx.get("match_date")
        if not isinstance(md, date) or md >= before_date:
            continue
        try:
            hg = int(g.get("home_score"))
            ag = int(g.get("away_score"))
        except Exception:
            continue
        total_g = float(hg + ag)
        goal_totals.append(total_g)
        if total_g > 2.5:
            over25 += 1

        try:
            from ingestion.espn_stats import fetch_actual_stats

            st = fetch_actual_stats(home, away, md)
            if st is not None:
                d = st.to_dict()["total"]
                espn_goal_totals.append(float(d.get("goals", total_g)))
                shots_totals.append(float(d.get("shots", 0)))
                corner_totals.append(float(d.get("corners", 0)))
                card_totals.append(float(d.get("yellow_cards", 0)))
        except Exception:
            pass

    n = len(goal_totals)
    if n < min_games:
        return WcTournamentPace(n_games=n)

    strength = max_strength * min(1.0, n / max(full_games, 1))
    trim = int(_cfg("trim_games", 1))

    avg_goals = _trimmed_mean(goal_totals, trim=trim)
    if len(espn_goal_totals) >= min_games:
        espn_avg = _trimmed_mean(espn_goal_totals, trim=min(1, trim))
        avg_goals = 0.65 * espn_avg + 0.35 * avg_goals
    goals_mult = _blend(1.0, avg_goals / ref_goals if ref_goals > 0 else 1.0, strength)
    g_min = float(_cfg("goals_mult_min", 1.0))
    g_max = float(_cfg("goals_mult_max", 1.22))
    goals_mult = max(g_min, min(g_max, goals_mult))

    shots_mult = corners_mult = cards_mult = 1.0
    avg_shots = 0.0
    if len(shots_totals) >= min_games:
        avg_shots = _trimmed_mean(shots_totals, trim=min(1, trim))
        shots_mult = _blend(1.0, avg_shots / ref_shots if ref_shots > 0 else 1.0, strength)
        shots_mult = max(float(_cfg("shots_mult_min", 1.0)), min(float(_cfg("shots_mult_max", 1.55)), shots_mult))
    if len(corner_totals) >= min_games:
        avg_c = _trimmed_mean(corner_totals, trim=min(1, trim))
        corners_mult = _blend(1.0, avg_c / ref_corners if ref_corners > 0 else 1.0, strength)
        corners_mult = max(0.9, min(1.35, corners_mult))
    if len(card_totals) >= min_games:
        avg_y = _trimmed_mean(card_totals, trim=min(1, trim))
        cards_mult = _blend(1.0, avg_y / ref_cards if ref_cards > 0 else 1.0, strength)
        cards_mult = max(0.85, min(1.25, cards_mult))

    sot_mult = shots_mult ** 0.95
    saves_mult = shots_mult ** 0.90

    return WcTournamentPace(
        goals_mult=float(goals_mult),
        shots_mult=float(shots_mult),
        corners_mult=float(corners_mult),
        cards_mult=float(cards_mult),
        saves_mult=float(saves_mult),
        sot_mult=float(sot_mult),
        over25_rate=float(over25 / n) if n else 0.0,
        avg_goals=float(avg_goals),
        avg_shots=float(avg_shots),
        strength=float(strength),
        n_games=n,
    )


def apply_pace_to_stats(est, pace: WcTournamentPace):
    """Scale secondary stats toward observed WC rates.

    Goals are not scaled here — ``predict_scoreline`` already applies
    ``total_mu_mult`` from tournament pace on the model mus.
    """
    from models.match_stats import MatchStatsEstimate

    if pace.strength <= 0:
        return est
    return MatchStatsEstimate(
        home_goals=est.home_goals,
        away_goals=est.away_goals,
        home_shots=est.home_shots * pace.shots_mult,
        away_shots=est.away_shots * pace.shots_mult,
        home_sot=est.home_sot * pace.sot_mult,
        away_sot=est.away_sot * pace.sot_mult,
        home_corners=est.home_corners * pace.corners_mult,
        away_corners=est.away_corners * pace.corners_mult,
        home_tackles=est.home_tackles * (0.5 * (pace.shots_mult + 1.0)),
        away_tackles=est.away_tackles * (0.5 * (pace.shots_mult + 1.0)),
        home_yellow=est.home_yellow * pace.cards_mult,
        away_yellow=est.away_yellow * pace.cards_mult,
        home_red=est.home_red * pace.cards_mult,
        away_red=est.away_red * pace.cards_mult,
        source=est.source,
        kind=est.kind,
    )
