"""Internal point-in-time Elo over the full martj42 international history.

The public ``eloratings.net`` table gives only the *current* rating of each
team. To calibrate and validate a forecaster with a genuine no-lookahead
walk-forward we need the rating each team carried **before** every historical
match. This module reconstructs exactly that by running a World-Football-Elo
style update over every men's senior international since 1872 (the martj42 feed
already cached by :mod:`ingestion.history`).

The update is the canonical eloratings.net formula::

    We      = 1 / (1 + 10^(-(dr)/400))          # expected score, home view
    dr      = (R_home + HA*home) - R_away        # HA = home advantage (Elo pts)
    G       = goal-difference multiplier         # 1, 1.5, (11+|gd|)/8 ...
    R_home += K * G * (W - We)                   # W in {1, 0.5, 0}
    R_away -= K * G * (W - We)

``K`` is the match-importance weight (World Cup finals 60 ... friendly 20),
inferred from the ``tournament`` string. Because the chain starts in 1872 and
all teams converge long before the modern era, ratings in the calibration
window (default 2004+) sit on essentially the same scale as eloratings.net, so
the supremacy/total coefficients fit here transfer to the live eloratings.net
ratings used at prediction time.

The engine emits, for every played match, the pre-match ratings of both teams
(``elo_home_pre`` / ``elo_away_pre``) plus the goals and a neutral flag. That
table is the single source of truth for history calibration and validation.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from ingestion.history import HistoricalResultsFetcher

logger = logging.getLogger(__name__)

# World-Football-Elo match-importance weights (K), keyed off the tournament
# string. These mirror eloratings.net's published weights closely enough for
# scale consistency; exact values matter little after burn-in.
_K_WORLD_CUP = 60.0
_K_CONTINENTAL = 50.0
_K_NATIONS_LEAGUE = 40.0
_K_QUALIFIER = 40.0
_K_MINOR_CUP = 30.0
_K_FRIENDLY = 20.0

_DEFAULT_RATING = 1500.0
_HOME_ADV_ELO = 100.0  # eloratings.net uses 100 for home advantage in updates


def _match_weight(tournament: str) -> float:
    """Map a martj42 tournament label to a World-Football-Elo K weight."""
    t = (tournament or "").lower()
    if "friendly" in t:
        return _K_FRIENDLY
    if "qualification" in t or "qualifier" in t:
        return _K_QUALIFIER
    if "fifa world cup" in t:
        return _K_WORLD_CUP
    if "confederations" in t:
        return _K_CONTINENTAL
    if "nations league" in t:
        return _K_NATIONS_LEAGUE
    # Continental finals (Euro, Copa America, AFCON, Asian Cup, Gold Cup, ...).
    for kw in (
        "uefa euro", "copa am", "african cup", "afc asian", "gold cup",
        "concacaf championship", "oceania nations", "confederation",
    ):
        if kw in t:
            return _K_CONTINENTAL
    if t and t != "friendly":
        return _K_MINOR_CUP
    return _K_FRIENDLY


def _goal_diff_multiplier(gd: int) -> float:
    """eloratings.net margin-of-victory multiplier G."""
    n = abs(gd)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    return (11.0 + n) / 8.0


def _expected(dr: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-dr / 400.0))


class HistoryEloEngine:
    """Reconstructs point-in-time Elo for every martj42 international."""

    def __init__(self, home_adv: float = _HOME_ADV_ELO, default_rating: float = _DEFAULT_RATING):
        self.home_adv = float(home_adv)
        self.default_rating = float(default_rating)
        self._dataset: Optional[List[Dict[str, Any]]] = None

    def _rows(self) -> List[Dict[str, Any]]:
        return HistoricalResultsFetcher()._load_rows()

    def build(self, force: bool = False) -> List[Dict[str, Any]]:
        """Run the Elo chain; return per-match rows with PRE-match ratings.

        Each row: date, home_fold, away_fold, neutral, home_score, away_score,
        elo_home_pre, elo_away_pre, tournament, k. Rows are chronological.
        """
        if self._dataset is not None and not force:
            return self._dataset

        ratings: Dict[str, float] = {}
        out: List[Dict[str, Any]] = []
        rows = self._rows()  # already date-sorted in history.py
        for r in rows:
            h, a = r["home_fold"], r["away_fold"]
            if not h or not a:
                continue
            rh = ratings.get(h, self.default_rating)
            ra = ratings.get(a, self.default_rating)
            neutral = bool(r["neutral"])
            home_field = 0.0 if neutral else self.home_adv

            out.append({
                "date": r["date"],
                "home_fold": h,
                "away_fold": a,
                "neutral": neutral,
                "home_score": r["home_score"],
                "away_score": r["away_score"],
                "elo_home_pre": rh,
                "elo_away_pre": ra,
                "tournament": r["tournament"],
            })

            # Update both ratings using the realized result.
            hg, ag = r["home_score"], r["away_score"]
            dr = (rh + home_field) - ra
            we = _expected(dr)
            w = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            k = _match_weight(r["tournament"])
            g = _goal_diff_multiplier(hg - ag)
            delta = k * g * (w - we)
            ratings[h] = rh + delta
            ratings[a] = ra - delta

        self._dataset = out
        self._final_ratings = ratings
        logger.info("HistoryEloEngine: processed %d matches, %d teams", len(out), len(ratings))
        return out

    def final_ratings(self) -> Dict[str, float]:
        if self._dataset is None:
            self.build()
        return dict(self._final_ratings)

    def calibration_rows(
        self,
        start: Optional[date] = None,
        min_games_per_team: int = 0,
    ) -> List[Dict[str, Any]]:
        """Played matches from ``start`` onward, after rating burn-in.

        ``start`` defaults to 2004-01-01 (ratings fully converged; modern
        scoring environment). All returned rows carry genuine PRE-match
        point-in-time ratings, so any fit/eval on them is strict walk-forward.
        """
        if start is None:
            start = date(2004, 1, 1)
        data = self.build()
        return [row for row in data if row["date"] >= start]
