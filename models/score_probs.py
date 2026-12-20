"""Plain match probabilities read straight off the Dixon-Coles score matrix.

matrix[h, a] is the model's probability that the match ends h-a. Everything
here is a sum over cells of that grid, so the numbers always agree with the
headline scoreline and the win/draw/loss split.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def prob_total_at_least(matrix: np.ndarray, goals: int) -> float:
    """Chance the match has at least `goals` goals in total."""
    h_idx, a_idx = np.indices(matrix.shape)
    return float(matrix[(h_idx + a_idx) >= int(goals)].sum())


def prob_both_score(matrix: np.ndarray) -> float:
    """Chance both teams score at least once."""
    h_idx, a_idx = np.indices(matrix.shape)
    return float(matrix[(h_idx >= 1) & (a_idx >= 1)].sum())


def prob_clean_sheet(matrix: np.ndarray, side: str) -> float:
    """Chance `side` ("home" or "away") concedes nothing."""
    if side == "home":
        return float(matrix[:, 0].sum())
    return float(matrix[0, :].sum())


def top_scores(matrix: np.ndarray, n: int = 5) -> List[Tuple[int, int, float]]:
    """The n most likely scorelines as (home_goals, away_goals, probability)."""
    flat = [
        (int(h), int(a), float(matrix[h, a]))
        for h in range(matrix.shape[0])
        for a in range(matrix.shape[1])
        if matrix[h, a] > 0
    ]
    flat.sort(key=lambda x: -x[2])
    return flat[:n]


def goals_profile(matrix: np.ndarray, home: str, away: str) -> List[Tuple[str, float]]:
    """The handful of goal questions a fan actually asks, with model chances."""
    return [
        ("3 or more goals", prob_total_at_least(matrix, 3)),
        ("Both teams score", prob_both_score(matrix)),
        (f"{home} keep a clean sheet", prob_clean_sheet(matrix, "home")),
        (f"{away} keep a clean sheet", prob_clean_sheet(matrix, "away")),
    ]
