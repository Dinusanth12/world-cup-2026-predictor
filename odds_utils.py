"""Odds utilities: convert probabilities to odds and vice versa."""
import numpy as np
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


def probability_to_american_odds(probability: float) -> float:
    """
    Convert decimal probability (0-1) to American odds.
    
    American odds:
    - Positive (e.g., +200): profit $200 on $100 bet
    - Negative (e.g., -200): need to bet $200 to profit $100
    
    Formula:
    - If prob > 0.5: odds = -100 * prob / (1 - prob)
    - If prob <= 0.5: odds = 100 * (1 - prob) / prob
    """
    if probability <= 0 or probability >= 1:
        raise ValueError("Probability must be between 0 and 1 (exclusive)")
    
    if probability > 0.5:
        return -100 * probability / (1 - probability)
    else:
        return 100 * (1 - probability) / probability


def probability_to_decimal_odds(probability: float) -> float:
    """
    Convert probability to decimal odds (used by European/online books).
    
    Decimal odds = 1 / probability
    
    Example: 50% probability = 2.0 decimal odds
    """
    if probability <= 0 or probability >= 1:
        raise ValueError("Probability must be between 0 and 1 (exclusive)")
    
    return 1.0 / probability


def american_odds_to_probability(american_odds: float) -> float:
    """
    Convert American odds to implied probability.
    
    This removes the book's margin, giving theoretical/fair probability.
    """
    if american_odds > 0:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def decimal_odds_to_probability(decimal_odds: float) -> float:
    """Convert decimal odds to implied probability."""
    if decimal_odds <= 0:
        raise ValueError("Decimal odds must be positive")
    return 1.0 / decimal_odds


def compute_book_margin(american_odds_home: float, american_odds_draw: float, american_odds_away: float) -> float:
    """
    Compute the book's margin (overround) from market odds.
    
    The implied probabilities from odds sum to > 1 because of the book's margin.
    Margin = (sum of implied probs - 1) / (sum of implied probs)
    """
    p_home = american_odds_to_probability(american_odds_home)
    p_draw = american_odds_to_probability(american_odds_draw)
    p_away = american_odds_to_probability(american_odds_away)
    
    total = p_home + p_draw + p_away
    
    if total <= 1.0:
        return 0.0
    
    return (total - 1) / total


def remove_book_margin(p_home: float, p_draw: float, p_away: float) -> Tuple[float, float, float]:
    """
    Remove book margin to get fair probabilities that sum to 1.
    
    This is useful for comparing your model (which always sums to 1) against
    market odds (which are inflated by the margin).
    """
    total = p_home + p_draw + p_away
    
    if total <= 0:
        return 1/3, 1/3, 1/3
    
    return p_home / total, p_draw / total, p_away / total


def brier_score(predicted_probs: Dict[str, float], outcome: str) -> float:
    """
    Compute Brier score for a single prediction.
    
    Brier score = mean squared error of probabilities.
    For 3-way outcome: BS = (p_home - 1)^2 + p_draw^2 + p_away^2  if home win
                          (p_home)^2 + (p_draw - 1)^2 + p_away^2  if draw
                          (p_home)^2 + p_draw^2 + (p_away - 1)^2  if away win
    
    Range: 0 (perfect) to 2 (worst)
    """
    p_home = predicted_probs.get("home_win", 0)
    p_draw = predicted_probs.get("draw", 0)
    p_away = predicted_probs.get("away_win", 0)
    
    if outcome.lower() == "home_win" or outcome.lower() == "w":
        bs = (p_home - 1) ** 2 + p_draw ** 2 + p_away ** 2
    elif outcome.lower() == "draw" or outcome.lower() == "d":
        bs = p_home ** 2 + (p_draw - 1) ** 2 + p_away ** 2
    elif outcome.lower() == "away_win" or outcome.lower() == "l":
        bs = p_home ** 2 + p_draw ** 2 + (p_away - 1) ** 2
    else:
        raise ValueError(f"Invalid outcome: {outcome}")
    
    return bs


def log_loss(predicted_probs: Dict[str, float], outcome: str, epsilon: float = 1e-15) -> float:
    """
    Compute log loss (cross-entropy) for a single prediction.
    
    Log loss = -log(p_outcome)
    
    Range: 0 (perfect) to infinity (worst)
    Lower is better.
    """
    p_home = max(epsilon, min(1 - epsilon, predicted_probs.get("home_win", 0)))
    p_draw = max(epsilon, min(1 - epsilon, predicted_probs.get("draw", 0)))
    p_away = max(epsilon, min(1 - epsilon, predicted_probs.get("away_win", 0)))
    
    if outcome.lower() in ["home_win", "w"]:
        return -np.log(p_home)
    elif outcome.lower() in ["draw", "d"]:
        return -np.log(p_draw)
    elif outcome.lower() in ["away_win", "l"]:
        return -np.log(p_away)
    else:
        raise ValueError(f"Invalid outcome: {outcome}")


