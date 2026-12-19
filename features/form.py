"""Form-based features (rolling xG, strength metrics)."""

import logging
from typing import List, Dict, Optional
import math
from domain_types import Match
from utils import get_config

logger = logging.getLogger(__name__)


def compute_rolling_xg_strength(matches: List[Dict], half_life: int = 5, lookback: int = 15) -> dict:
    """
    Compute attack and defense strength from rolling xG over recent matches.
    
    Uses exponential weighting: more recent matches weighted higher.
    Half-life parameter controls decay rate.
    
    Returns:
        {
            'attack_strength': average xG_for (weighted),
            'defense_strength': average xGA (weighted),
            'n_matches': number of matches included,
        }
    """
    if not matches:
        return {
            "attack_strength": 1.0,  # default Poisson parameter
            "defense_strength": 1.0,
            "n_matches": 0,
        }
    
    # Limit to lookback window
    relevant_matches = matches[:min(lookback, len(matches))]
    n = len(relevant_matches)
    
    # Exponential weights: most recent = weight 1, older = lower
    weights = [math.exp(-(n - 1 - i) / half_life) for i in range(n)]
    total_weight = sum(weights)
    
    # Attack: average goals scored (with xG fallback)
    attack_sum = 0
    for i, match in enumerate(relevant_matches):
        xg = match.get("xg_for")
        goals = match.get("goals_for")
        
        # Use xG if available, else actual goals
        value = xg if xg is not None else goals
        attack_sum += value * weights[i]
    
    attack_strength = attack_sum / total_weight if total_weight > 0 else 1.0
    
    # Defense: average goals conceded (with xGA fallback)
    defense_sum = 0
    for i, match in enumerate(relevant_matches):
        xga = match.get("xg_against")
        ga = match.get("goals_against")
        
        value = xga if xga is not None else ga
        defense_sum += value * weights[i]
    
    defense_strength = defense_sum / total_weight if total_weight > 0 else 1.0
    
    # Clamp to reasonable range (avoid extreme outliers)
    attack_strength = max(0.3, min(4.0, attack_strength))
    defense_strength = max(0.3, min(4.0, defense_strength))
    
    return {
        "attack_strength": attack_strength,
        "defense_strength": defense_strength,
        "n_matches": n,
    }


def compute_form_score(matches: List[Dict], lookback: int = 5) -> float:
    """
    Compute recency-weighted form score.
    
    W=3 points, D=1 point, L=0 points, weighted by recency.
    Returns average points per match.
    """
    if not matches:
        return 0.5  # neutral default
    
    relevant = matches[:min(lookback, len(matches))]
    n = len(relevant)
    
    # Exponential weights
    weights = [math.exp(-(n - 1 - i) / 2.5) for i in range(n)]
    total_weight = sum(weights)
    
    points_sum = 0
    for i, match in enumerate(relevant):
        result = match.get("result", "L")
        points = {"W": 3, "D": 1, "L": 0}.get(result, 0)
        points_sum += points * weights[i]
    
    # Return as fraction of max possible (3 points per game)
    form_score = (points_sum / total_weight / 3.0) if total_weight > 0 else 0.5
    return form_score


def compute_form_diff(team_a_form: float, team_b_form: float) -> float:
    """Form differential: team_a_form - team_b_form."""
    return team_a_form - team_b_form
