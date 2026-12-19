"""Squad/injury-based features."""

import logging
from typing import List, Dict, Optional
from domain_types import Player

logger = logging.getLogger(__name__)


def compute_squad_adjustment(
    base_attack_strength: float,
    base_defense_strength: float,
    injuries: List[Player],
    team_goals_last_10: Optional[float] = None,
    team_ga_last_10: Optional[float] = None,
) -> dict:
    """
    Adjust attack/defense strength based on key player injuries.
    
    Logic:
    - Estimate each player's goal contribution as fraction of team's goals
    - Multiply by severity (major injuries reduce more)
    - Apply multiplicative reduction to strength
    
    For now, use a simple heuristic:
    - Major injury to key attacker: -0.1-0.2 attack strength
    - Minor injury: -0.05 attack strength
    """
    if not injuries:
        return {
            "attack_adjustment": 1.0,
            "defense_adjustment": 1.0,
            "attack_strength_adjusted": base_attack_strength,
            "defense_strength_adjusted": base_defense_strength,
        }
    
    attack_factor = 1.0
    defense_factor = 1.0
    
    for injury in injuries:
        if injury.severity == "major" or injury.severity == "severe":
            reduction = 0.15
        elif injury.severity == "moderate":
            reduction = 0.08
        else:
            reduction = 0.03
        
        # Attackers affect attack, defenders affect defense
        if injury.position and "defender" in injury.position.lower():
            defense_factor *= (1 - reduction)
        else:
            attack_factor *= (1 - reduction)
    
    return {
        "attack_adjustment": attack_factor,
        "defense_adjustment": defense_factor,
        "attack_strength_adjusted": base_attack_strength * attack_factor,
        "defense_strength_adjusted": base_defense_strength * defense_factor,
    }
