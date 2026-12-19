"""Elo-based features."""

import logging
from utils import get_config

logger = logging.getLogger(__name__)


def compute_elo_diff(team_a_elo: float, team_b_elo: float, is_team_a_home: bool = True) -> dict:
    """
    Compute Elo differential and home advantage adjustment.
    
    Returns:
        {
            'elo_diff': team_a_elo - team_b_elo,
            'home_advantage': home_advantage value to add to home team's effective Elo
        }
    """
    home_adv = get_config("features.home_advantage_elo", 80)
    
    elo_diff = team_a_elo - team_b_elo
    if is_team_a_home:
        elo_diff += home_adv
    
    return {
        "elo_diff": elo_diff,
        "home_advantage": home_adv if is_team_a_home else -home_adv,
    }
