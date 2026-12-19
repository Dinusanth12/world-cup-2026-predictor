"""Context-based features (rest, altitude, venue, etc.)."""

import logging
from typing import Optional, Dict

logger = logging.getLogger(__name__)


def compute_rest_feature(team_a_rest_days: Optional[int], team_b_rest_days: Optional[int]) -> dict:
    """
    Compute rest differential and indicators.
    
    Returns:
        {
            'rest_diff': team_a_rest - team_b_rest (positive = team_a more rested),
            'team_a_well_rested': team_a_rest_days >= 4,
            'team_b_well_rested': team_b_rest_days >= 4,
        }
    """
    if team_a_rest_days is None or team_b_rest_days is None:
        return {
            "rest_diff": 0,
            "team_a_well_rested": False,
            "team_b_well_rested": False,
        }
    
    return {
        "rest_diff": team_a_rest_days - team_b_rest_days,
        "team_a_well_rested": team_a_rest_days >= 4,
        "team_b_well_rested": team_b_rest_days >= 4,
    }


def compute_context_features(
    is_knockout: bool = False,
    is_neutral_venue: bool = False,
    altitude_m: Optional[int] = None,
    is_team_a_home: bool = True,
) -> dict:
    """
    Compute binary/categorical context features.
    
    Returns:
        {
            'is_knockout': bool,
            'is_neutral_venue': bool,
            'is_high_altitude': bool (altitude > 1500m),
            'home_advantage_reduction': multiplicative factor (1.0 = no reduction)
        }
    """
    is_high_altitude = altitude_m is not None and altitude_m > 1500
    
    # Neutral venues reduce home advantage by ~30-50%
    home_adv_reduction = 0.5 if is_neutral_venue else 1.0
    
    # High altitude may amplify home advantage (acclimatization) but for now neutral
    if is_high_altitude and is_team_a_home:
        home_adv_reduction *= 1.1
    
    return {
        "is_knockout": is_knockout,
        "is_neutral_venue": is_neutral_venue,
        "is_high_altitude": is_high_altitude,
        "home_advantage_reduction": home_adv_reduction,
    }


def compute_data_completeness(data_dict: Dict) -> float:
    """
    Estimate data completeness as fraction of expected fields populated.
    
    Expected fields (rough list):
    - elo ratings
    - recent matches
    - xg data
    - rest days
    - venue info
    
    Returns 0-1 score.
    """
    expected_fields = [
        "team_a_elo",
        "team_b_elo",
        "team_a_recent_matches",
        "team_b_recent_matches",
        "team_a_rest_days",
        "team_b_rest_days",
        "venue_city",
    ]
    
    populated = 0
    for field in expected_fields:
        value = data_dict.get(field)
        if value is not None and value != "":
            # For lists, check if non-empty
            if isinstance(value, list):
                if len(value) > 0:
                    populated += 1
            else:
                populated += 1
    
    return populated / len(expected_fields)
