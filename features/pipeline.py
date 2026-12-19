"""Feature pipeline: orchestration of all feature engineering."""

import logging
from typing import Dict, Any
from domain_types import MatchContext, FeatureVector
from .elo import compute_elo_diff
from .form import compute_rolling_xg_strength, compute_form_score, compute_form_diff
from .squad import compute_squad_adjustment
from .context import compute_rest_feature, compute_context_features, compute_data_completeness

logger = logging.getLogger(__name__)


def build_feature_vector(raw_match_context: MatchContext) -> FeatureVector:
    """
    Orchestrate all feature engineering into a single feature vector.
    
    Inputs: Raw match context JSON from ingestion layer
    Outputs: FeatureVector ready for modeling
    """
    try:
        logger.info(f"Building features for {raw_match_context.team_a} vs {raw_match_context.team_b}")
        
        # Elo features
        elo_features = compute_elo_diff(
            raw_match_context.team_a_elo or 1500,
            raw_match_context.team_b_elo or 1500,
            is_team_a_home=True,
        )
        
        # Form features (xG-based attack/defense strength)
        team_a_strength = compute_rolling_xg_strength(raw_match_context.team_a_recent_matches or [])
        team_b_strength = compute_rolling_xg_strength(raw_match_context.team_b_recent_matches or [])
        
        # Apply squad adjustments
        team_a_adj = compute_squad_adjustment(
            team_a_strength["attack_strength"],
            team_a_strength["defense_strength"],
            raw_match_context.team_a_injuries or [],
        )
        
        team_b_adj = compute_squad_adjustment(
            team_b_strength["attack_strength"],
            team_b_strength["defense_strength"],
            raw_match_context.team_b_injuries or [],
        )
        
        # Form scores
        team_a_form = compute_form_score(raw_match_context.team_a_recent_matches or [])
        team_b_form = compute_form_score(raw_match_context.team_b_recent_matches or [])
        form_diff = compute_form_diff(team_a_form, team_b_form)
        
        # Rest features
        rest_features = compute_rest_feature(
            raw_match_context.team_a_rest_days,
            raw_match_context.team_b_rest_days,
        )
        
        # Context features
        context_features = compute_context_features(
            is_knockout=raw_match_context.is_knockout,
            is_neutral_venue=raw_match_context.is_neutral_venue,
            altitude_m=raw_match_context.altitude_m,
            is_team_a_home=True,
        )
        
        # Data completeness
        data_completeness = compute_data_completeness(raw_match_context.to_dict())
        
        # H2H bias (simple heuristic: average historical h2h advantage)
        h2h_bias = 0.0
        if raw_match_context.h2h_matches:
            # Simple: count wins for team_a vs team_b
            team_a_wins = sum(1 for m in raw_match_context.h2h_matches
                             if m.get("home_team") == raw_match_context.team_a
                             and m.get("home_goals", 0) > m.get("away_goals", 0))
            team_b_wins = sum(1 for m in raw_match_context.h2h_matches
                             if m.get("away_team") == raw_match_context.team_a
                             and m.get("away_goals", 0) > m.get("home_goals", 0))
            total_h2h = len(raw_match_context.h2h_matches)
            if total_h2h > 0:
                h2h_bias = (team_a_wins - team_b_wins) / (total_h2h * 2)  # normalize
        
        # Build feature vector
        feature_vector = FeatureVector(
            elo_diff=elo_features["elo_diff"],
            home_advantage=elo_features["home_advantage"],
            team_a_attack_strength=team_a_adj["attack_strength_adjusted"],
            team_a_defense_strength=team_a_adj["defense_strength_adjusted"],
            team_b_attack_strength=team_b_adj["attack_strength_adjusted"],
            team_b_defense_strength=team_b_adj["defense_strength_adjusted"],
            form_diff=form_diff,
            h2h_bias=h2h_bias,
            rest_diff=rest_features["rest_diff"],
            data_completeness=data_completeness,
            is_knockout=context_features["is_knockout"],
            is_neutral_venue=context_features["is_neutral_venue"],
        )
        
        logger.info(f"Features built: elo_diff={feature_vector.elo_diff:.0f}, "
                   f"attack_diff={team_a_adj['attack_strength_adjusted'] - team_b_adj['attack_strength_adjusted']:.2f}, "
                   f"completeness={data_completeness:.0%}")
        
        return feature_vector
    
    except Exception as e:
        logger.error(f"Error building features: {e}", exc_info=True)
        # Return a minimal/default feature vector on error
        return FeatureVector(
            elo_diff=0.0,
            home_advantage=80.0,
            team_a_attack_strength=1.0,
            team_a_defense_strength=1.0,
            team_b_attack_strength=1.0,
            team_b_defense_strength=1.0,
            form_diff=0.0,
            h2h_bias=0.0,
            rest_diff=0,
            data_completeness=0.0,
        )
