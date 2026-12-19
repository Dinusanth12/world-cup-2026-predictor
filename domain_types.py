"""Common types and data structures used throughout the system."""

from dataclasses import dataclass
from typing import Optional, List, Tuple, Any
from datetime import date, datetime
import json


@dataclass
class Player:
    """Represents an injured/suspended player."""
    name: str
    position: str
    reason: str  # injury, suspension, etc.
    expected_return: Optional[date] = None
    severity: str = "unknown"  # minor, moderate, severe


@dataclass
class Match:
    """Historical match result."""
    date: date
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None
    venue: Optional[str] = None


@dataclass
class MatchContext:
    """Raw data about a match, fetched from all data sources."""
    team_a: str
    team_b: str
    match_date: date
    
    # Team A data
    team_a_elo: Optional[float] = None
    team_a_fifa_rank: Optional[int] = None
    team_a_recent_matches: List[Match] = None
    team_a_xg_avg_last_n: Optional[float] = None
    team_a_xga_avg_last_n: Optional[float] = None
    team_a_injuries: List[Player] = None
    team_a_rest_days: Optional[int] = None
    
    # Team B data
    team_b_elo: Optional[float] = None
    team_b_fifa_rank: Optional[int] = None
    team_b_recent_matches: List[Match] = None
    team_b_xg_avg_last_n: Optional[float] = None
    team_b_xga_avg_last_n: Optional[float] = None
    team_b_injuries: List[Player] = None
    team_b_rest_days: Optional[int] = None
    
    # Match context
    venue_city: Optional[str] = None
    venue_country: Optional[str] = None
    altitude_m: Optional[int] = None
    is_neutral_venue: bool = False
    is_knockout: bool = False
    
    # Historical H2H
    h2h_matches: List[Match] = None
    
    # Market odds
    market_odds_home: Optional[float] = None  # American odds
    market_odds_draw: Optional[float] = None
    market_odds_away: Optional[float] = None
    
    def __post_init__(self):
        if self.team_a_recent_matches is None:
            self.team_a_recent_matches = []
        if self.team_b_recent_matches is None:
            self.team_b_recent_matches = []
        if self.team_a_injuries is None:
            self.team_a_injuries = []
        if self.team_b_injuries is None:
            self.team_b_injuries = []
        if self.h2h_matches is None:
            self.h2h_matches = []
    
    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        def serialize(obj):
            if isinstance(obj, date):
                return obj.isoformat()
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, (Player, Match)):
                return obj.__dict__
            if hasattr(obj, '__dict__'):
                return {k: serialize(v) for k, v in obj.__dict__.items()}
            return obj
        
        return serialize(self)


@dataclass
class FeatureVector:
    """Normalized features ready for modeling."""
    elo_diff: float
    home_advantage: float
    team_a_attack_strength: float
    team_a_defense_strength: float
    team_b_attack_strength: float
    team_b_defense_strength: float
    form_diff: float
    h2h_bias: float
    rest_diff: int
    data_completeness: float  # 0-1, fraction of fields populated
    is_knockout: bool = False
    is_neutral_venue: bool = False
    # Backwards-compatible alias expected by some modules
    is_neutral: bool = False
    
    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        # Keep both naming styles in the serialized dict for compatibility
        d = self.__dict__.copy()
        d.setdefault("is_neutral_venue", d.get("is_neutral", False))
        d.setdefault("is_neutral", d.get("is_neutral_venue", False))
        return d

    def __post_init__(self):
        # Ensure the alias is synchronized
        if self.is_neutral and not self.is_neutral_venue:
            self.is_neutral_venue = True
        if self.is_neutral_venue and not self.is_neutral:
            self.is_neutral = True


@dataclass
class PredictionResult:
    """Output from statistical model."""
    p_home_win: float
    p_draw: float
    p_away_win: float
    expected_score_home: float
    expected_score_away: float
    most_likely_scores: List[Tuple[int, int, float]]  # [(home_goals, away_goals, prob), ...]
    data_completeness: float
    confidence_label: str  # "Low" / "Medium" / "High"
    confidence_pct: float = 0.0  # 0-100, how decisive the 1X2 prediction is
    model_name: str = "calibrated_poisson"
    # Baseline (Elo-only) expected goals before factor adjustments, plus the
    # applied multipliers and a per-factor breakdown for transparency.
    expected_score_home_base: Optional[float] = None
    expected_score_away_base: Optional[float] = None
    mu_home_mult: float = 1.0
    mu_away_mult: float = 1.0
    factor_breakdown: Optional[List[dict]] = None
    # Effective-rating blend (Elo + squad value) and market-odds blend info.
    home_elo_raw: Optional[float] = None
    away_elo_raw: Optional[float] = None
    home_elo_eff: Optional[float] = None
    away_elo_eff: Optional[float] = None
    squad_value_home: Optional[dict] = None
    squad_value_away: Optional[dict] = None
    market_probs: Optional[dict] = None
    market_blend_k: float = 0.0
    p_home_model: Optional[float] = None
    p_draw_model: Optional[float] = None
    p_away_model: Optional[float] = None
    p_home_value: Optional[float] = None
    p_draw_value: Optional[float] = None
    p_away_value: Optional[float] = None
    pick_outcome_key: Optional[str] = None
    pick_reason: str = "model"
    # Integer score prediction (Dixon-Coles matrix mode — the exact scoreline).
    pred_score_home: int = 0
    pred_score_away: int = 0
    used_profile: bool = False
    toss_up: bool = False
    elo_dr: Optional[float] = None
    unavailable_home: Optional[List[str]] = None
    unavailable_away: Optional[List[str]] = None
    match_stats: Optional[Any] = None  # MatchStatsEstimate
    score_matrix: Optional[Any] = None
    market_lines: Optional[dict] = None
    betting_analysis: Optional[Any] = None
    
    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return {
            'p_home_win': self.p_home_win,
            'p_draw': self.p_draw,
            'p_away_win': self.p_away_win,
            'expected_score_home': self.expected_score_home,
            'expected_score_away': self.expected_score_away,
            'expected_score_home_base': self.expected_score_home_base,
            'expected_score_away_base': self.expected_score_away_base,
            'mu_home_mult': self.mu_home_mult,
            'mu_away_mult': self.mu_away_mult,
            'factor_breakdown': self.factor_breakdown,
            'most_likely_scores': self.most_likely_scores,
            'data_completeness': self.data_completeness,
            'confidence_label': self.confidence_label,
            'confidence_pct': self.confidence_pct,
            'model_name': self.model_name,
            'match_stats': self.match_stats.to_dict() if self.match_stats else None,
        }
