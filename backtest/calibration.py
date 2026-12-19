"""Backtest and calibration modules."""

import logging
from typing import List, Dict, Tuple
import numpy as np
from domain_types import PredictionResult

logger = logging.getLogger(__name__)


class Calibration:
    """Calibration utilities for evaluating prediction quality."""
    
    @staticmethod
    def brier_score(predictions: List[Tuple[Dict, str]]) -> float:
        """
        Compute mean Brier score across predictions.
        
        Args:
            predictions: List of (pred_dict, outcome_str) tuples
                pred_dict: {"p_home_win": 0.45, "p_draw": 0.25, "p_away_win": 0.30}
                outcome_str: "home_win", "draw", "away_win"
        
        Returns:
            Mean Brier score (0 = perfect, 2 = worst)
        """
        if not predictions:
            return 0.0
        
        scores = []
        for pred_dict, outcome in predictions:
            p_home = pred_dict.get("p_home_win", 0)
            p_draw = pred_dict.get("p_draw", 0)
            p_away = pred_dict.get("p_away_win", 0)
            
            # Ensure outcome is standardized
            outcome = outcome.lower().strip()
            if outcome in ["home_win", "win", "w", "1"]:
                target = (1, 0, 0)
            elif outcome in ["draw", "d", "x"]:
                target = (0, 1, 0)
            elif outcome in ["away_win", "loss", "l", "0"]:
                target = (0, 0, 1)
            else:
                logger.warning(f"Unknown outcome: {outcome}")
                continue
            
            bs = (p_home - target[0]) ** 2 + (p_draw - target[1]) ** 2 + (p_away - target[2]) ** 2
            scores.append(bs)
        
        return np.mean(scores) if scores else 0.0
    
    @staticmethod
    def log_loss(predictions: List[Tuple[Dict, str]], epsilon: float = 1e-15) -> float:
        """
        Compute mean log loss (cross-entropy).
        
        Lower is better. Perfect prediction = 0, worst = infinity.
        """
        if not predictions:
            return 0.0
        
        losses = []
        for pred_dict, outcome in predictions:
            p_home = max(epsilon, min(1 - epsilon, pred_dict.get("p_home_win", 0)))
            p_draw = max(epsilon, min(1 - epsilon, pred_dict.get("p_draw", 0)))
            p_away = max(epsilon, min(1 - epsilon, pred_dict.get("p_away_win", 0)))
            
            outcome = outcome.lower().strip()
            if outcome in ["home_win", "win", "w", "1"]:
                loss = -np.log(p_home)
            elif outcome in ["draw", "d", "x"]:
                loss = -np.log(p_draw)
            elif outcome in ["away_win", "loss", "l", "0"]:
                loss = -np.log(p_away)
            else:
                continue
            
            losses.append(loss)
        
        return np.mean(losses) if losses else 0.0
    
    @staticmethod
    def reliability_diagram(predictions: List[Tuple[Dict, str]], n_bins: int = 10) -> Dict:
        """
        Compute reliability diagram (calibration curve): bin predictions, check if actual accuracy matches confidence.
        
        Perfect calibration: if we predict 70% confidence, those predictions should be correct 70% of the time.
        
        Returns:
            {
                "bins": [
                    {"bin_center": 0.05, "n_predictions": 100, "actual_accuracy": 0.08},
                    ...
                ]
            }
        """
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bins = []
        
        for i in range(n_bins):
            bin_min = bin_edges[i]
            bin_max = bin_edges[i + 1]
            bin_center = (bin_min + bin_max) / 2
            
            # Predictions in this bin
            bin_preds = []
            for pred_dict, outcome in predictions:
                # Get max probability
                max_prob = max(
                    pred_dict.get("p_home_win", 0),
                    pred_dict.get("p_draw", 0),
                    pred_dict.get("p_away_win", 0),
                )
                
                if bin_min <= max_prob < bin_max or (i == n_bins - 1 and max_prob == 1.0):
                    bin_preds.append((pred_dict, outcome))
            
            if bin_preds:
                n = len(bin_preds)
                # Calculate actual accuracy (fraction correct)
                correct = 0
                for pred_dict, outcome in bin_preds:
                    outcome = outcome.lower().strip()
                    if outcome in ["home_win", "win", "w", "1"]:
                        if pred_dict.get("p_home_win", 0) >= max(
                            pred_dict.get("p_draw", 0),
                            pred_dict.get("p_away_win", 0)
                        ):
                            correct += 1
                    elif outcome in ["draw", "d", "x"]:
                        if pred_dict.get("p_draw", 0) >= max(
                            pred_dict.get("p_home_win", 0),
                            pred_dict.get("p_away_win", 0)
                        ):
                            correct += 1
                    elif outcome in ["away_win", "loss", "l", "0"]:
                        if pred_dict.get("p_away_win", 0) >= max(
                            pred_dict.get("p_home_win", 0),
                            pred_dict.get("p_draw", 0)
                        ):
                            correct += 1
                
                actual_accuracy = correct / n if n > 0 else 0.0
                bins.append({
                    "bin_center": bin_center,
                    "expected_accuracy": bin_center,
                    "actual_accuracy": actual_accuracy,
                    "n_predictions": n,
                })
        
        return {"bins": bins}
    
    @staticmethod
    def compare_vs_market(
        predictions: List[Tuple[PredictionResult, str]],
        market_odds: List[Tuple[Dict, str]],
    ) -> Dict:
        """
        Compare model predictions vs market odds.
        
        Args:
            predictions: List of (PredictionResult, outcome) tuples
            market_odds: List of (market_odds_dict, outcome) tuples
                market_odds_dict: {"p_home": 0.42, "p_draw": 0.27, "p_away": 0.31}
        
        Returns:
            {
                "model": {"brier": 0.15, "log_loss": 0.42},
                "market": {"brier": 0.18, "log_loss": 0.45},
                "comparison": "Model slightly better"
            }
        """
        # Convert PredictionResult to dict if needed
        model_preds = []
        for item in predictions:
            if isinstance(item, tuple):
                pred, outcome = item
            else:
                pred, outcome = item, None
            
            if isinstance(pred, PredictionResult):
                pred_dict = {
                    "p_home_win": pred.p_home_win,
                    "p_draw": pred.p_draw,
                    "p_away_win": pred.p_away_win,
                }
            else:
                pred_dict = pred
            
            model_preds.append((pred_dict, outcome))
        
        model_brier = Calibration.brier_score(model_preds)
        model_log_loss = Calibration.log_loss(model_preds)
        
        market_brier = Calibration.brier_score(market_odds)
        market_log_loss = Calibration.log_loss(market_odds)
        
        # Comparison
        if model_brier < market_brier:
            comparison = f"✓ Model better (Brier: {model_brier:.3f} vs {market_brier:.3f})"
        elif model_brier > market_brier * 1.05:
            comparison = f"✗ Market better (Brier: {model_brier:.3f} vs {market_brier:.3f})"
        else:
            comparison = "≈ Comparable performance"
        
        return {
            "model": {
                "brier": model_brier,
                "log_loss": model_log_loss,
            },
            "market": {
                "brier": market_brier,
                "log_loss": market_log_loss,
            },
            "comparison": comparison,
        }


# Example usage
if __name__ == "__main__":
    # Simulate some predictions
    predictions = [
        ({"p_home_win": 0.45, "p_draw": 0.25, "p_away_win": 0.30}, "home_win"),
        ({"p_home_win": 0.40, "p_draw": 0.30, "p_away_win": 0.30}, "draw"),
        ({"p_home_win": 0.35, "p_draw": 0.25, "p_away_win": 0.40}, "away_win"),
    ]
    
    print(f"Brier Score: {Calibration.brier_score(predictions):.3f}")
    print(f"Log Loss: {Calibration.log_loss(predictions):.3f}")
