"""
Example: Computing Odds from Model Probabilities (NO LLM NEEDED)

This shows how to convert your model's probability output to betting odds
that you can compare against market odds. No LLM required!
"""

import sys
sys.path.insert(0, '.')

from odds_utils import (
    probability_to_american_odds,
    probability_to_decimal_odds,
    american_odds_to_probability,
    compute_book_margin,
)


def example_model_output_to_odds():
    """
    Your model predicts these probabilities:
    """
    p_home_win = 0.48
    p_draw = 0.22
    p_away_win = 0.30
    
    print("=== MODEL PREDICTIONS ===")
    print(f"Home win:  {p_home_win:.1%}")
    print(f"Draw:      {p_draw:.1%}")
    print(f"Away win:  {p_away_win:.1%}")
    print(f"Total:     {p_home_win + p_draw + p_away_win:.1%} (should be 100%)")
    
    print("\n=== CONVERT TO AMERICAN ODDS (for comparison/display) ===")
    home_odds_american = probability_to_american_odds(p_home_win)
    draw_odds_american = probability_to_american_odds(p_draw)
    away_odds_american = probability_to_american_odds(p_away_win)
    
    print(f"Home win:  {home_odds_american:+.0f} (bet $100 to win ${100 if home_odds_american < 0 else home_odds_american/100*100:.0f})")
    print(f"Draw:      {draw_odds_american:+.0f}")
    print(f"Away win:  {away_odds_american:+.0f}")
    
    print("\n=== CONVERT TO DECIMAL ODDS (for European comparison) ===")
    home_odds_decimal = probability_to_decimal_odds(p_home_win)
    draw_odds_decimal = probability_to_decimal_odds(p_draw)
    away_odds_decimal = probability_to_decimal_odds(p_away_win)
    
    print(f"Home win:  {home_odds_decimal:.2f} (bet €1 to win €{home_odds_decimal:.2f})")
    print(f"Draw:      {draw_odds_decimal:.2f}")
    print(f"Away win:  {away_odds_decimal:.2f}")
    
    print("\n=== NOW COMPARE AGAINST MARKET ODDS ===")
    print("Suppose you scrape betting market and find:")
    market_home_american = -110  # This is what you'd see on DraftKings/BetMGM/etc
    market_draw_american = 240
    market_away_american = 290
    
    market_home_prob = american_odds_to_probability(market_home_american)
    market_draw_prob = american_odds_to_probability(market_draw_american)
    market_away_prob = american_odds_to_probability(market_away_american)
    
    print(f"\nMarket odds:        {market_home_american:+.0f} / {market_draw_american:+.0f} / {market_away_american:+.0f}")
    print(f"Market implied:     {market_home_prob:.1%} / {market_draw_prob:.1%} / {market_away_prob:.1%}")
    print(f"Total (with margin):{market_home_prob + market_draw_prob + market_away_prob:.1%}")
    
    margin = compute_book_margin(market_home_american, market_draw_american, market_away_american)
    print(f"\nBook margin: {margin:.1%} (this is how the book makes money)")
    
    print("\n=== COMPARISON ===")
    print(f"Model thinks home win:  {p_home_win:.1%}")
    print(f"Market thinks home win: {market_home_prob:.1%}")
    
    if p_home_win > market_home_prob:
        diff_pct = (p_home_win - market_home_prob) / market_home_prob * 100
        print(f"✓ Model thinks HOME is {diff_pct:.0f}% better than market")
        print(f"  (Potential value bet, but remember: market is usually right!)")
    else:
        diff_pct = (market_home_prob - p_home_win) / p_home_win * 100
        print(f"✗ Market thinks HOME is {diff_pct:.0f}% better than model")
        print(f"  (Market correctly prices it, or we're missing something)")


def example_no_llm_output():
    """
    Show how to output prediction as pure JSON (no LLM needed).
    """
    print("\n\n=== PURE JSON OUTPUT (NO LLM NEEDED) ===")
    
    prediction = {
        "match": {
            "home_team": "USA",
            "away_team": "Paraguay",
            "date": "2026-06-12",
        },
        "probabilities": {
            "home_win": 0.48,
            "draw": 0.22,
            "away_win": 0.30,
        },
        "odds": {
            "american": {
                "home_win": -115,
                "draw": 260,
                "away_win": 310,
            },
            "decimal": {
                "home_win": 1.87,
                "draw": 4.00,
                "away_win": 3.22,
            },
        },
        "expected_score": {
            "home": 1.65,
            "away": 1.15,
        },
        "most_likely_scores": [
            {"home": 1, "away": 0, "probability": 0.22},
            {"home": 1, "away": 1, "probability": 0.15},
            {"home": 2, "away": 0, "probability": 0.14},
        ],
        "confidence": {
            "label": "Medium",
            "data_completeness": 0.75,
            "model_agreement": 0.82,
        },
        "features": {
            "elo_diff": 120,
            "home_advantage": 80,
            "team_a_attack_strength": 1.35,
            "team_a_defense_strength": 0.95,
            "form_diff": 0.15,
        },
    }
    
    import json
    print(json.dumps(prediction, indent=2))
    
    print("\n✓ This JSON output is sufficient! No LLM needed.")
    print("  If you want human-readable narrative, THEN use LLM.")
    print("  But prediction itself is pure stats + calculation.")


if __name__ == "__main__":
    example_model_output_to_odds()
    example_no_llm_output()
