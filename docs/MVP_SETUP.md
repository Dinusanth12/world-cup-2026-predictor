# MVP Setup Guide: Minimal Data + No LLM Required

## Quick Answer: Do I Need an LLM?

**Short answer: NO, not for prediction or odds calculation.**

- ✅ **Use calculation** for: Probabilities → Odds conversion, Calibration, Backtesting
- ✅ **Use LLM only if you want** a human-readable narrative (optional, Phase 6)
- ❌ **NEVER use LLM for**: Probability generation, Odds calculation, Model predictions

---

## Odds Calculation (100% Python, No API)

Your model outputs probabilities:
```python
p_home_win = 0.48
p_draw = 0.22
p_away_win = 0.30
```

Convert to odds with `odds_utils.py`:
```python
from odds_utils import probability_to_american_odds, probability_to_decimal_odds

# American odds (what you see on DraftKings, FanDuel, BetMGM)
home_odds = probability_to_american_odds(0.48)  # -115

# Decimal odds (what you see on Betfair, European books)
home_odds = probability_to_decimal_odds(0.48)   # 2.08

# Compare against market
market_home = -110
market_prob = american_odds_to_probability(market_home)  # 0.524
```

That's it. No LLM needed.

---

## Minimal Free Data Sources (MVP)

| Source | Purpose | Cost | Auth? | Notes |
|--------|---------|------|-------|-------|
| **football-data.org** | Matches, fixtures, standings | Free tier: 10 req/min | Token (free) | Best for national teams |
| **ClubElo** | Club Elo ratings | Free | None | Auto-scrape or download CSV |
| **World Football Elo** | National team Elo | Free | None | Auto-scrape HTML |
| **Transfermarkt** | Injury news | Free | None | Scrape with 2-5s delays |
| **API-Football** | (Optional) Everything | Free: 10 req/day | Key (free tier) | Better coverage, but limited |
| **The Odds API** | (Optional) Historical odds | Free: 100 req/mo | Key (free tier) | ONLY for backtesting, not features |

---

## Setup (5 minutes)

### 1. Register for Free Tokens

```bash
# Get football-data.org token (needed)
# https://www.football-data.org/client/register
# Free tier gives you 10 requests/min

# Get API-Football key (optional, free tier: 10 req/day)
# https://www.api-sports.io/ → Sign up → Free tier

# Get The Odds API key (optional, free tier: 100 req/month)
# https://the-odds-api.com/ → Sign up → Free tier
```

### 2. Set environment variables

```bash
# Copy template
cp .env.example .env

# Edit .env with your tokens (only FOOTBALL_DATA_TOKEN is required)
```

### 3. Install dependencies

```bash
pip install -e .
```

### 4. Run MVP

```python
from main import predict

# No API keys needed (defaults to free sources)
result = predict("USA", "Paraguay")

print(result["prediction"].p_home_win)  # 0.45
```

---

## What NOT to Do

❌ **Use LLM to generate probabilities**
- LLM can't do math, hallucinate confidence, create circular logic
- Your model already outputs probabilities!

❌ **Use market odds as model features**
- Circular logic: model becomes "mimic the market"
- Use odds ONLY for calibration/backtesting

❌ **Pay for APIs when free tiers exist**
- All sources have free tiers for MVP
- Scale to paid tiers once you prove the model works

❌ **Scrape without delays**
- Transfermarkt will block you
- Use 2-5 second delays between requests

---

## What TO Do

✅ **Calculate odds from probabilities** (see `odds_utils.py`)
```python
from odds_utils import probability_to_american_odds

odds = probability_to_american_odds(0.48)  # One line!
```

✅ **Compare against market for calibration** (see `backtest/calibration.py`)
```python
from backtest import Calibration

brier = Calibration.brier_score(model_preds, market_preds)
calibration_curve = Calibration.calibration_curve(model_preds)
```

✅ **Output pure JSON** (needs no LLM)
```json
{
  "probabilities": {"home_win": 0.48, "draw": 0.22, "away_win": 0.30},
  "odds_american": {"home_win": -115, "draw": 260, "away_win": 310},
  "expected_score": {"home": 1.65, "away": 1.15},
  "confidence": "Medium"
}
```

✅ **Add LLM LATER** (Phase 6, optional)
- If you want human-readable narrative, add LLM then
- LLM should only read the JSON, not modify it
- Example prompt: "Summarize this match prediction for a non-technical user"

---

## MVP Feature Set

### ✓ Working Now (Phase 1)
- [x] Data ingestion (results, Elo) with caching
- [x] Feature engineering (Elo diff, form, squad adjustments)
- [x] Dixon-Coles + Elo models
- [x] Ensemble predictions
- [x] Odds calculation (no LLM!)
- [x] Calibration metrics (Brier score, log loss)
- [x] JSON output (no LLM needed)

### ⏳ Not Critical for MVP
- [ ] xG stats (nice to have, not needed for MVP)
- [ ] Injury data (currently mocked)
- [ ] Walk-forward backtesting (can validate on fixed window first)
- [ ] LLM narrative layer (output JSON instead)

---

## Example Output (No LLM)

```python
from main import predict
from odds_utils import probability_to_american_odds, probability_to_decimal_odds

result = predict("USA", "Paraguay")
pred = result["prediction"]

print(f"Probabilities: {pred.p_home_win:.1%} / {pred.p_draw:.1%} / {pred.p_away_win:.1%}")

print("American Odds:")
print(f"  Home: {probability_to_american_odds(pred.p_home_win):+.0f}")
print(f"  Draw: {probability_to_american_odds(pred.p_draw):+.0f}")
print(f"  Away: {probability_to_american_odds(pred.p_away_win):+.0f}")

print("Decimal Odds:")
print(f"  Home: {probability_to_decimal_odds(pred.p_home_win):.2f}")
print(f"  Draw: {probability_to_decimal_odds(pred.p_draw):.2f}")
print(f"  Away: {probability_to_decimal_odds(pred.p_away_win):.2f}")

print(f"Confidence: {pred.confidence_label}")
print(f"Expected Score: {pred.expected_score_home:.2f} - {pred.expected_score_away:.2f}")
```

---

## Next Steps

1. **Get FOOTBALL_DATA_TOKEN** from https://www.football-data.org/client/register
2. **Set in .env**: `FOOTBALL_DATA_TOKEN=xxx`
3. **Run**: `python main.py`
4. **Output**: Pure JSON (no LLM, no API calls to OpenAI)
5. **Later**: Add LLM if you want narrative (Phase 6)

---

## Data Flow (MVP Version)

```
User Input (team_a, team_b)
    ↓
Fetch from free APIs (football-data.org, ClubElo, World Elo)
    ↓
Build features (Elo diff, form, squad adjustments)
    ↓
Run statistical models (Dixon-Coles, Elo logistic)
    ↓
Ensemble predictions (combine model outputs)
    ↓
Calculate odds from probabilities ✓ (NO LLM)
    ↓
Output JSON with all metrics
    ↓
Optional: Send JSON to LLM for narrative (Phase 6)
```

See `odds_example.py` for full working example.

---

## FAQ

**Q: Do I need an LLM?**
A: No. Your model outputs probabilities → convert to odds → done. LLM is optional, for narrative only.

**Q: How do I calculate odds?**
A: See `odds_utils.py`. It's one function call: `probability_to_american_odds(0.48)` → `-115`.

**Q: Which API should I use?**
A: **football-data.org** (free, 10 req/min). Fallback to **API-Football** if needed (free: 10 req/day).

**Q: Can I use market odds as features?**
A: No! That's circular. Use them for calibration/backtesting only.

**Q: Do I need The Odds API?**
A: No for MVP. Optional if you want to backtest against real historical market odds.

**Q: When should I add LLM?**
A: Phase 6, if at all. Start with JSON output. LLM is nice-to-have for interpretability.

---

**Status**: Phase 1 Complete ✓ (2026-06-12)
**API Keys Required**: 1 (FOOTBALL_DATA_TOKEN, free)
**Cost**: $0
**LLM Required**: No
