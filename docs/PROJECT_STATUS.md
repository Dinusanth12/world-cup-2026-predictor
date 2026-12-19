# Project Status: Phase 1 Complete

## What's Built ✓

### Core Infrastructure
- ✅ **types.py** — Data structures (MatchContext, FeatureVector, PredictionResult)
- ✅ **utils.py** — Config loading, utilities, logging setup
- ✅ **cache.py** — SQLite-based caching layer with TTLs
- ✅ **odds_utils.py** — Probability ↔ Odds conversion (NO LLM)
- ✅ **config.yaml** — Centralized configuration (all APIs, parameters)
- ✅ **pyproject.toml** — Python dependencies

### Data Ingestion (Stage 1)
- ✅ **ingestion/base.py** — Abstract DataFetcher base class
- ✅ **ingestion/results.py** — RecentResultsFetcher (API-Football)
- ✅ **ingestion/elo.py** — EloRatingFetcher (ClubElo + World Elo)
- ✅ **ingestion/xg.py** — Placeholder for XG stats (Phase 2)
- ✅ **ingestion/injuries.py** — Placeholder for injury data (Phase 2)
- ✅ **ingestion/odds.py** — Placeholder for market odds (Phase 2)
- ✅ **ingestion/context.py** — Placeholder for venue/rest data (Phase 2)

### Feature Engineering (Stage 2)
- ✅ **features/elo.py** — Elo differential + home advantage
- ✅ **features/form.py** — Rolling attack/defense strength (exponential weighting)
- ✅ **features/squad.py** — Squad adjustment for injuries (multiplicative)
- ✅ **features/context.py** — Rest, altitude, neutral venue features
- ✅ **features/pipeline.py** — Orchestration of all features → FeatureVector

### Statistical Models (Stage 3)
- ✅ **models/dixon_coles.py** — Poisson-based model (fits parameters, predicts scores)
- ✅ **models/elo_logistic.py** — Elo-based baseline (robust, simple)
- ✅ **models/ensemble.py** — Weighted ensemble (combines DC + Elo)

### Calibration & Backtesting (Stage 4)
- ✅ **backtest/calibration.py** — Brier score, log loss, calibration curves
- ✅ **Comparison vs market** — Compare model vs market odds (no circularity)

### Entry Point
- ✅ **main.py** — `predict(team_a, team_b, match_date)` → PredictionResult

### Documentation
- ✅ **README.md** — Full system architecture & honest framing
- ✅ **DATA_SOURCES.md** — Complete guide to free/freemium APIs (no cost!)
- ✅ **MVP_SETUP.md** — Quick start guide (5-minute setup)
- ✅ **.env.example** — Template for API keys (only 1 required)

### Examples
- ✅ **examples/odds_example.py** — Shows probability → odds conversion (NO LLM)

---

## What's NOT Built (Can Skip for MVP)

- ❌ xG statistics fetcher (nice-to-have)
- ❌ Injury news fetcher (can mock injuries = 0)
- ❌ Market odds fetcher (can calibrate against backtest data)
- ❌ Walk-forward backtesting (can validate on fixed window first)
- ❌ LLM interpretation layer (output JSON instead)
- ❌ Full unit tests (prioritize over LLM)

---

## Key Design Decisions

### ✓ NO LLM for Prediction
- LLM cannot do math → calculation only (see odds_utils.py)
- Model outputs probability → convert to odds with function
- This is the honest, reproducible approach

### ✓ Odds Calculated, Not Fetched
- Your model: p_home = 0.48 → American odds = -115 (one line!)
- No need for The Odds API as a feature (circular)
- Use The Odds API ONLY for backtesting comparison

### ✓ Free Data Sources
- football-data.org (10 req/min, free tier)
- ClubElo (free, no auth)
- World Football Elo (free, no auth)
- No paid APIs needed for MVP

### ✓ SQLite Caching
- All API responses cached by default
- Respects TTLs (results: 6h, Elo: 24h)
- Graceful fallback to cache on API failure

### ✓ Modular & Testable
- Each stage (ingestion, features, models) is independent
- Feature pipeline is deterministic (no lookahead bias)
- Models can be evaluated separately

---

## Current MVP Capabilities

```python
from main import predict

# Works now (Phase 1)
result = predict("USA", "Paraguay")

if result["status"] == "success":
    pred = result["prediction"]
    print(f"Home win: {pred.p_home_win:.1%}")
    print(f"Draw: {pred.p_draw:.1%}")
    print(f"Away win: {pred.p_away_win:.1%}")
    print(f"Confidence: {pred.confidence_label}")
    print(f"Expected: {pred.expected_score_home:.1f} - {pred.expected_score_away:.1f}")
else:
    print(f"Error: {result['error']}")

# Convert to odds (NO LLM!)
from odds_utils import probability_to_american_odds
home_odds = probability_to_american_odds(pred.p_home_win)
print(f"Home odds: {home_odds:+.0f}")
```

---

## Next Steps (Prioritized)

### Phase 2: Data Quality (2-3 hours)
1. [ ] Add xG fetcher (Understat or FBref)
2. [ ] Add real injury data (Transfermarkt scraping)
3. [ ] Add venue/rest calculation (match date parsing)
4. [ ] Test against real matches (last 100 games)

### Phase 3: Validation (2-3 hours)
1. [ ] Implement walk-forward backtesting
2. [ ] Generate calibration curve
3. [ ] Compare Brier score: model vs market vs naive baseline
4. [ ] Document performance metrics

### Phase 4: Polish (1-2 hours)
1. [ ] Unit tests for feature pipeline
2. [ ] Documentation of each module
3. [ ] Example notebook (Jupyter)
4. [ ] Performance profiling

### Phase 5: LLM (Optional, 1 hour)
1. [ ] Add LLM interpretation layer (reads JSON, outputs narrative)
2. [ ] System prompt emphasizing caveats
3. [ ] Examples of interpretation

### Phase 6: Deployment (Depends on environment)
1. [ ] API endpoint (FastAPI)
2. [ ] Web interface (Streamlit)
3. [ ] Scheduled backtesting
4. [ ] Monitoring/alerts

---

## File Structure

```
fifa-prediction/
├── README.md                      ✓ Full architecture
├── MVP_SETUP.md                   ✓ Quick start (5 min)
├── DATA_SOURCES.md                ✓ API guide (free tier)
├── config.yaml                    ✓ Configuration
├── pyproject.toml                 ✓ Dependencies
├── .env.example                   ✓ Key template
├── .gitignore                     ✓ Git config
│
├── types.py                       ✓ Data structures
├── utils.py                       ✓ Utilities
├── cache.py                       ✓ SQLite cache
├── odds_utils.py                  ✓ Probability ↔ Odds (NO LLM)
├── main.py                        ✓ Entry point
│
├── ingestion/                     ✓ Stage 1
│   ├── __init__.py
│   ├── base.py
│   ├── results.py                 ✓ Real
│   ├── elo.py                     ✓ Real
│   ├── xg.py                      ⏳ Placeholder
│   ├── injuries.py                ⏳ Placeholder
│   ├── odds.py                    ⏳ Placeholder
│   └── context.py                 ⏳ Placeholder
│
├── features/                      ✓ Stage 2
│   ├── __init__.py
│   ├── elo.py                     ✓ Real
│   ├── form.py                    ✓ Real
│   ├── squad.py                   ✓ Real
│   ├── context.py                 ✓ Real
│   └── pipeline.py                ✓ Real
│
├── models/                        ✓ Stage 3
│   ├── __init__.py
│   ├── dixon_coles.py             ✓ Real
│   ├── elo_logistic.py            ✓ Real
│   └── ensemble.py                ✓ Real
│
├── backtest/                      ✓ Stage 4
│   ├── __init__.py
│   ├── calibration.py             ✓ Real
│   ├── walk_forward.py            ⏳ Placeholder
│   └── reports/                   📁 (generated)
│
├── llm/                           ⏳ Stage 5
│   └── __init__.py
│
├── cache/                         📁 SQLite storage
│   └── fifa_prediction.db
│
├── examples/                      ✓ Demos
│   ├── __init__.py
│   └── odds_example.py            ✓ Shows NO LLM needed
│
└── tests/                         ⏳ Unit tests
    ├── __init__.py
    ├── test_features.py
    ├── test_models.py
    └── test_no_lookahead.py
```

Legend:
- ✓ Complete & working
- ⏳ Placeholder (easy to add)
- 📁 Directory
- ❌ Not needed for MVP

---

## How to Extend

### Add a new data source
1. Create `ingestion/new_source.py`
2. Inherit from `DataFetcher`
3. Implement `fetch(team: str, **kwargs) -> Dict`
4. Call `self.fetch_cached()` in main ingestion

### Add a new feature
1. Create function in `features/new_feature.py`
2. Call from `features/pipeline.py` in `build_feature_vector()`
3. Add to `FeatureVector` dataclass

### Add a new model
1. Create `models/new_model.py`
2. Inherit from model interface (fit, predict methods)
3. Add to ensemble in `models/ensemble.py`

### Add calibration metric
1. Add method to `backtest/calibration.py`
2. Call from `main.py` or backtesting loop

---

## Known Limitations (Phase 1)

1. **No xG data** — Using goals as proxy (will improve in Phase 2)
2. **Injuries mocked** — Currently returns empty list (will add Transfermarkt in Phase 2)
3. **Rest days hardcoded** — Currently set to 4 (will compute from match dates in Phase 2)
4. **Single fit** — Model fitted once per session (will implement walk-forward in Phase 3)
5. **No historical backtesting** — Can validate on recent matches but not walk-forward (Phase 3)
6. **No LLM** — Outputs pure JSON (add if wanted in Phase 5)

---

## What to Do Right Now

```bash
# 1. Clone and setup
cd fifa_games

# 2. Get one free API token (5 minutes)
# Register at https://www.football-data.org/client/register
# Copy token to .env

# 3. Run MVP
python main.py

# 4. See JSON output with probabilities, odds, confidence
# (No LLM, no paid APIs, no complex setup)

# 5. Run example
python examples/odds_example.py
# Shows: probability → American odds → decimal odds → market comparison
```

---

**Last Updated**: 2026-06-12  
**Status**: Phase 1 ✓ Complete  
**Ready for**: MVP deployment, real backtesting, data quality improvements
**Cost**: $0 (free tier APIs only)  
**LLM Requirement**: Optional (narrative layer only)
