# Dynamic FIFA Match Prediction System

[![ci](https://github.com/Dinusanth12/world-cup-2026-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Dinusanth12/world-cup-2026-predictor/actions/workflows/ci.yml)

A quant-style match outcome prediction pipeline for international football (soccer) matches. This system combines statistical models (Dixon-Coles Poisson regression, Elo ratings, Bradley-Terry) with feature engineering and LLM-based interpretation to produce well-calibrated, honest match predictions.

## How it did at the 2026 World Cup

The tournament is over, so the model can be marked against what happened. Over 100 of the 104
matches (the data snapshot ends before the semi-finals):

| | Log loss | Brier | RPS | Accuracy |
|---|---|---|---|---|
| This model | 0.757 | 0.446 | 0.133 | 67.0% |
| Walk-forward Elo baseline | 0.851 | 0.497 | 0.157 | 64.0% |
| Even odds | 1.099 | 0.667 | 0.238 | 48.0% |

Lower is better except accuracy. The Elo baseline only ever sees earlier matches, so it is the
honest yardstick; the model's settings were partly fitted on tournament games, so read its line
as a best case. The full write-up, with group stage against knockouts, calibration, the biggest
surprises and those caveats in detail, is in [docs/SCORECARD_2026.md](docs/SCORECARD_2026.md).
Rebuild it with `python -m backtest.scorecard`.

## Honest Framing

**This is a decision-support and learning tool, not a system that beats bookmaker markets.** Closing odds from major books already price in nearly all public information; our realistic target is a well-calibrated model that's competitive with (not reliably better than) the market, with transparent backtesting to prove it.

### Key Limitations
- Closing market odds reflect enormous aggregated information and money; consistently beating them is extremely difficult
- The model captures statistical tendencies, not in-game randomness (red cards, individual errors, weather)
- National team data is sparser than club football — fewer matches per year means wider confidence intervals
- All accuracy claims are backed by calibration curves and Brier scores

## Quick Start

### Setup
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e .
pip install -e ".[dev]"  # for development

# Configure API keys
cp .env.example .env
# Edit .env with your API keys
```

### Usage
```python
from main import predict

# Predict a match between team A and team B (uses next scheduled fixture by default)
summary = predict(team_a="USA", team_b="Paraguay")
print(summary)

# Or specify a particular date
from datetime import date
summary = predict(team_a="USA", team_b="Paraguay", match_date=date(2026, 6, 12))
```

## System Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌───────────────────┐    ┌─────────────┐    ┌──────────────┐
│  User Input │ -> │  Data Ingestion   │ -> │ Feature Engineering│ -> │ Stat Models │ -> │  LLM Layer   │
│ team_a/team_b│    │  (APIs, scrapers) │    │ (rolling stats,    │    │ (Poisson /  │    │ (narrative,  │
│             │    │                   │    │  Elo, xG, etc.)    │    │  Elo/BT,    │    │  caveats,    │
│             │    │                   │    │                    │    │  ensemble)  │    │  confidence) │
└─────────────┘    └──────────────────┘    └───────────────────┘    └─────────────┘    └──────────────┘
                            │                                                  │
                            v                                                  v
                    ┌──────────────┐                                  ┌──────────────┐
                    │  Data Cache /  │                                  │  Backtest &   │
                    │  Local DB      │                                  │  Calibration  │
                    │  (SQLite)      │                                  │  Engine       │
                    └──────────────┘                                  └──────────────┘
```

## Project Structure

```
fifa-prediction/
├── README.md                           # This file
├── config.yaml                         # Configuration (API keys, hyperparameters)
├── pyproject.toml                      # Python project metadata
├── main.py                             # Entry point
├── ingestion/                          # Stage 1: Data fetching & caching
│   ├── __init__.py
│   ├── base.py                         # Abstract DataFetcher class
│   ├── cache.py                        # SQLite cache layer
│   ├── results.py                      # Recent match results fetcher
│   ├── elo.py                          # Elo ratings fetcher
│   ├── xg.py                           # Expected goals fetcher
│   ├── injuries.py                     # Injury news fetcher
│   ├── odds.py                         # Market odds fetcher
│   └── context.py                      # Venue, rest days, etc.
├── features/                           # Stage 2: Feature engineering
│   ├── __init__.py
│   ├── elo.py                          # Elo differential features
│   ├── form.py                         # Rolling xG/attack/defense strength
│   ├── squad.py                        # Squad strength adjustments
│   ├── context.py                      # Context features (rest, altitude, etc.)
│   └── pipeline.py                     # Feature orchestration
├── models/                             # Stage 3: Statistical models
│   ├── __init__.py
│   ├── dixon_coles.py                  # Primary: Poisson-based model
│   ├── elo_logistic.py                 # Secondary: Elo-based baseline
│   └── ensemble.py                     # Ensemble & stacking
├── backtest/                           # Stage 4: Validation & calibration
│   ├── __init__.py
│   ├── calibration.py                  # Brier score, log loss, calibration curves
│   ├── walk_forward.py                 # Walk-forward backtesting
│   └── reports/                        # Generated reports & plots
├── llm/                                # Stage 5: LLM interpretation
│   ├── __init__.py
│   ├── prompts.py                      # Prompt templates
│   └── interpreter.py                  # LLM orchestration
├── cache/                              # Local SQLite database
│   └── fifa_prediction.db
└── tests/                              # Unit tests
    ├── __init__.py
    ├── test_features.py
    ├── test_models.py
    └── test_no_lookahead.py
```

## Build Order (Implementation Phases)

1. **Phase 1**: SQLite cache + basic ingestion (results, Elo)
2. **Phase 2**: Feature engineering pipeline
3. **Phase 3**: Dixon-Coles model & basic backtest
4. **Phase 4**: Remaining ingestion fetchers + ensemble
5. **Phase 5**: Walk-forward validation & calibration
6. **Phase 6**: LLM interpretation layer

## Configuration

All configuration is in `config.yaml`. Key sections:

- `cache`: SQLite database path and TTL for each data source
- `apis`: API endpoints and keys (load from environment in production)
- `models`: Hyperparameters for each model
- `features`: Feature engineering parameters
- `backtest`: Backtesting window sizes and metrics
- `llm`: LLM provider settings

## Data Sources

The live prediction path uses only **free, keyless** sources:

| Signal | Source | Notes |
|--------|--------|-------|
| WC 2026 fixtures, scores, groups, tournament form | **worldcup26.ir** | Primary match feed (no key) |
| National-team Elo ratings | **eloratings.net** | Pre-tournament strength (TSV scrape) |
| Host venue → country (co-host home advantage) | **worldcup26.ir** `/get/stadiums` | Stadium→country map (hardcoded fallback); a co-host gets home advantage only in its OWN country |
| Squad strength: market value + per-player attacking output | **transfermarkt-datasets** (Cloudflare R2 CSVs: `players.csv`, `appearances.csv`) | Free, no key, auto-updated daily; combined into ONE squad-strength rating and blended into an effective rating (see below) |
| Head-to-head history + long recent form | **martj42/international_results** | All men's internationals since 1872 (raw CSV on GitHub, no key) |
| Rest / fixture congestion | derived from the WC calendar + international results | days since each team's previous match |
| Injuries / squad availability | **manual** (`data/injuries.json`) | No reliable free national-team injury feed exists; this is an optional, documented hook (empty = no effect) — see "Predictive factors" below |
| **Market odds (OPTIONAL anchor)** | **The Odds API** (`the-odds-api.com`) | Free key (500 credits/mo). De-vigged bookmaker 1X2 blended at the probability layer. **Disabled by default; never required** |

### Effective rating: Elo + squad strength (value + individual players)

Elo lags **roster quality** — a squad of strong players whose results haven't yet
accumulated Elo (e.g. the USA, whose top-23 Transfermarkt value far exceeds many
higher-Elo sides). We build **one squad-strength rating** from INDIVIDUAL players,
then blend it into an **effective rating**:

```
money_z    = z(log top-23 squad value)            # players.csv, most-recent value/player
attack_z   = z(squad (goals+assists) per 90)      # appearances.csv, recent window, ≥600 min
strength_z = (1 − attack_weight)*money_z + attack_weight*attack_z   # attack_weight = 0.20
value_elo  = anchor_elo + strength_z * elo_per_sd
R_eff      = Elo + clip(weight * (value_elo − Elo), ±max_elo_adjustment)
```

The CLI breakdown also reports **top-11 value** and **star concentration** (share
of squad value in the top 3 players). The attacking metric is built from mostly
**club** appearances, so it is treated as a proxy for player quality/form (NOT
international production) and weighted modestly (`attack_weight = 0.20`).

All coefficients are **fixed priors**, never fit on WC games. `weight = 0.15`
(empirically chosen — a sweep on 369 recent internationals, `_validate_value.py`,
shows the composite is a mild *net positive*: log-loss 1.0065→1.0044 at w=0.20,
and the high-disagreement subset flips from harmful with money-only to helpful
with the composite; larger weights like 0.30+ erode the gain). `|R_eff − Elo|` is
hard-capped at 100 Elo so squad strength can *tilt* but never *override* Elo.
Tunable under `squad_value:` in `config.yaml`; gracefully falls back to pure Elo
if a team's player data is missing.

### Optional market-odds anchor (The Odds API)

If you set a free API key, the predictor blends de-vigged bookmaker 1X2 into the
final probabilities: `p_final = (1−k)·p_model + k·p_market` (`k = odds.blend_k`,
default 0.5). To enable:

1. Get a free key at <https://the-odds-api.com> (500 credits/month).
2. Put it in `.env`: `ODDS_API_KEY=your_key_here`.
3. (Optional) tune `odds.blend_k`, `sport_key`, `regions` in `config.yaml`.

With **no key**, the odds layer is silently disabled and predictions use the
pure model — it is never hard-required.

### Predictive factors (layered on the Elo→goals baseline)

Each factor is a small, **regularized** multiplier on expected goals that shrinks
to neutral (1.0) when data is thin, so the Elo baseline always dominates. All are
toggleable/tunable under `factors:` in `config.yaml`:

- **Head-to-head** — recency-weighted historical goal-diff between the two teams, shrunk by sample size, capped at ~±10%.
- **Recent form** — each team's attack/defense rate over its last N internationals vs the league baseline, shrunk and capped at ~±15%/side.
- **Rest** — small fatigue penalty (~2%/day, capped) when a team has fewer rest days than a baseline.
- **Injuries** — manual `data/injuries.json` hook: set `attack_mult` / `concede_mult` per team (clamped to [0.7, 1.3]).
- **Stage** — modest goal dampening in knockout matches.

To supply injury/availability info, edit `data/injuries.json` (schema and an
example are inside the file). It is empty by default and has zero effect until
you populate it; the model never fabricates injury data.

## Key Concepts

### Honest Probability Output

Every prediction includes:
- `confidence_label`: "Low" / "Medium" / "High" based on data completeness and model agreement
- `data_completeness`: 0-1 fraction of expected fields populated
- `model_agreement`: how much ensemble members agree (higher = more confident)

### No Odds Circularity

Market odds are used only for:
1. **Calibration** — checking if probabilities are well-formed
2. **Backtesting benchmark** — comparing against market's implied probabilities
3. Optionally as an **ensemble component** (explicit, documented)

Market odds are NOT used as model features (that would just recreate what you already see).

### Feature Engineering Rigor

All features are:
- Deterministic and version-controlled
- Unit-tested for correctness
- Checked for lookahead bias (no feature sees future data)
- Documented with their historical impact on accuracy

## Testing

Run the full test suite:
```bash
pytest tests/ -v --cov
```

Critical tests:
- `test_no_lookahead.py` — ensures feature pipeline can't see future data

## API Keys & Secrets

Create a `.env` file (copy from `.env.example`) with:
```
API_FOOTBALL_KEY=your_key
ODDS_API_KEY=your_key
OPENAI_API_KEY=your_key
```

**Never commit `.env` to version control.** Use environment variables in production.

## References

- Dixon, M.J. & Coles, S.G. (1997). "Modelling association football scores and inefficiencies in the betting market"
- Constantinou, A.C. & Fenton, N.E. (2012). "Solving the problem of inadequate scoring rules for assessing probabilistic football forecast models"
- Saunders, B. (2020). "Expected Goals in Football"

---

**Last Updated**: 2026-06-12  
**Status**: Phase 1 Development
