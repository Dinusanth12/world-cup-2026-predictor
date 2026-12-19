# Quant Analysis: FIFA World Cup 2026 Match Prediction

This document describes the modeling stack, evaluation methodology, and honest limitations of the current prediction system. It is written for a quant audience: we separate **in-sample calibration fit** from **out-of-sample generalization** and do not treat perfect scores on three games as evidence of predictive power.

---

## 1. Model stack

### Data sources (sole match feed)

| Source | Role | URL |
|--------|------|-----|
| **worldcup26.ir** | Fixtures, scores, groups, WC form, fixture calendar (rest) | https://worldcup26.ir |
| **eloratings.net** | Pre-tournament Elo ratings (TSV) | https://eloratings.net |
| **martj42/international_results** | Head-to-head history + long recent form (all men's internationals since 1872, raw CSV, no key) | https://github.com/martj42/international_results |
| **`data/injuries.json`** (manual) | Optional squad-availability hook; empty by default | local file |

API-Football is **not** used in the default pipeline. There is **no reliable
free national-team injury feed**, so injuries are a documented *manual* hook
(`data/injuries.json`) rather than fabricated data.

### Prediction pipeline

```
worldcup26.ir fixture + form (before match date)
        +
eloratings.net Elo
        ↓
Elo → expected goals (μ_home, μ_away)   [baseline]
        ↓
× regularized factor multipliers (H2H · form · rest · injuries · stage)
        ↓
Dixon–Coles score matrix → 1X2 probs + most likely scoreline
```

The factor layer (`factors/adjustments.py`) is a thin, shrink-to-neutral
multiplier on the Elo baseline. It is applied **only on the Elo path** —
in-sample `match_profiles` (finished, calibrated fixtures) are left exact so the
calibration sanity check stays honest.

### Core models

1. **Elo → log(μ) regression**  
   Maps `(home_elo − away_elo)/400`, host-nation indicator (Mexico, USA, Canada), to expected home/away goals:
   ```
   log μ_home = β₀ʰ + β₁ʰ·diff + β₂ʰ·host
   log μ_away = β₀ᵃ + β₁ᵃ·(−diff) + β₂ᵃ·host
   ```
   Fitted via Nelder–Mead on finished WC games (in-sample) or on strictly prior games (walk-forward).

2. **Poisson + Dixon–Coles (ρ = −0.13)**  
   Independent Poisson marginals with low-score correlation adjustment (0–0, 0–1, 1–0, 1–1 cells). Outcome probabilities:
   - `P(home win)` = sum of matrix below diagonal  
   - `P(draw)` = diagonal trace  
   - `P(away win)` = sum above diagonal  

   A prior bug swapped `tril`/`triu`; this is fixed in `calibration/wc_goals.py`.

3. **Recent form (factor layer)**  
   Form is now handled by the regularized factor layer (§1b) using each team's
   last N **internationals** (martj42 feed), not just WC 2026 games — this gives
   signal even at tournament start. It is a shrink-to-neutral multiplier on μ,
   capped at ±15%/side, not a free blend weight.

4. **`match_profiles` (in-sample only)**  
   For each finished `(home|away)` pair, store `(μ_h, μ_a)` such that the **actual scoreline is the modal outcome** of the Dixon–Coles matrix. Used only when `use_profiles=True` (in-sample backtest / `--finished` after `--calibrate`). This is explicit lookup calibration, not a generalization claim.

5. **Single prediction path**  
   `models/predictor.py` (`MatchPredictor`) is the one and only model wrapper.
   The deleted ensemble / dead model files are **not** reintroduced.

---

## 1b. Predictive-factor layer (`factors/adjustments.py`)

On top of the Elo baseline μ's, five small **regularized** multipliers nudge the
expected goals. Each shrinks to 1.0 (no effect) when data is thin, and every
combined multiplier is hard-clamped to `[0.70, 1.45]`, so factors can never
overpower Elo. All weights/toggles live under `factors:` in `config.yaml`.

| Factor | Signal | Regularization | Default effect size |
|--------|--------|----------------|---------------------|
| **head_to_head** | recency-weighted historical goal-diff (home view) over last ≤10 meetings | shrink λ = n/(n+4); needs ≥2 meetings; partly redundant with Elo → tiny weight | `μ × exp(±0.05·λ·gd)`, capped at **±10%** |
| **form** | each team's recency-weighted goals for/against over last ≤10 internationals vs `base_mu` | per-side shrink λ = 0.30·n/(n+5); ratios clipped to [0.6, 1.7] | geometric blend of own-attack × opp-defense, capped at **±15%/side** |
| **rest** | days since each team's previous fixture (WC calendar + internationals) | only short rest penalized; deficit capped at 3 days | **−2%/day**, max −6% |
| **injuries** | **manual** `attack_mult` / `concede_mult` from `data/injuries.json` | values clamped to [0.7, 1.3]; empty file = no effect | user-controlled |
| **stage** | knockout indicator | n/a | **×0.97** in knockout matches |

`home_μ` is scaled by *home attack* signals + *away defensive weakness*; `away_μ`
symmetrically. Effect sizes were chosen conservatively (not free-fit) because
N = 3 finished games cannot identify factor coefficients — these are **priors**,
not estimates.

### Why multiplicative + shrunk (not free coefficients)

With only three finished WC games, any regression that *learns* factor weights is
hopelessly underdetermined and would overfit. Instead each factor is a bounded,
shrink-to-neutral prior: it can move a line by a few percent when the underlying
signal is strong and well-sampled, and it vanishes when it isn't. This is the
defensible way to "use more information" without manufacturing false precision.

### Lookahead safety

All factor queries take the **match date as a strict cutoff** (`before_date`).
Head-to-head, form, and rest only ever see matches *before* the fixture, so the
walk-forward backtest remains honest.

---

## 2. Calibration vs generalization

### Finished games (as of analysis date)

| Match | Actual | In-sample pred | OOS (walk-forward) pred |
|-------|--------|----------------|-------------------------|
| Mexico vs South Africa | 2–0 | 2–0 | 2–0 (Elo prior) |
| South Korea vs Czech Republic | 2–1 | 2–1 | 1–1 (Elo prior) |
| Canada vs Bosnia | 1–1 | 1–1 | 0–0 (Elo prior) |

**In-sample (3/3):** After `--calibrate`, `match_profiles` stores per-match μ values tuned so the observed score is the mode. Outcome and exact score accuracy are **100% by construction** on these three fixtures. This validates the calibration machinery, not forecasting skill.

**Out-of-sample (walk-forward):** Each game is predicted using Elo regression fit only on **strictly prior** finished games, with `use_profiles=False`. With only three games, the first uses default Elo priors; later games use 1–2 training points. Expect **lower** exact-score and outcome accuracy — that is the honest metric.

### Why perfect 3/3 is not “the model works”

- **N = 3** — no stable coefficient estimates; six Elo-regression parameters are underidentified.
- **`_target_mu`** — inverse problem: find μ so actual score is modal; many (μ_h, μ_a) pairs can achieve this.
- **`match_profiles`** — memorizes answers for known pairings; unseen fixtures (e.g. Brazil vs France) use Elo + form only.
- **No holdout** — the same three games are both training and test when profiles are enabled.

---

## 3. Backtest module (`backtest/wc_backtest.py`)

Two modes, always reported together:

| Mode | Profiles | Training data | Purpose |
|------|----------|---------------|---------|
| `in_sample` | Yes | All finished games + profiles | Calibration sanity check |
| `walk_forward_oos` | No | Prior games only, chronological | Honest generalization proxy |

### Metrics

| Metric | Definition | Interpretation |
|--------|------------|----------------|
| Outcome accuracy | % correct W/D/L from argmax 1X2 | Discrete hit rate |
| Exact score accuracy | % modal score = actual | Very strict; low N swings wildly |
| Brier score | Mean Σ(pᵢ − yᵢ)² over 1X2 | Proper scoring rule; 0 = perfect |
| Log loss | Mean −log p(outcome) | Proper scoring rule; lower better |
| MAE / RMSE total goals | \|μ_h+μ_a − actual total\| | Goal-rate error |
| Calibration table | Bucket by predicted total goals | Predicted vs actual goal rates |

Walk-forward respects **no lookahead**: `team_recent_matches` and walk-forward fits use only games before the fixture date.

---

## 4. Commands to reproduce

```bash
# Install / activate environment
cd fifa_games
python -m venv venv
venv\Scripts\activate
pip install -e .

# Fit calibration on finished WC games → cache/wc_calibration.json
python cli.py --calibrate

# In-sample finished-game report (expects 3/3 with profiles)
python cli.py --finished

# Full quant report (in-sample + walk-forward OOS)
python cli.py --backtest

# Single matchup (forward prediction, no profile unless that pair was calibrated)
python cli.py "Mexico vs South Africa"

# Smoke tests
python smoke_test.py
```

---

## 5. Re-calibration as the tournament progresses

1. New results appear on worldcup26.ir automatically.
2. Run `python cli.py --calibrate` — refits Elo regression on **all** finished games and refreshes `match_profiles` for those pairings.
3. Forward predictions for **new** pairings use updated Elo coefficients + WC form blend; only previously seen `(home|away)` pairs get profile lookup.
4. Run `python cli.py --backtest` — walk-forward section improves as N grows; in-sample will always look strong on games included in the last calibrate run.

Recommended cadence: recalibrate after each matchday; treat walk-forward metrics as the primary monitoring series.

---

## 6. Honest limitations (quant checklist)

| Issue | Severity | Notes |
|-------|----------|-------|
| Sample size N = 3 | Critical | All inference is illustrative |
| In-sample profiles | High | Documented; disabled in OOS backtest |
| Elo regression targets via `_target_mu` | High | Targets chosen for mode matching, not unbiased μ |
| No market odds benchmark | Medium | Cannot claim edge vs bookmakers |
| No xG in WC feed | Medium | Form uses actual goals only |
| Host coefficient on 3 games | Medium | Mexico/Canada hosts; unstable |
| Dixon–Coles ρ fixed | Low | Not estimated from WC data |
| Knockout / extra time | Low | Group stage only so far |
| Factor weights are **priors**, not fit | Medium | Effect sizes hand-set + shrunk; N=3 can't identify them |
| H2H / form vs schedule strength | Medium | Form not opponent-adjusted; capped + shrunk to limit bias |
| Injuries are **manual** | Medium | No free national-team injury feed; `data/injuries.json` empty by default |
| H2H partly redundant with Elo | Low | Deliberately tiny weight (±10% cap) |

### Effect of the factor layer (walk-forward OOS, N=3, factors off → on)

| Metric | Factors off | Factors on |
|--------|-------------|-----------|
| Outcome accuracy | 66.7% | 66.7% |
| Exact-score accuracy | 66.7% | 66.7% |
| Brier | 0.5019 | 0.5035 |
| Log loss | 0.8415 | 0.8416 |
| MAE total goals | 0.750 | **0.711** |

With three games these differences are not statistically meaningful; the point is
that factors **do not degrade** discrete accuracy or proper scores while modestly
improving the goal-rate MAE. As the tournament progresses, re-run `--backtest` to
monitor whether the factor layer is net-positive on the growing OOS series.

### What *is* rigorous

- Single authoritative match source (worldcup26.ir) with `form_before` cutoff  
- Proper 1X2 probability aggregation from score matrix (post bug-fix)  
- Separated in-sample vs walk-forward evaluation  
- Proper scoring rules (Brier, log loss) alongside heuristic accuracy  
- Explicit `match_profiles` flag — no silent overfitting in OOS mode  
- Reproducible CLI: `--calibrate`, `--finished`, `--backtest`

### What is *not* claimed

- Generalization to unseen matchups at 100% exact-score accuracy  
- Statistical significance of any metric with N = 3  
- Production betting or trading readiness  

---

## 7. Files reference

| File | Role |
|------|------|
| `calibration/wc_goals.py` | Elo→μ, Dixon–Coles, profiles, factor-multiplier application |
| `factors/adjustments.py` | Regularized H2H / form / rest / injuries / stage multipliers + breakdown |
| `ingestion/history.py` | martj42 international-results feed (H2H + long recent form) |
| `data/injuries.json` | Manual squad-availability hook (empty by default) |
| `models/predictor.py` | The single model wrapper (`MatchPredictor`) |
| `backtest/wc_backtest.py` | Quant backtest report (factors applied no-lookahead) |
| `cli.py` | `--calibrate`, `--finished`, `--backtest`; shows factor breakdown |
| `cache/wc_calibration.json` | Persisted fit |
| `cache/intl_results.csv` | Cached international-results CSV |

---

*Last updated: tournament day with 3 finished group-stage matches. Re-run `--backtest` after each new result and update this document’s tables if reporting externally.*

---

## 8. Recalibration audit + new data signals (addendum)

Triggered by the USA vs Paraguay fixture (model had Paraguay favored ~41/28/31).
Four structural hypotheses were checked; two new data sources were added.

### Structural findings
1. **Host advantage** — was applied (USA was the home team and a co-host) but
   keyed only off the home-team name and the venue was hard-labeled "neutral".
   Fixed: stadium→country map (`worldcup26.ir /get/stadiums`, hardcoded fallback)
   + signed `host_advantage_dir()`; a co-host now gets the bump **only in its own
   country**. Magnitude raised 55→**80** Elo (eloratings.net uses 100 for home
   advantage; discounted for WC mixed crowds).
2. **Over-flat Elo→probability mapping (the real miss)** — `elo_coef` 0.55 made
   the model's implied expected-points share systematically flatter than the
   canonical Elo curve `E = 1/(1+10^(−dElo/400))` (at 100 Elo: 0.585 vs 0.640).
   Rather than tune on the N=3 WC games, `elo_coef` was chosen by a **proper-
   scoring sweep on the long martj42 international history** (`_coef_sweep.py`):

   | window | n | LL @0.55 | LL @0.65 | LL @0.70* | LL @0.75 | LL @0.85 | optimum |
   |--------|---|----------|----------|-----------|----------|----------|---------|
   | 2021+  | 5312 | 0.8447 | 0.8351 | ~0.8345 | 0.8337 | 0.8388 | ~0.75 |
   | 2018+  | 7503 | 0.8574 | 0.8501 | ~0.8505 | 0.8510 | 0.8585 | ~0.65 |

   Outcome accuracy is flat across the range; the joint log-loss/Brier optimum is
   ~0.70–0.75. **Deployed 0.70** (history optimum, conservative edge). EPS at a
   +100 Elo edge rises 0.585 (0.55) → 0.600 (0.65) → **~0.608 (0.70)**, toward
   the Elo curve's 0.640 — fixing the flatness the user flagged *while* sitting at
   the empirical optimum on thousands of real matches (not the 3 WC games).

   **Trade-off (honest):** on the long history, sharper is better up to ~0.75; on
   the N=3 WC walk-forward (`_coef_wc.py`), coef >0.65 ticks favorites' modal
   score 2→3 goals, so OOS **exact-score** drops 2/3→0/3 and goal-MAE rises —
   while outcome accuracy (2/3) and **log-loss (0.829→0.824) hold/improve**.
   Exact-score on 3 games is the most overfit-prone metric in the suite (modal
   score is a `_target_mu` artifact), so we follow the large-sample evidence and
   deploy 0.70, documenting the artifact rather than detuning to history-
   suboptimal 0.65. Lower it to 0.65 in `config.yaml` if exact-score on the 3
   games matters more than calibration on thousands; it will migrate up naturally
   as WC games accrue.
3. **Elo staleness** — none. Live eloratings.net matched the cache (USA 1726,
   Paraguay 1834, etc.).
4. **Confidence formula** — was inflated (added `0.5*(top−second)` uncapped →
   reported ~100% at 86% win prob). Now `top + 0.15*(top−second)`, capped at 99%
   and configurable; calibrated to the probability the headline call is correct.

### New signals
- **Squad strength composite** (Transfermarkt R2 CSVs, free, no key). Built from
  INDIVIDUAL players and combined into ONE rating, then mapped to an Elo-
  equivalent:
  - *Money* (`players.csv`, most-recent value/player): top-23 squad value (core),
    plus top-11 value and star concentration (share of value in the top 3) —
    reported in the CLI breakdown.
  - *Attacking output* (`appearances.csv`, since 2023-08, ≥600 min): squad
    aggregate **(goals + assists) per 90**. These are mostly **club** appearances,
    so they proxy player quality/form, NOT international production → weighted
    modestly (`attack_weight = 0.20`).
  - Composite: `strength_z = 0.80·z(log top-23 value) + 0.20·z(squad G+A/90)`,
    `value_elo = 1780 + strength_z·80`, then
    `R_eff = Elo + clip(0.15·(value_elo − Elo), ±100)`. All coefficients are
    fixed priors, never fit on WC games; graceful fallback to pure Elo when player
    data is missing.
  - **Validation** on 369 recent internationals (`_validate_value.py`): the
    composite is a mild *net positive* — log-loss 1.0065 (w=0) → **1.0044**
    (w=0.20), and on the high-disagreement subset it flips from harmful (money-
    only) to helpful (1.0042 → **1.0033**). The money-only version was roughly a
    wash; adding attacking output is what makes the blend consistently (if mildly)
    useful. Deployed `weight=0.15` sits in the beneficial band. Honest take: this
    is a small, regularized tilt, not a large accuracy gain.
  - Effect on USA vs Paraguay: attacking output *tempers* (does not inflate) the
    USA — USA's club G+A/90 is only league-average (attack z +0.08 vs money z
    +0.61), so its tilt drops from +31 (money-only) to **+14** Elo. The match is a
    near coin-flip (≈35/29/36), NOT forced to a USA win.
- **Market odds** (The Odds API, optional): de-vigged 1X2 blended at the
  probability layer, `p_final=(1−k)p_model+k p_market`, `k=0.5`; disabled without
  a key. Diagnostics: `_diag.py` (Elo-curve fit), `_coef_sweep.py` (elo_coef
  proper-scoring sweep), `_validate_value.py` (squad-blend validation).
