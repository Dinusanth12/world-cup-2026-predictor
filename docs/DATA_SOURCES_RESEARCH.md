# Data Sources Research — Capturing Roster Quality & Market Sentiment

**Goal:** The current model (eloratings.net Elo → Dixon‑Coles Poisson + light factor layer) under‑rated the USA (predicted Paraguay favored). Elo lags **roster quality, individual star talent, and live market sentiment** — exactly the signals informed observers used to favor the USA. This document researches **free / already‑keyed** data sources to capture those signals, evaluates them, verifies reachability, and proposes a **regularized, non‑overfit** integration design.

> **Status:** Research only. No model code or `config.yaml` was modified. All reachability checks below were run on **2026‑06‑12** from `venv\Scripts\python.exe` using `requests`.

---

## TL;DR — Recommended priority

| Rank | Source | Signal | Free? | Reliability | Verified |
|------|--------|--------|-------|-------------|----------|
| **1** | **The Odds API** (`the-odds-api.com`) | Market‑implied 1X2 (best single benchmark) | Free key, 500 credits/mo | High (official API) | ✅ endpoint live (401 on bad key) |
| **2** | **transfermarkt‑datasets** (Cloudflare R2 CSVs) | Squad market value → roster/star quality | Free, **no key** | High (auto‑updated daily) | ✅ CSVs live, last‑modified **today** |
| **3** | **martj42/international_results** *(already integrated)* | Long match history (form/H2H) | Free, no key | High | ✅ live |
| 4 | **FIFA men's world ranking** (footballdata.io free key, or official API) | Complementary ranking points | Free key / fragile | Medium | ⚠️ official API undocumented; footballdata.io needs key |
| 5 | **EA FC / SoFIFA player ratings** | Individual star ratings | Scrape / Kaggle snapshots | Low–Med (fragile, stale per game cycle) | not endpoint‑tested |
| 6 | **xG team ratings (FBref / Opta SPI)** | Process‑based strength | Mostly paid or scrape‑restricted; 538 SPI discontinued | Low | n/a |

**Bottom line:** The two highest‑ROI additions are **(1) market odds** and **(2) Transfermarkt squad value**. Both are realistically free; odds needs a free API key (trivial), Transfermarkt is fully open. Everything else is either redundant with Elo (FIFA ranking) or fragile/stale/paid (player ratings, xG/SPI).

---

## How the current model consumes data (integration points)

Read‑only review of the project:

- **Elo enters as two scalars.** `ingestion/elo.py::EloRatingFetcher.fetch(team) -> {elo, rank}` (scraped from `eloratings.net` TSVs). These feed `calibration/wc_goals.py::_elo_pair` and `MatchPredictor.predict(home_elo, away_elo)`.
- **Elo → goals.** `calibration/wc_goals.py`: `d_eff = (home_elo - away_elo + home_adv_elo*is_host)/400`, then `mu_home = base_mu*exp(elo_coef*d_eff)`, symmetric for away. Only `base_mu` and `elo_coef` are fit on finished WC games, **heavily shrunk to priors** (`MIN_TRAINING_GAMES_FOR_FULL_FIT = 15`, currently ~3 games → almost pure prior).
- **Factor layer.** `factors/adjustments.py::compute_adjustments(...)` returns multiplicative `mu_home_mult / mu_away_mult` from H2H, form, rest, **manual injuries** (`data/injuries.json`), and stage. Each factor shrinks to 1.0 with little data and is hard‑clamped (`clamp.mu_mult_min/max = 0.7/1.45`).
- **Probabilities** come from the Dixon‑Coles score matrix in `predict_scoreline`.

**Three clean places to add a new signal (for the implementing agent — not done here):**
1. **Effective‑rating blend (best for squad value + FIFA points):** produce a blended team rating `R_eff` and pass it in as `home_elo/away_elo`. No core‑math change; reuses the calibrated Elo→goals map.
2. **Probability‑level prior (best for market odds):** blend the model's 1X2 with market‑implied 1X2 *after* `predict_scoreline`. Odds are a probability, so they belong at the probability layer, not as a `mu` multiplier.
3. **New `mu` factor (fallback):** add a squad‑value or odds‑derived multiplier inside `compute_adjustments` (same shrink‑and‑clamp pattern). Less clean than #1/#2 but consistent with the existing design.

---

## 1. The Odds API — market‑implied 1X2  ⭐ TOP PICK (benchmark signal)

- **URL / endpoint:** `https://api.the-odds-api.com/v4/sports/{sport_key}/odds?apiKey=KEY&regions=eu,uk&markets=h2h&oddsFormat=decimal`
  - List active sports/keys: `https://api.the-odds-api.com/v4/sports/?apiKey=KEY` (find the live WC key, e.g. `soccer_fifa_world_cup`; futures key `soccer_fifa_world_cup_winner` also exists).
- **Access / auth:** REST JSON, free API key by email signup.
- **Cost / free tier:** **500 credits/month free.** One `/odds` call returns *all* upcoming games for the sport = **1 credit** and `h2h` (1X2) is included on the free plan. A 104‑match tournament polled a few times/day fits comfortably (cache per `cache.ttl_hours.odds = 2`, which already exists in config).
- **Licensing / ToS:** Commercial API; free tier for prototyping/eval. Attribution requested. Don't redistribute raw odds. Cache to avoid 429s (their docs explicitly ask for this).
- **Freshness / coverage:** Real‑time bookmaker lines. Coverage of the WC match market depends on books being in‑season for the event; 1X2 for a global tournament is universally covered. **Caveat to verify with a key:** confirm the live WC match key appears in `/v4/sports` during the tournament (a copycat site `theoddsapi.com` claims WC2026 needs a paid plan — that is a *different* vendor; the genuine `the-odds-api.com` includes soccer 1X2 on free).
- **Reliability/risk:** High — official, stable API. Main risk is the free‑tier credit ceiling (mitigated by caching) and confirming the exact sport key.
- **Verified:** `GET /v4/sports/?apiKey=INVALIDKEY` → **HTTP 401** `{"error_code":"INVALID_KEY"}`. Endpoint is live; only a free key is missing.
- **Signal → model:** Invert the 1X2 prices, remove the bookmaker overround (normalize, or use **Shin** / **power** de‑vig), giving market `p_home/p_draw/p_away`. This is widely the *single best* match predictor. Plug in at **integration point #2** (probability blend).

---

## 2. transfermarkt‑datasets — squad market value  ⭐ TOP PICK (roster quality)

- **URL / endpoints (Cloudflare R2, no key):**
  - `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/players.csv.gz` (profiles + `market_value_in_eur`, `country_of_citizenship`, `current_club_id`)
  - `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/player_valuations.csv.gz` (historical valuations)
  - `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/national_teams.csv.gz` (national‑team profiles incl. FIFA ranking)
  - `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/game_lineups.csv.gz` (actual starting XIs incl. national‑team games — for true called‑up squads once WC games are played)
  - Mirrors: Kaggle `davidcariboo/player-scores`, data.world `dcereijo/player-scores`, single‑file `transfermarkt-datasets.duckdb`.
  - Scraper (if you need fresher/finer control): `dcaribou/transfermarkt-scraper` (`national_teams` crawler).
- **Access / auth:** Plain HTTPS CSV(.gz). **No key, no rate limit observed.** Range requests supported.
- **Cost / free tier:** Free.
- **Licensing / ToS:** Data derived from Transfermarkt scraping. Intended for research/personal analytics; **do not re‑distribute** the raw dataset commercially. Transfermarkt values are editorial estimates (community + staff), not transactions — treat as a *proxy* for perceived quality.
- **Freshness / coverage:** **Auto‑updated — R2 files showed `Last-Modified: Fri, 12 Jun 2026 09:00 GMT` (today) when checked.** Global player coverage (37k+ players, 500k+ valuations), so all 48 WC nations' player pools are present. National‑team *current squad* assembly is the only nuance (see signal note).
- **Reliability/risk:** Medium‑high. Upstream is a scrape of Transfermarkt, so schema can shift and values are subjective. The R2/Kaggle distribution is well‑maintained (CI badges, daily build). Pin column names defensively.
- **Verified:** Ranged `GET` of all six files → **HTTP 206**, sizes returned (e.g. `players.csv.gz` 4.0 MB, `player_valuations.csv.gz` 5.7 MB, `national_teams.csv.gz` 5.5 KB), `Last-Modified` = today.
- **Signal → model:** Build a per‑nation **squad‑strength** number, e.g. `log(total or top‑23 market value)` or sum of top‑N players by `country_of_citizenship` (and refine to actual XI via `game_lineups` once matches are played). Map to an **Elo‑equivalent offset** with a *fixed, externally‑justified* coefficient and blend into the effective rating at **integration point #1**. This is precisely the signal Elo lags — a roster that is individually strong (USA's European‑based core) but hasn't yet *accumulated* Elo from results.

---

## 3. martj42/international_results — match history (ALREADY INTEGRATED)

- **URL:** `https://raw.githubusercontent.com/martj42/international_results/master/results.csv`
- **Access:** Free CSV, no key. **Verified HTTP 200**, current.
- **Role:** Already powers H2H and form factors (`ingestion/history.py`). Listed here for completeness — no change needed, but it is the right **validation corpus** (thousands of internationals) for tuning any new blend without overfitting to 3 WC games.

---

## 4. FIFA men's world ranking — complementary ranking (LOWER PRIORITY)

- **Options & endpoints:**
  - **Official (fragile):** `https://inside.fifa.com/api/ranking-overview?locale=en&dateId=<id>` — **verified HTTP 200** but returns `{"rankings":[]}` without the correct, undocumented `dateId`. `www.fifa.com` serves an SPA (HTML), not JSON. Usable but brittle and reverse‑engineered.
  - **footballdata.io:** `GET https://footballdata.io/api/v1/fifa-rankings/current` with `Authorization: Bearer KEY`. **Verified HTTP 401** `missing_api_key` (live; free tier ~1000 req/mo). Clean JSON (rank, points, movement, confederation).
  - **Community CSV `cnc8/fifa-world-ranking`:** **Verified live but STALE** — latest file is `fifa_ranking-2020-12-10.csv`. Kaggle mirror `cashncarry/fifaworldranking` is fresher but needs Kaggle auth. `Dato-Futbol/fifa-ranking` ends Sept‑2024.
- **Licensing:** FIFA ranking is public; third‑party APIs have their own ToS/limits.
- **Freshness / coverage:** Ranking updates ~monthly; covers all FIFA nations (all 48 WC teams).
- **Reliability/risk:** Official API undocumented/fragile; footballdata.io reliable but needs a key; GitHub CSVs stale.
- **Signal → model — and a caveat:** FIFA points are **highly correlated with Elo** (both are results‑based, slowly‑moving). Marginal predictive value over Elo is small, and it shares Elo's core weakness (it *also* lags roster quality). **Recommend deprioritizing**; include only as a tiny tie‑breaker in the effective‑rating blend if at all.

---

## 5. EA FC / FIFA player ratings — individual star talent (FRAGILE)

- **Sources:** `sofifa.com` (scrape), Kaggle "EA FC / FIFA complete player dataset" snapshots, FIFA Index. No official free API.
- **Access / auth:** Scrape (no key) or Kaggle download (Kaggle auth).
- **Cost:** Free.
- **Licensing / ToS:** EA player ratings are proprietary; SoFIFA scraping is against ToS and structurally fragile. Kaggle snapshots are per‑game‑cycle (e.g. one drop per EA FC edition).
- **Freshness / coverage:** **Stale by design** — ratings refresh per game version (annual) plus periodic in‑game updates; not match‑to‑match. Good per‑player coverage of pro footballers.
- **Reliability/risk:** Low. Fragile scrape + slow refresh.
- **Signal → model:** Aggregate top‑N overall ratings per nation as an alternative roster‑quality index. **Largely redundant with Transfermarkt market value** (the two correlate strongly) and harder/fragiler to obtain — so **prefer Transfermarkt value** and treat player ratings as an optional cross‑check, not a primary feed.

---

## 6. xG‑based team ratings / SPI — process strength (MOSTLY UNAVAILABLE FREE)

- **FiveThirtyEight SPI:** **Discontinued** (538 soccer predictions ended; `soccer-spi` CSVs are frozen/no longer updated). Not viable for live 2026.
- **Opta Power Rankings / Opta SPI:** Proprietary, **not free**.
- **FBref / StatsBomb (free tier):** National‑team xG exists for major tournaments, but Sports‑Reference **ToS restricts scraping** and rate‑limits aggressively; fragile and legally gray.
- **Reliability/risk:** Low for free use. **Not recommended** as a near‑term integration; mentioned for completeness and honesty.

---

## Recommended integration plan (regularized, non‑overfit)

**Guiding constraint:** only ~3 finished WC games exist, so **do NOT fit blend weights or coefficients on WC results.** Fix them from priors / large historical samples and *validate* on the long `martj42` history (and later, more WC games). This mirrors the project's existing "shrink‑to‑prior" philosophy.

### A. Effective team rating = regularized blend of Elo + squad value (+ tiny FIFA)
Convert each signal to the **Elo points** scale, then take a fixed‑weight convex blend:

```
R_eff(team) = w_elo * Elo
            + w_val * Elo_from_value
            + w_fifa * Elo_from_FIFA      # optional, small

with fixed (NOT fitted) weights, e.g. w_elo = 0.65, w_val = 0.30, w_fifa = 0.05,  sum = 1
```

- `Elo_from_value`: standardize `log(squad_value)` across the 48 teams to z‑scores, then scale by a **fixed** Elo spread anchored to history (e.g. 1 SD of squad value ≈ ~70–90 Elo, chosen from the known Elo spread of WC teams — a prior, not a fit). Center so the field‑average team maps to its own Elo (the blend only *moves* teams whose value and Elo disagree — e.g. nudging the USA up).
- Feed `R_eff` into `predict()` as `home_elo/away_elo`. The calibrated Elo→goals map is reused unchanged.
- **Shrinkage:** keep `w_val` modest and **cap the rating adjustment** (e.g. `|R_eff − Elo| ≤ 100` Elo pts) so squad value can *tilt* but never *override* Elo — analogous to the existing factor clamps.

### B. Market odds as a probability‑level prior (the benchmark anchor)
After `predict_scoreline` yields model `p_home/p_draw/p_away`, blend with de‑vigged market probabilities:

```
p_final = (1 − k) * p_model + k * p_market
```

- De‑vig the bookmaker 1X2 (normalize or Shin/power method) to get `p_market`.
- `k` is a **fixed** trust weight, not fitted on 3 games. Since market 1X2 is empirically the strongest single predictor, a substantial `k` (≈ 0.5–0.7) is defensible; start conservative (e.g. `k = 0.5`) and validate via log‑loss/Brier on historical internationals where closing odds are available, plus the finished WC games.
- When odds are missing for a fixture, `k → 0` (graceful fallback to the pure model) — same robustness pattern as the existing factors.

### C. Why this won't overfit
- **Coefficients are priors**, anchored to external/large‑sample evidence, never tuned on the 3 WC games.
- **Everything shrinks to the Elo baseline** when a signal is absent or weak (mirrors current factor design).
- **Validation uses the long `martj42` corpus** (thousands of matches) and proper scoring rules (log‑loss/Brier, calibration bins — the project already has `backtest/calibration.py`), not WC‑only accuracy.
- **Hard caps** on both the rating adjustment (A) and an implicit cap via bounded `k` (B) prevent any single signal from dominating.

### Suggested build order
1. **Market odds blend (B)** — highest ROI, smallest surface area, immediate benchmark lift. Free key only.
2. **Squad‑value effective rating (A)** — directly fixes the USA‑type miss (roster strong, Elo lagging). Fully free.
3. **(Optional) FIFA points** — only if it measurably helps in backtest; expect little over Elo.

---

## Reachability check log (2026‑06‑12, `venv` + `requests`)

| Source | Request | Result |
|--------|---------|--------|
| The Odds API | `GET /v4/sports/?apiKey=INVALIDKEY` | **401** `INVALID_KEY` (endpoint live) |
| transfermarkt R2 `players.csv.gz` | ranged GET | **206**, 4.03 MB, Last‑Modified today |
| transfermarkt R2 `player_valuations.csv.gz` | ranged GET | **206**, 5.72 MB, today |
| transfermarkt R2 `national_teams.csv.gz` | ranged GET | **206**, 5.5 KB, today |
| transfermarkt R2 `game_lineups.csv.gz` | ranged GET | **206**, 118 MB, today |
| transfermarkt R2 `clubs.csv.gz` / `competitions.csv.gz` | ranged GET | **206**, today |
| martj42 results.csv | GET | **200**, current |
| FIFA official `inside.fifa.com/api/ranking-overview` | GET | **200** but `{"rankings":[]}` (needs undocumented `dateId`) |
| footballdata.io `/fifa-rankings/current` | GET | **401** `missing_api_key` (live; needs free key) |
| cnc8/fifa-world-ranking | repo listing | live but **stale** (latest CSV 2020‑12‑10) |
| transfermarkt-api.fly.dev (public instance) | `GET /clubs/search/bayern` | **405** (upstream blocked the public host — self‑host required) |

> No model code, `config.yaml`, or cached calibration was modified during this research. Temporary probe scripts were created under the OS temp directory and deleted.
