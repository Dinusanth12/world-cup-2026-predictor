# World Cup 2026 Predictor

[![ci](https://github.com/Dinusanth12/world-cup-2026-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Dinusanth12/world-cup-2026-predictor/actions/workflows/ci.yml)

Pick any two national teams and get a full forecast: the most likely scoreline, the win, draw
and loss chances, the next most likely scores, the goal questions fans argue about (three or
more goals, both teams scoring, clean sheets), a shots, corners and cards forecast, and a
minute-by-minute simulated timeline. It runs from the command line or as a Streamlit dashboard.

Under the hood it turns Elo ratings into expected goals, then into a Dixon-Coles score grid.
The likely scores and the goal chances are read straight off that grid, so they always agree
with the headline scoreline.

## How it did at the 2026 World Cup

The tournament is over, so the model can be marked against what happened. Over 100 of the 104
matches (the data snapshot ends before the semi-finals):

| | Log loss | Brier | RPS | Accuracy |
|---|---|---|---|---|
| This model | 0.757 | 0.446 | 0.133 | 67.0% |
| Walk-forward Elo baseline | 0.851 | 0.497 | 0.157 | 64.0% |
| Equal thirds | 1.099 | 0.667 | 0.238 | 48.0% |

Lower is better except accuracy. The Elo baseline only ever sees earlier matches, so it is the
honest yardstick. Some of the model's global settings were fitted on tournament games, so read
its line as a best case. The full write-up, with group stage against knockouts, calibration, the
biggest surprises and those caveats in detail, is in
[docs/SCORECARD_2026.md](docs/SCORECARD_2026.md). Rebuild it with `python -m backtest.scorecard`.

## Try it

```bash
python -m venv venv
venv\Scripts\activate            # source venv/bin/activate on macOS or Linux
pip install -e ".[gui]"

python cli.py "Brazil vs Morocco"    # one match
python cli.py --date 2026-06-12      # every fixture on a day
python cli.py --finished             # replay finished games and score the picks
python cli.py --backtest             # walk-forward backtest
python cli.py --gui                  # the dashboard
```

`--forward` shows the pre-match model, the honest view of a game that has already been played.
Without it, finished games are replayed with profiles fitted to each match, which is useful for
checking the fit but is not a forecast. Here is a real run:

```
$ python cli.py "Brazil vs Morocco" --forward

  Brazil vs Morocco  |  Group C  |  FINAL Brazil 1-1 Morocco
  xG: Brazil 1.7 - 1.4 Morocco  (total 3.1) | model pick 2-1

  RESULT
+---------+--------+
| Outcome | Chance |
+---------+--------+
| Brazil  |    37% |
| Draw    |    30% |
| Morocco |    33% |
+---------+--------+

  OTHER LIKELY SCORES
    Brazil 1-1 Morocco (11%)   |   Brazil 1-2 Morocco (8%)   |   Brazil 1-0 Morocco (7%)

  GOALS
    3 or more goals 61%   |   Both teams score 62%   |   Brazil keep a clean sheet 24%   |   Morocco keep a clean sheet 18%
  Out (Brazil): Neymar

  RESULT CHECK
    Predicted: Brazil 2-1 Morocco
    Actual:    Brazil 1-1 Morocco
    Outcome: MISS  |  Exact score: MISS
    (pre-match model, no per-match profiles)
```

## How it works

1. **Ratings.** National-team Elo from eloratings.net, plus a point-in-time Elo rebuilt over
   every men's international since 1872, so backtests never see the future.
2. **Squad strength.** Transfermarkt squad value and per-player attacking output become one
   squad rating. It can tilt Elo by at most 100 points, so a rich squad nudges the forecast
   but never overrides results.
3. **Expected goals.** The rating gap sets the goal supremacy and the total separately, with
   soft caps that keep international scorelines realistic.
4. **Small adjustments.** Form, rest, travel, altitude, weather, coach record, injuries and
   tournament stage each move expected goals by a few percent. Each one shrinks to no effect
   when its data is thin.
5. **Score grid.** A Dixon-Coles Poisson model (with a Gaussian copula blended in for score
   dependence) turns the two expected-goal numbers into a probability for every scoreline.
6. **Calibration.** Coefficients are fitted walk-forward on the international history, and a
   tournament layer adjusts to how 2026 was actually playing using only games already played.

The secondary forecasts (shots, corners, cards) and the simulated timeline sit on top of the
same expected goals, and the live mode re-simulates the rest of a match from the current score
and minute.

## Data

Everything the live path uses is free and needs no key:

| Signal | Source |
|---|---|
| Fixtures, scores, groups | worldcup26.ir, with a disk snapshot when it is down |
| Elo ratings | eloratings.net |
| Squad value and player output | transfermarkt-datasets (public CSVs) |
| Head-to-head and long-run form | martj42/international_results |
| Match stats for the secondary forecasts | ESPN public endpoints |
| Injuries | `data/injuries.json`, filled in by hand (empty means no effect) |

API-Football is an optional extra for match stats. Put `API_FOOTBALL_KEY` in `.env` (copy
`.env.example`) to switch it on; without it nothing breaks.

## Layout

```
cli.py, main.py        command line and the predict() entry point
models/                predictor, score grid helpers, match view, timeline and live simulation
calibration/           Elo engine, expected-goals core, Dixon-Coles helpers, history fit
factors/               the small regularized adjustments
features/              feature pipeline
ingestion/             data fetchers and caches
backtest/              walk-forward backtest and the 2026 scorecard
gui/                   Streamlit dashboard
tests/                 offline unit tests (no network)
```

## Tests

```bash
pip install -r requirements-ci.txt
python -m pytest -q tests     # what CI runs, offline
python smoke_test.py          # end to end, uses the network and the local caches
```

## Limits

- International teams play few matches a year, so ratings carry more noise than club ratings.
- Red cards, penalties and individual errors are not in the model; it forecasts tendencies.
- The squad rating leans on club appearances, so it is a proxy for quality, not international form.

## References

- Dixon, M.J. and Coles, S.G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Applied Statistics* 46(2).
- Constantinou, A.C. and Fenton, N.E. (2012). Solving the problem of inadequate scoring rules for assessing probabilistic football forecast models. *Journal of Quantitative Analysis in Sports* 8(1).
