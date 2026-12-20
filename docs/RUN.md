# How to run

Use the project venv: `venv\Scripts\python.exe` on Windows or `venv/bin/python` elsewhere.

## Dashboard

```bash
python cli.py --gui
```

Pages: **Today & tomorrow**, **Results check**, **Upcoming** and **Single match**. The sidebar
filters by date, group and team.

## Command line

```bash
python cli.py "Brazil vs Morocco"            # one match
python cli.py "Brazil vs Morocco" --forward  # pre-match model only
python cli.py --today                        # today's remaining fixtures
python cli.py --date 2026-06-12              # every fixture on a day
python cli.py --finished                     # replay finished games and score them
python cli.py --auto-calibrate               # refit on finished games + full history
python cli.py --backtest                     # walk-forward backtest
python -m backtest.scorecard                 # rebuild docs/SCORECARD_2026.md
```

## Checks

```bash
python -m pytest -q tests   # offline, what CI runs
python smoke_test.py        # end to end, uses the network and local caches
```

## Entry points

| File | Purpose |
|------|---------|
| `cli.py` | Predictions, calibration, backtests, `--gui` |
| `gui/app.py` | Streamlit dashboard |
| `main.py` | Core `predict()` API |
| `smoke_test.py` | End-to-end check |
