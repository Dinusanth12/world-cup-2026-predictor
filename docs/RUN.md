# How to run

Use the project venv: `venv\Scripts\python.exe` (Windows) or `venv/bin/python` (Unix).

## GUI (recommended)

```bash
venv\Scripts\python.exe gui.py
```

Navigate: **Today** | **Best picks** | **Single match**. Sidebar: date, group, team, market filters.

## CLI

```bash
# Single match
venv\Scripts\python.exe cli.py "Brazil vs Morocco"

# Today's remaining fixtures
venv\Scripts\python.exe cli.py --today

# Model picks (all upcoming)
venv\Scripts\python.exe cli.py --picks

# Auto-calibrate (WC finished games + full intl history)
venv\Scripts\python.exe cli.py --auto-calibrate

# Backtest
venv\Scripts\python.exe cli.py --backtest
```

## Smoke test

```bash
venv\Scripts\python.exe smoke_test.py
```

## Entry points

| File | Purpose |
|------|---------|
| `gui.py` | Streamlit dashboard |
| `cli.py` | CLI predictions, picks, calibration |
| `main.py` | Core `predict()` API |
| `smoke_test.py` | End-to-end validation |
