"""2026 World Cup scorecard: how the model's pre-match probabilities held up against what
actually happened, next to two baselines that are easy to beat or hard to fake.

    python -m backtest.scorecard                     # writes docs/SCORECARD_2026.md
    python -m backtest.scorecard --results results.csv --predictions my.csv

Inputs
- predictions: one row per match with p_home, p_draw, p_away (the committed file
  docs/scorecard_2026/model_predictions.csv came from backtest.wc_backtest's walk-forward run).
- results: the martj42 international results CSV, every men's international since 1872.

Baselines
- Equal thirds: one third each for win, draw and loss. Any model worth keeping beats it.
- Walk-forward Elo: World Football Elo style ratings built only from matches played before each
  game, turned into win/draw/loss chances by an ordered logistic fitted on matches before the
  tournament. Nothing in it can see the future, which makes it the honest yardstick.

Scores (lower is better except accuracy)
- log loss: -ln(probability given to what happened). Punishes confident misses hardest.
- Brier: squared error summed over the three outcomes.
- RPS: ranked probability score, which treats home/draw/away as ordered, so calling a draw
  when the home side won is a smaller miss than calling an away win. The standard in football.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
DEFAULT_PREDICTIONS = ROOT / "docs" / "scorecard_2026" / "model_predictions.csv"
DEFAULT_REPORT = ROOT / "docs" / "SCORECARD_2026.md"
TOURNAMENT_START = date(2026, 6, 11)
KNOCKOUT_START = date(2026, 6, 28)  # round of 32

# Model spelling -> results spelling, for the few teams the two sources name differently.
ALIASES = {
    "Democratic Republic of the Congo": "DR Congo",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "USA": "United States",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
    "Czechia": "Czech Republic",
    "Cabo Verde": "Cape Verde",
    "Curacao": "Curaçao",
}

OUTCOMES = ("H", "D", "A")


# ---------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Match:
    day: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    tournament: str
    neutral: bool

    @property
    def outcome(self) -> str:
        if self.home_goals > self.away_goals:
            return "H"
        return "D" if self.home_goals == self.away_goals else "A"


def read_results(text: str) -> List[Match]:
    """Parse the martj42 CSV, skipping unplayed fixtures (blank scores)."""
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        if row["home_score"] in ("", "NA") or row["away_score"] in ("", "NA"):
            continue
        out.append(Match(
            day=date.fromisoformat(row["date"]),
            home=row["home_team"], away=row["away_team"],
            home_goals=int(row["home_score"]), away_goals=int(row["away_score"]),
            tournament=row["tournament"],
            neutral=row["neutral"].strip().upper() == "TRUE",
        ))
    out.sort(key=lambda m: m.day)
    return out


def load_results(path: Optional[Path]) -> List[Match]:
    if path is not None:
        return read_results(path.read_text(encoding="utf-8"))
    cached = ROOT / "cache" / "intl_results.csv"
    if cached.exists():
        return read_results(cached.read_text(encoding="utf-8"))
    import requests

    r = requests.get(RESULTS_URL, timeout=60, headers={"User-Agent": "world-cup-scorecard"})
    r.raise_for_status()
    return read_results(r.text)


@dataclass
class Prediction:
    day: date
    home: str
    away: str
    probs: Tuple[float, float, float]  # home, draw, away


def read_predictions(path: Path) -> List[Prediction]:
    out = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = (float(row["p_home"]), float(row["p_draw"]), float(row["p_away"]))
            s = sum(p)
            out.append(Prediction(
                day=date.fromisoformat(row["date"][:10]),
                home=ALIASES.get(row["home"], row["home"]),
                away=ALIASES.get(row["away"], row["away"]),
                probs=(p[0] / s, p[1] / s, p[2] / s),
            ))
    return out


# ---------------------------------------------------------------------------- Elo
def k_factor(tournament: str) -> float:
    """eloratings.net weights: finals matter more than friendlies."""
    t = tournament.lower()
    if t == "fifa world cup":
        return 60.0
    if "qualification" in t:
        return 40.0
    if t in {"uefa euro", "copa américa", "african cup of nations", "afc asian cup",
             "gold cup", "confederations cup", "uefa nations league", "concacaf nations league"}:
        return 50.0
    if t == "friendly":
        return 20.0
    return 30.0


def goal_multiplier(margin: int) -> float:
    margin = abs(margin)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11 + margin) / 8


HOME_ADVANTAGE = 100.0


class Elo:
    def __init__(self, start: float = 1500.0):
        self.start = start
        self.r: Dict[str, float] = {}

    def get(self, team: str) -> float:
        return self.r.get(team, self.start)

    def diff(self, m: Match) -> float:
        """Home minus away rating, with home advantage when the venue is not neutral."""
        return self.get(m.home) - self.get(m.away) + (0.0 if m.neutral else HOME_ADVANTAGE)

    def update(self, m: Match) -> None:
        dr = self.diff(m)
        expected = 1.0 / (1.0 + 10 ** (-dr / 400.0))
        score = {"H": 1.0, "D": 0.5, "A": 0.0}[m.outcome]
        delta = k_factor(m.tournament) * goal_multiplier(m.home_goals - m.away_goals) * (score - expected)
        self.r[m.home] = self.get(m.home) + delta
        self.r[m.away] = self.get(m.away) - delta


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def ordered_probs(dr: float, scale: float, width: float) -> Tuple[float, float, float]:
    """Ordered logistic on the rating gap: P(home) = s(z - w), P(away) = s(-z - w)."""
    z = dr * scale
    ph = _sigmoid(z - width)
    pa = _sigmoid(-z - width)
    return ph, max(1.0 - ph - pa, 1e-9), pa


def fit_ordered(samples: Sequence[Tuple[float, str]]) -> Tuple[float, float]:
    """Maximum-likelihood (scale, width) by a coarse grid then a fine one. Small and dependable."""
    def nll(scale: float, width: float) -> float:
        total = 0.0
        for dr, outcome in samples:
            p = ordered_probs(dr, scale, width)[OUTCOMES.index(outcome)]
            total -= math.log(max(p, 1e-12))
        return total

    best = (math.inf, 0.0, 0.0)
    for s in [i * 0.0005 for i in range(1, 21)]:
        for w in [i * 0.05 for i in range(1, 21)]:
            v = nll(s, w)
            if v < best[0]:
                best = (v, s, w)
    _, s0, w0 = best
    for s in [s0 + i * 0.00005 for i in range(-9, 10)]:
        for w in [w0 + i * 0.005 for i in range(-9, 10)]:
            if s > 0 and w > 0:
                v = nll(s, w)
                if v < best[0]:
                    best = (v, s, w)
    return best[1], best[2]


def elo_walk_forward(results: Sequence[Match], start: date = TOURNAMENT_START,
                     fit_from: date = date(2010, 1, 1)) -> Dict[Tuple[date, str, str], Tuple[float, float, float]]:
    """Win/draw/loss chances for every World Cup match on or after `start`, each from ratings built only on
    earlier matches. The ordered logistic is fitted on matches between fit_from and start."""
    elo = Elo()
    samples: List[Tuple[float, str]] = []
    pending = []
    for m in results:
        if m.day >= start and m.tournament == "FIFA World Cup":
            pending.append((m, elo.diff(m)))
        elif m.day < start and m.day >= fit_from:
            samples.append((elo.diff(m), m.outcome))
        if m.day < start:
            elo.update(m)
        elif m.tournament == "FIFA World Cup":
            elo.update(m)  # the tournament's own results feed the next round, as they would live
    scale, width = fit_ordered(samples)
    return {(m.day, m.home, m.away): ordered_probs(dr, scale, width) for m, dr in pending}


# ---------------------------------------------------------------------------- scoring
def log_loss(p: Sequence[float], outcome: str) -> float:
    return -math.log(max(p[OUTCOMES.index(outcome)], 1e-12))


def brier(p: Sequence[float], outcome: str) -> float:
    i = OUTCOMES.index(outcome)
    return sum((p[k] - (1.0 if k == i else 0.0)) ** 2 for k in range(3))


def rps(p: Sequence[float], outcome: str) -> float:
    """Ranked probability score over the ordered outcomes home, draw, away."""
    i = OUTCOMES.index(outcome)
    cum_p = cum_o = total = 0.0
    for k in range(2):
        cum_p += p[k]
        cum_o += 1.0 if k == i else 0.0
        total += (cum_p - cum_o) ** 2
    return total / 2


def hit(p: Sequence[float], outcome: str) -> float:
    return 1.0 if OUTCOMES[max(range(3), key=lambda k: p[k])] == outcome else 0.0


METRICS = {"Log loss": log_loss, "Brier": brier, "RPS": rps, "Accuracy": hit}


def summarise(rows: Iterable[Tuple[Sequence[float], str]]) -> Dict[str, float]:
    rows = list(rows)
    return {name: sum(f(p, o) for p, o in rows) / len(rows) for name, f in METRICS.items()}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 4000,
                     seed: int = 2026) -> Tuple[float, float, float]:
    """Mean of a - b with a 95% interval from resampling matches. Same seed, same answer."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n) - 1]


# ---------------------------------------------------------------------------- joining
@dataclass
class Scored:
    match: Match
    model: Tuple[float, float, float]
    elo: Tuple[float, float, float]


def join(preds: Sequence[Prediction], results: Sequence[Match],
         elo: Dict[Tuple[date, str, str], Tuple[float, float, float]]) -> Tuple[List[Scored], List[Prediction]]:
    """Match predictions to results by date and teams. A prediction listed with home and away
    the other way round is flipped so every probability lines up with the results file."""
    by_key = {(m.day, frozenset((m.home, m.away))): m for m in results
              if m.day >= TOURNAMENT_START and m.tournament == "FIFA World Cup"}
    scored, unmatched = [], []
    for p in preds:
        m = by_key.get((p.day, frozenset((p.home, p.away))))
        if m is None:
            unmatched.append(p)
            continue
        probs = p.probs if p.home == m.home else (p.probs[2], p.probs[1], p.probs[0])
        scored.append(Scored(m, probs, elo[(m.day, m.home, m.away)]))
    return scored, unmatched


# ---------------------------------------------------------------------------- report
def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _fmt(name: str, v: float) -> str:
    return f"{v:.1%}" if name == "Accuracy" else f"{v:.3f}"


def report(scored: Sequence[Scored], all_wc: Sequence[Match], unmatched: Sequence[Prediction]) -> str:
    uniform = (1 / 3, 1 / 3, 1 / 3)
    sets = {
        "Model": [(s.model, s.match.outcome) for s in scored],
        "Walk-forward Elo": [(s.elo, s.match.outcome) for s in scored],
        "Equal thirds": [(uniform, s.match.outcome) for s in scored],
    }
    summary = {k: summarise(v) for k, v in sets.items()}
    n = len(scored)
    missing = [m for m in all_wc if not any(s.match == m for s in scored)]

    model_ll = [log_loss(s.model, s.match.outcome) for s in scored]
    elo_ll = [log_loss(s.elo, s.match.outcome) for s in scored]
    mean, lo, hi = paired_bootstrap(model_ll, elo_ll)
    verdict = ("better than" if hi < 0 else "worse than" if lo > 0 else "not clearly different from")

    out = [
        "# 2026 World Cup scorecard",
        "",
        f"How the model's pre-match chances held up over {n} of the tournament's {len(all_wc)} matches, "
        "next to two baselines. Lower is better for log loss, Brier and RPS; higher is better for "
        "accuracy. Generated by `python -m backtest.scorecard`.",
        "",
        "## Headline",
        "",
        _table(["", *METRICS], [[k, *(_fmt(m, v[m]) for m in METRICS)] for k, v in summary.items()]),
        "",
        f"On log loss the model is **{verdict}** the walk-forward Elo baseline: the mean difference "
        f"is {mean:+.3f} per match, 95% interval {lo:+.3f} to {hi:+.3f} from a paired bootstrap over "
        "matches. With about a hundred games the interval is wide, and the honest reading is the "
        "interval, not the point estimate.",
        "",
        "## Group stage and knockouts",
        "",
    ]
    stage_rows = []
    for label, keep in (("Group stage", lambda d: d < KNOCKOUT_START), ("Knockouts", lambda d: d >= KNOCKOUT_START)):
        part = [s for s in scored if keep(s.match.day)]
        if not part:
            continue
        for name, pick in (("Model", lambda s: s.model), ("Walk-forward Elo", lambda s: s.elo)):
            v = summarise((pick(s), s.match.outcome) for s in part)
            stage_rows.append([label, name, str(len(part)), *(_fmt(m, v[m]) for m in METRICS)])
    out += [_table(["Stage", "", "Matches", *METRICS], stage_rows), ""]
    out += [
        "Knockout games level after extra time count as draws here, because the results file "
        "records the score after extra time and the model priced the match, not the shootout.",
        "",
        "## Calibration",
        "",
        "When the model made a side its favourite with a given confidence, how often did that side win?",
        "",
    ]
    buckets: Dict[str, List[float]] = {}
    for s in scored:
        k = max(range(3), key=lambda i: s.model[i])
        conf = s.model[k]
        lo_b = min(int(conf * 10) / 10, 0.9)
        label = f"{lo_b:.0%} to {lo_b + 0.1:.0%}"
        buckets.setdefault(label, []).append(1.0 if OUTCOMES[k] == s.match.outcome else 0.0)
    cal_rows = [[b, str(len(v)), f"{sum(v) / len(v):.0%}"] for b, v in sorted(buckets.items())]
    out += [_table(["Favourite's probability", "Matches", "How often it happened"], cal_rows), ""]

    upsets = sorted(scored, key=lambda s: s.model[OUTCOMES.index(s.match.outcome)])[:5]
    out += ["## Biggest surprises", "", "The results the model gave the least chance.", ""]
    out += [_table(["Date", "Match", "Score", "Model's chance of that result"], [
        [str(s.match.day), f"{s.match.home} v {s.match.away}", f"{s.match.home_goals}-{s.match.away_goals}",
         f"{s.model[OUTCOMES.index(s.match.outcome)]:.0%}"] for s in upsets]), ""]

    out += ["## Read this before quoting the numbers", ""]
    notes = [
        "The model's chances come from `backtest.wc_backtest.run_walk_forward_backtest()`: production "
        "settings, no per-match profiles, and tournament form adjustments that only use games "
        "already played. Its saved calibration file was fitted on finished 2026 games, though, so "
        "some global settings (goal rates, draw bias) saw the tournament. Treat the model's line as "
        "a best case for how it would have done live.",
        "The Elo baseline has no such leak: every rating comes only from earlier matches, and its "
        "win/draw/loss curve was fitted on matches from 2010 up to the day before the opener.",
    ]
    if missing:
        notes.append(
            f"{len(missing)} {'match has' if len(missing) == 1 else 'matches have'} no model "
            "prediction because the data snapshot the backtest "
            "ran on ends before them: " + ", ".join(f"{m.home} v {m.away} ({m.day})" for m in missing) + ".")
    if unmatched:
        notes.append(f"{len(unmatched)} {'prediction' if len(unmatched) == 1 else 'predictions'} "
                     "did not match a result and were left out.")
    out += [f"- {t}" for t in notes]
    return "\n".join(out) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, help="martj42 results.csv (default: cache, then download)")
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = ap.parse_args(argv)

    results = load_results(args.results)
    preds = read_predictions(args.predictions)
    elo = elo_walk_forward(results)
    all_wc = [m for m in results if m.day >= TOURNAMENT_START and m.tournament == "FIFA World Cup"]
    scored, unmatched = join(preds, results, elo)
    text = report(scored, all_wc, unmatched)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"scored {len(scored)} matches, wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
